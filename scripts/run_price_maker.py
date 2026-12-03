"""Price taker vs price maker: a new battery entering the QLD energy market in FY2024-25.

The battery runs our agent (deployed GRU forecaster + value-to-go DP bidder) and rebids every 30 min
from its own SoC. Everything is measured inside the merit-order market model, on the replay
(everyone's actual bids cleared, scripts/replay_merit_order.py):

  price_taker   the agent is cleared against the replay prices, which it cannot move
  price_maker   the agent's bands are added to everyone else's actual bids (nobody is removed), the
                market clears every 5 min with them in the stack, and that sets both the price and
                the battery's dispatch

Bids are held for the six 5-min intervals of each half-hour; SoC updates every 5 min and caps the
offered MW. Bid prices are treated as regional reference node prices (no loss factor). The
forecaster's inputs are the historical (actual) prices, so it does not see its own effect on prices.
Bid data covers 2024-08-01 04:05 .. 2025-07-01 00:00. The battery starts at 50% SoC.

Usage:
    python scripts/run_price_maker.py --p-max 100                  # 100 MW / 200 MWh
    python scripts/run_price_maker.py --p-max 25 50 100 200 300    # size sweep, one run per size
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from storage_agent.agent import StorageAgent  # noqa: E402
from storage_agent.battery import max_charge_mw, max_discharge_mw, next_soc  # noqa: E402
from storage_agent.bidding import ValueToGoBidder  # noqa: E402
from storage_agent.config import BatteryConfig  # noqa: E402
from storage_agent.data import load_market_data  # noqa: E402
from storage_agent.merit_order import QLDMeritOrder  # noqa: E402
from storage_agent.types import State  # noqa: E402

START = "2024-08-01 04:05"
TRAIN_END = pd.Timestamp("2024-07-01 00:00")
REPLAY = ROOT / "outputs" / "merit_order_replay" / "results.parquet"
OUT_ROOT = ROOT / "outputs" / "entrant"
HALF = pd.Timedelta("30min")
DT5 = 5 / 60


def check_replay(mo: QLDMeritOrder, replay: pd.Series, n: int = 500, seed: int = 0) -> None:
    """With no bands of ours in the stack, the participant clearing must reproduce the replay."""
    rng = np.random.default_rng(seed)
    ts = mo.intervals[rng.choice(len(mo.intervals), size=min(n, len(mo.intervals)), replace=False)]
    gap = max(abs(mo.clear_participant(t, ())[0] - replay.loc[t]) for t in ts)
    assert gap < 1e-6, f"clearing with no new entrant does not reproduce the replay (max gap {gap})"


def run_agent(mo: QLDMeritOrder, data: pd.DataFrame, replay: pd.Series, p_max: float, e_max: float,
              price_maker: bool) -> pd.DataFrame:
    from storage_agent.forecast.gru import GRUForecaster  # needs torch
    agent = StorageAgent(GRUForecaster.from_registry(), ValueToGoBidder(backend="dp"))
    agent.forecaster.fit(data.loc[:TRAIN_END])   # registry model: checks it was trained only to here
    agent.bidder.reset()
    b30 = BatteryConfig(p_max=p_max, e_max=e_max)
    b5 = BatteryConfig(p_max=p_max, e_max=e_max, dt=DT5)
    label = "price maker" if price_maker else "price taker"

    soc, rows, t0 = b5.soc_init, [], time.perf_counter()
    halves = pd.Series(mo.intervals, index=mo.intervals.ceil("30min"))
    for k, (hh, ts) in enumerate(halves.groupby(level=0)):
        state = State(timestamp=hh, step=k, soc_mwh=soc, history=data.loc[:hh - HALF], battery=b30)
        _, bids = agent.act(state)
        p_d, q_d = (bids.discharge[0].price, bids.discharge[0].quantity) if bids.discharge else (np.nan, 0.0)
        p_c, q_c = (bids.charge[0].price, bids.charge[0].quantity) if bids.charge else (np.nan, 0.0)
        for t in ts.to_numpy():
            t = pd.Timestamp(t)
            qd, qc = min(q_d, max_discharge_mw(b5, soc)), min(q_c, max_charge_mw(b5, soc))
            if price_maker:
                offer = ([p_d], [qd]) if qd > 1e-9 else ((), ())
                bid = ([p_c], [qc]) if qc > 1e-9 else ((), ())
                price, dis, chg = mo.clear_participant(t, (), offer, bid)
            else:
                price = float(replay.loc[t])
                dis = qd if qd > 1e-9 and price >= p_d else 0.0
                chg = qc if qc > 1e-9 and price <= p_c else 0.0
            soc_start = soc
            soc = next_soc(b5, soc, chg, dis)
            rows.append((t, price, dis, chg, soc_start, soc, p_d, p_c))
        if (k + 1) % 4000 == 0:
            logging.info("%.0f MW %s: %d half-hours (%.0fs)", p_max, label, k + 1, time.perf_counter() - t0)
    df = pd.DataFrame(rows, columns=["timestep", "price", "dis", "chg", "soc_start", "soc_end",
                                     "bid_dis_price", "bid_chg_price"]).set_index("timestep")
    df["revenue"] = df.price * (df.dis - df.chg) * DT5
    return df


def summarise(df: pd.DataFrame, e_max: float) -> dict:
    e_dis, e_chg = df.dis.sum() * DT5, df.chg.sum() * DT5
    return {"revenue": float(df.revenue.sum()), "discharged_mwh": float(e_dis),
            "charged_mwh": float(e_chg), "cycles": float(e_dis / e_max),
            "avg_discharge_price": float((df.dis * df.price).sum() / max(df.dis.sum(), 1e-9)),
            "avg_charge_price": float((df.chg * df.price).sum() / max(df.chg.sum(), 1e-9))}


def run_size(mo, data, rp: pd.DataFrame, p_max: float, hours: float, out: Path) -> dict:
    e_max = p_max * hours
    replay = rp.price_sim
    pt = run_agent(mo, data, replay, p_max, e_max, price_maker=False)
    pm = run_agent(mo, data, replay, p_max, e_max, price_maker=True)

    res = pd.DataFrame({
        "price_replay": replay.reindex(pm.index), "price_maker": pm.price,
        "price_actual": rp.price_actual.reindex(pm.index),
        "pt_dis": pt.dis, "pt_chg": pt.chg, "pt_soc": pt.soc_end, "pt_revenue": pt.revenue,
        "pt_bid_dis_price": pt.bid_dis_price, "pt_bid_chg_price": pt.bid_chg_price,
        "pm_dis": pm.dis, "pm_chg": pm.chg, "pm_soc": pm.soc_end, "pm_revenue": pm.revenue,
        "pm_bid_dis_price": pm.bid_dis_price, "pm_bid_chg_price": pm.bid_chg_price,
    })
    out.mkdir(parents=True, exist_ok=True)
    res.reset_index().to_parquet(out / "results_5min.parquet", index=False)

    dp = res.price_maker - res.price_replay
    s_pt, s_pm = summarise(pt, e_max), summarise(pm, e_max)
    summary = {
        "window": [str(res.index[0]), str(res.index[-1])], "intervals": int(len(res)),
        "battery": {"p_max_mw": p_max, "e_max_mwh": e_max, "soc_init_mwh": 0.5 * e_max},
        "revenue": {"price_taker": s_pt, "price_maker": s_pm,
                    "maker_over_taker": s_pm["revenue"] / s_pt["revenue"]},
        "price_effect_maker_minus_replay": {
            "mean_price_replay": float(res.price_replay.mean()),
            "mean_price_maker": float(res.price_maker.mean()),
            "mean_change": float(dp.mean()), "share_intervals_changed": float((dp.abs() > 0.01).mean()),
            "change_percentiles": {str(q): float(dp.quantile(q)) for q in (0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999)},
            "intervals_above_1000": {"replay": int((res.price_replay > 1000).sum()),
                                     "price_maker": int((res.price_maker > 1000).sum())},
            "intervals_negative": {"replay": int((res.price_replay < 0).sum()),
                                   "price_maker": int((res.price_maker < 0).sum())},
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    logging.info("%.0f MW: taker $%.2fM, maker $%.2fM (x%.3f) -> %s", p_max, s_pt["revenue"] / 1e6,
                 s_pm["revenue"] / 1e6, summary["revenue"]["maker_over_taker"], out)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--p-max", type=float, nargs="+", default=[100.0], help="power rating(s), MW")
    p.add_argument("--hours", type=float, default=2.0, help="storage duration, hours (e_max = p_max x hours)")
    p.add_argument("--out", type=Path, default=OUT_ROOT, help="runs are saved to OUT/p{MW}/")
    p.add_argument("--end", default=None, help="last interval (default: end of the bid data); for smoke tests")
    a = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("storage_agent").setLevel(logging.WARNING)
    mo = QLDMeritOrder(start=START, end=a.end)
    rp = pd.read_parquet(REPLAY).set_index("timestep")
    check_replay(mo, rp.price_sim)
    logging.info("clearing with no new entrant reproduces the replay")
    data = load_market_data()
    for p_max in a.p_max:
        run_size(mo, data, rp, p_max, a.hours, a.out / f"p{p_max:g}")


if __name__ == "__main__":
    main()
