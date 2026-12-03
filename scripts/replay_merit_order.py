"""Replay the QLD energy market with the actual bids (crude merit order) and compare the
cleared prices with AEMO's actual 5-min QLD prices.

This validates storage_agent.merit_order before any bids are swapped. Bid data covers
2024-08-01 04:05 .. 2025-07-01 00:00 (no July 2024).

Usage:
    python scripts/replay_merit_order.py [--start ...] [--end ...] [--out outputs/merit_order_replay]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from storage_agent.merit_order import DATA_DIR, QLDMeritOrder  # noqa: E402

ACTUAL_PRICES = DATA_DIR / "Bouldercombe_FY2024-25_5min.csv"   # carries QLD1 5-min RRP ('rrp')
BANDS = [-np.inf, 0, 100, 300, 1000, np.inf]
BAND_LABELS = ["< $0", "$0-100", "$100-300", "$300-1000", "> $1000"]


def metrics(sim: pd.Series, act: pd.Series) -> dict:
    err = sim - act
    out = {"intervals": int(len(err)), "mae": float(err.abs().mean()),
           "median_abs_error": float(err.abs().median()), "bias": float(err.mean()),
           "corr": float(np.corrcoef(sim, act)[0, 1]),
           "corr_clipped_-1000_1000": float(np.corrcoef(sim.clip(-1000, 1000), act.clip(-1000, 1000))[0, 1]),
           "share_within_$10": float((err.abs() <= 10).mean()),
           "share_within_$50": float((err.abs() <= 50).mean()),
           "mean_price_sim": float(sim.mean()), "mean_price_actual": float(act.mean()),
           "intervals_above_$1000_sim": int((sim > 1000).sum()), "intervals_above_$1000_actual": int((act > 1000).sum()),
           "intervals_negative_sim": int((sim < 0).sum()), "intervals_negative_actual": int((act < 0).sum())}
    band = pd.cut(act, BANDS, labels=BAND_LABELS)
    out["by_actual_price_band"] = {
        str(k): {"n": int(len(g)), "mae": float(g.abs().mean()), "bias": float(g.mean())}
        for k, g in err.groupby(band, observed=True)}
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", default="2024-08-01 04:05")
    p.add_argument("--end", default="2025-07-01 00:00")
    p.add_argument("--out", default=str(ROOT / "outputs" / "merit_order_replay"))
    a = p.parse_args(argv)

    t0 = time.perf_counter()
    mo = QLDMeritOrder(start=a.start, end=a.end)
    print(f"Loaded {len(mo.intervals):,} intervals of bids in {time.perf_counter() - t0:.0f}s", flush=True)

    rows, t0 = [], time.perf_counter()
    for k, t in enumerate(mo.intervals):
        price, gen, load = mo.clear(t)
        rows.append((t, price, gen, load))
        if (k + 1) % 20000 == 0:
            print(f"  {k + 1:,} intervals cleared ({time.perf_counter() - t0:.0f}s)", flush=True)
    res = pd.DataFrame(rows, columns=["timestep", "price_sim", "gen_sim", "load_sim"]).set_index("timestep")

    act = pd.read_csv(ACTUAL_PRICES, index_col=0, parse_dates=True)["rrp"]
    rs = mo.regionsum
    res["price_actual"] = act.reindex(res.index)
    res["fixed_demand"] = mo.fixed_demand.reindex(res.index)
    res["gen_actual"] = rs.DISPATCHABLEGENERATION.reindex(res.index)
    res["load_actual"] = rs.DISPATCHABLELOAD.reindex(res.index)
    # Diagnostic: is the reconstructed stack consistent with AEMO's dispatch at the actual price?
    res["gen_offered_at_actual_price"] = [mo.offered_at(t, pr)[0] for t, pr in res.price_actual.items()]

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res.reset_index().to_parquet(out / "results.parquet", index=False)
    m = metrics(res.price_sim, res.price_actual)
    m["gen_offered_minus_dispatched_at_actual_price_MW"] = {
        "median": float((res.gen_offered_at_actual_price - res.gen_actual).median()),
        "p10": float((res.gen_offered_at_actual_price - res.gen_actual).quantile(0.1)),
        "p90": float((res.gen_offered_at_actual_price - res.gen_actual).quantile(0.9))}
    m["load_sim_minus_actual_MW_mean"] = float((res.load_sim - res.load_actual).mean())
    (out / "summary.json").write_text(json.dumps(m, indent=2))
    print(json.dumps(m, indent=2))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
