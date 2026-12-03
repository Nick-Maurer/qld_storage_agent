"""One day of operations for our strategy (deployed GRU + value-to-go DP bidder), 100 MW / 200 MWh,
with perfect foresight (oracle forecast + the same bidder, 48-h rolling horizon) for reference.

Top:    our model only. Realised price; discharge offers hang from the top of the panel down to
        their price and charge bids rise from the bottom up to theirs, so a bid clears where the
        price line enters its bar. The forecast line is the GRU forecast for each interval made
        at the start of that interval (the next-interval forecast).
Middle: cleared quantity (MW), discharge above zero and charge below; each interval split into
        our model (left half, violet / green) and perfect foresight (right half, grey).
Bottom: SOC of both strategies (each follows its own full-year trajectory).

The day is re-simulated from the state of charge the full-year run had at midnight (cached
in outputs/entrant100__gru__value_dp by plot_forecast_value.py), with forecasts saved;
the script checks it reproduces the full-year run exactly.

Usage:
    python figure_code/plot_day_operations.py [--day 2024-08-27]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from storage_agent.agent import StorageAgent  # noqa: E402
from storage_agent.bidding import ValueToGoBidder  # noqa: E402
from storage_agent.config import BatteryConfig, SimConfig  # noqa: E402
from storage_agent.data import load_market_data  # noqa: E402
from storage_agent.simulation import Simulator  # noqa: E402

OUT_DIR = ROOT / "figures"
FULL_RUN = ROOT / "outputs" / "entrant100__gru__value_dp" / "results.parquet"
ORACLE_RUN = ROOT / "outputs" / "entrant100__oracle__value_dp" / "results.parquet"
STEP = pd.Timedelta("30min")

C = {
    "price": "#191919",       # realised price: text ink, the reference everything is read against
    "ours": "#257de0",        # our model (same blue as Fig (a))
    "pf": "#666666",          # perfect foresight (neutral grey)
    "discharge": "#6a4ce2",   # violet
    "charge": "#008a17",      # green
}
BAR_ALPHA = 0.25

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e5e5e5",
    "grid.linewidth": 0.6, "savefig.dpi": 300,
})


def simulate_day(day: pd.Timestamp):
    full = pd.read_parquet(FULL_RUN).set_index("timestamp")
    first, last = day + STEP, day + pd.Timedelta("1D")
    battery = BatteryConfig(p_max=100.0, e_max=200.0, soc_init=float(full.loc[first, "soc_start"]))
    cfg = SimConfig(sim_start=str(first), sim_end=str(last), save_forecasts=True,
                    run_name=f"fig_day_{day:%Y%m%d}", log_every=0)
    from storage_agent.forecast.gru import GRUForecaster  # needs torch
    sim = Simulator(StorageAgent(GRUForecaster.from_registry(), ValueToGoBidder(backend="dp")),
                    load_market_data(), battery, cfg)
    res = sim.run().set_index("timestamp")
    ref = full.loc[res.index]
    assert np.allclose(res.revenue, ref.revenue) and np.allclose(res.soc_end, ref.soc_end), \
        "one-day re-run does not reproduce the full-year run"
    fc = sim.forecasts().set_index("timestamp")
    return res, fc, battery


def step_xy(index: pd.DatetimeIndex, values) -> tuple[np.ndarray, np.ndarray]:
    """Period-ending values -> stairs over each interval (t - 30min, t]."""
    edges = np.append(index[0] - STEP, index)
    return edges, np.append(values, values[-1])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--day", default="2024-08-27", help="calendar day (intervals 00:30 .. 24:00)")
    a = p.parse_args(argv)
    logging.disable(logging.INFO)
    day = pd.Timestamp(a.day)
    res, fc, battery = simulate_day(day)
    t = res.index
    x0, x1 = day, day + pd.Timedelta("1D")

    pf = pd.read_parquet(ORACLE_RUN).set_index("timestamp").loc[t]
    runs = [("ours", res, 0.0), ("pf", pf, 0.5)]   # (colour key, results, bar offset in intervals)

    # y-range: everything that is drawn, plus headroom so bars visibly hang / rise to the edges
    next_fc = fc.loc[t, "f_0"].to_numpy()
    drawn = np.concatenate([res.price, next_fc, res.dis_p1.dropna(), res.chg_p1.dropna()])
    lo, hi = drawn.min(), drawn.max()
    pad = 0.12 * (hi - lo)
    y_lo, y_hi = lo - pad, hi + pad

    fig, (ax, axq, ax2) = plt.subplots(3, 1, figsize=(6.5, 6.2), sharex=True, layout="constrained",
                                       gridspec_kw={"height_ratios": [2.2, 1, 1]})

    # Our bids: one bar per interval; discharge from its price up to the top, charge from the
    # bottom up to its price.
    width = mdates.date2num(t[1]) - mdates.date2num(t[0])
    half = width / 2
    for ts, r in res.iterrows():
        left = mdates.date2num(ts - STEP)
        if not np.isnan(r.dis_p1):
            ax.bar(left, y_hi - r.dis_p1, width, bottom=r.dis_p1, align="edge", lw=0,
                   color=C["discharge"], alpha=BAR_ALPHA)
            ax.plot([left, left + width], [r.dis_p1] * 2, color=C["discharge"], lw=1.2)
        if not np.isnan(r.chg_p1):
            ax.bar(left, r.chg_p1 - y_lo, width, bottom=y_lo, align="edge", lw=0,
                   color=C["charge"], alpha=BAR_ALPHA)
            ax.plot([left, left + width], [r.chg_p1] * 2, color=C["charge"], lw=1.2)

    # Next-interval forecast (our model).
    xs, ys = step_xy(t, next_fc)
    ax.step(xs, ys, where="post", color=C["ours"], lw=1.4)

    xs, ys = step_xy(t, res.price.to_numpy())
    ax.step(xs, ys, where="post", color=C["price"], lw=1.8)

    ax.set_ylim(y_lo, y_hi)
    ax.set_ylabel("Price ($/MWh)")
    ax.axhline(0, color="#9c9c9c", lw=0.6, zorder=0)
    handles = [
        plt.Line2D([], [], color=C["price"], lw=1.8, label="Realised price"),
        plt.Line2D([], [], color=C["ours"], lw=1.4, label="Next-interval forecast"),
        Patch(facecolor=C["discharge"], alpha=BAR_ALPHA, label="Discharge offer"),
        Patch(facecolor=C["charge"], alpha=BAR_ALPHA, label="Charge bid"),
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2,
              frameon=False, columnspacing=1.4, handlelength=1.6)

    # Cleared quantity: discharge up, charge down; half an interval per strategy, with a surface
    # gap between bars.
    for key, r_all, off in runs:
        left = mdates.date2num(t - STEP) + off * width
        up, down = (C["discharge"], C["charge"]) if key == "ours" else (C["pf"], C["pf"])
        axq.bar(left, r_all.discharge_mw, half, align="edge", color=up, edgecolor="white", lw=0.6)
        axq.bar(left, -r_all.charge_mw, half, align="edge", color=down, edgecolor="white", lw=0.6)
    axq.legend(handles=[Patch(facecolor=C["discharge"], label="Our model: discharge"),
                        Patch(facecolor=C["charge"], label="Our model: charge"),
                        Patch(facecolor=C["pf"], label="Perfect foresight")],
               loc="upper right", frameon=False, ncol=3, bbox_to_anchor=(1.0, 1.2))
    axq.axhline(0, color="#9c9c9c", lw=0.6)
    lim = battery.p_max * 1.4  # headroom above / below full power for the side labels
    axq.set_ylim(-lim, lim)
    axq.set_yticks([-battery.p_max, -battery.p_max / 2, 0, battery.p_max / 2, battery.p_max])
    axq.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{abs(v):g}"))
    axq.set_ylabel("Cleared (MW)")
    axq.text(0.005, 0.985, "Discharge", transform=axq.transAxes, va="top", ha="left", fontsize=8, color="#191919")
    axq.text(0.005, 0.015, "Charge", transform=axq.transAxes, va="bottom", ha="left", fontsize=8, color="#191919")

    # SOC: linear within each interval (constant power), from midnight to midnight.
    soc_x = np.append(t[0] - STEP, t)
    for key, r_all, _ in runs:
        soc_y = np.append(r_all.soc_start.iloc[0], r_all.soc_end.to_numpy())
        style = dict(lw=1.8) if key == "ours" else dict(lw=1.4, ls=(0, (4, 2)))
        ax2.plot(soc_x, soc_y, color=C[key], label="Our model" if key == "ours" else "Perfect foresight",
                 **style)
    ax2.legend(loc="upper right", frameon=False, ncol=2, bbox_to_anchor=(1.0, 1.18))
    ax2.set_ylim(0, battery.e_max * 1.05)
    ax2.set_yticks(np.linspace(0, battery.e_max, 5))
    ax2.set_ylabel("SOC (MWh)")

    ax2.set_xlim(x0, x1)
    ax2.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 25, 3)))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax2.set_xlabel(f"{day:%A %d %B %Y} (NEM time)")

    OUT_DIR.mkdir(exist_ok=True)
    name = f"day_operations_{day:%Y-%m-%d}"
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{name}.{ext}", bbox_inches="tight")
    print(f"Saved {OUT_DIR / name}.pdf/.png | day revenue: our model ${res.revenue.sum():,.0f}, "
          f"perfect foresight ${pf.revenue.sum():,.0f}")


if __name__ == "__main__":
    main()
