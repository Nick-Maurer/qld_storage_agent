"""Distribution of daily energy-market revenue over FY2024-25 for the three strategies of Fig (a):
perfect foresight, our forecast (GRU) and seasonal naive, all with the value-to-go DP bidder, as a
price taker on the actual 30-min QLD prices, for a new 100 MW / 200 MWh battery.

One histogram per strategy on a shared axis. Days run midnight to midnight (an interval is assigned
to the day it starts in). Days at or above the right edge get their own bar at the end of the axis.

Reads the runs cached in outputs/entrant100__*/ by plot_forecast_value.py.

Usage:
    python figure_code/plot_daily_revenue_distribution.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "figures"
OUT_NAME = "daily_revenue_distribution_FY2024-25"
PREFIX = "entrant100"
STRATEGIES = [   # (label, cached run, colour): same colours as Fig (a); perfect foresight neutral
    ("Perfect foresight", "oracle__value_dp", "#666666"),
    ("Our forecast (GRU)", "gru__value_dp", "#257de0"),
    ("Seasonal naive", "seasonal_naive__value_dp", "#00b894"),
]
LO, HI, WIDTH = -40.0, 240.0, 5.0   # $ thousand; bins scale with the 100 MW battery
STEP = pd.Timedelta("30min")

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": "#e5e5e5",
    "grid.linewidth": 0.6,
    "savefig.dpi": 300,
})


def daily_revenue(run: str) -> pd.Series:
    """Revenue per day ($); timestamps are period-ending, so shift back one interval first."""
    r = pd.read_parquet(ROOT / "outputs" / f"{PREFIX}__{run}" / "results.parquet")
    r = r.set_index("timestamp")["revenue"]
    return r.groupby((r.index - STEP).normalize()).sum()


def fmt_money(x: float) -> str:
    return f"\\${x / 1e6:.2f}M" if abs(x) >= 1e6 else f"\\${x / 1e3:.1f}k"


def main():
    daily = {name: daily_revenue(run) for name, run, _ in STRATEGIES}
    for name, d in daily.items():
        if d.min() / 1e3 < LO:
            raise ValueError(f"{name}: worst day {d.min():,.0f} is below the axis ({LO}k)")

    # regular bins up to HI, then one bar [HI, HI + WIDTH) holding every day at or above HI
    edges = np.arange(LO, HI + 2 * WIDTH - 1e-9, WIDTH)
    ymax = max(np.histogram(np.clip(d / 1e3, LO, HI), edges)[0].max() for d in daily.values())

    fig, axes = plt.subplots(len(STRATEGIES), 1, figsize=(6.5, 5.4), sharex=True, layout="constrained")
    for i, (ax, (name, _, color)) in enumerate(zip(axes, STRATEGIES)):
        d = daily[name]
        k = d / 1e3
        ax.hist(np.clip(k, LO, HI), bins=edges, color=color, edgecolor="white", linewidth=0.5)
        ax.axvspan(LO, 0, color="#f2f2f2", zorder=0)
        ax.axvline(0, color="#191919", lw=1.2)
        ax.axvline(k.median(), color="#191919", lw=0.9, ls=(0, (3, 2)))

        n_loss, n_top = int((d < 0).sum()), int((k >= HI).sum())
        ax.text(0.995, 0.92, name, transform=ax.transAxes, ha="right", va="top", fontweight="bold")
        ax.text(0.995, 0.72,
                f"median {fmt_money(d.median())} · loss days {n_loss} ({100 * n_loss / len(d):.1f}%)\n"
                f"{n_top} days ≥ \\${HI:.0f}k\nbest day {fmt_money(d.max())}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8, linespacing=1.4)
        if i == 0:
            ax.text(LO + 0.02 * (HI - LO), ymax * 1.18, "Loss days", ha="left", va="top",
                    fontsize=8, color="#666666")
            ax.text(0.02 * (HI - LO), ymax * 1.18, "Profit days →", ha="left", va="top",
                    fontsize=8, color="#666666")
        ax.set_ylabel("Days")
        ax.set_ylim(0, ymax * 1.25)
        ax.set_xlim(LO, HI + WIDTH)

    ticks = list(np.arange(LO, HI, 40.0)) + [HI + WIDTH / 2]
    axes[-1].set_xticks(ticks)
    axes[-1].set_xticklabels([f"\u2265{HI:.0f}" if t > HI else f"{t:.0f}".replace("-", "\u2212")
                              for t in ticks])
    axes[-1].set_xlabel("Daily revenue ($ thousand)")
    fig.text(0.01, -0.01, "Dashed line: median day. Shaded: loss days.", fontsize=7, color="#666666",
             ha="left", va="top")

    OUT_DIR.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{OUT_NAME}.{ext}", bbox_inches="tight")
    print(f"Saved {OUT_DIR / OUT_NAME}.pdf/.png")
    print(pd.DataFrame({name: {"median_$k": d.median() / 1e3, "mean_$k": d.mean() / 1e3,
                               "loss_days": int((d < 0).sum()), f"days_>={HI:.0f}k": int((d >= HI * 1e3).sum()),
                               "best_day_$M": d.max() / 1e6, "worst_day_$k": d.min() / 1e3}
                        for name, d in daily.items()}).round(2).to_string())


if __name__ == "__main__":
    main()
