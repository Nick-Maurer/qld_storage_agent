"""Diagnostic figures for the merit-order replay: cleared prices with the actual bids vs AEMO's
actual 5-min QLD prices (results from scripts/replay_merit_order.py).

Saves the report figure to figures/replay_validation_FY2024-25 (a typical week, actual vs replay),
and diagnostics to figures/replay_validation/:
  replay_weeks           a typical week and the worst week, actual vs replay
  replay_scatter         replay vs actual price for every interval (hexbin density)
  replay_error_patterns  error by time of day, and by actual price band
  replay_duration_monthly  price duration curves and monthly mean prices

Usage:
    python figure_code/plot_replay_validation.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "outputs" / "merit_order_replay" / "results.parquet"
OUT = ROOT / "figures" / "replay_validation"
TYPICAL_WEEK, WORST_WEEK = "2025-01-13", "2024-11-04"

C = {"actual": "#191919", "replay": "#ec4647"}
plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e5e5e5",
    "grid.linewidth": 0.6, "savefig.dpi": 300,
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT / name}.png")


def money(v, _=None):
    return f"−${abs(v):,.0f}" if v < 0 else f"${v:,.0f}"


def weeks(r):
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 5.0), layout="constrained")
    for ax, start, title, symlog in [(axes[0], TYPICAL_WEEK, "Typical week", False),
                                     (axes[1], WORST_WEEK, "Worst week (largest mean error)", True)]:
        w = r.loc[pd.Timestamp(start):pd.Timestamp(start) + pd.Timedelta("7D")]
        ax.step(w.index, w.price_actual, where="pre", color=C["actual"], lw=1.0, label="Actual")
        ax.step(w.index, w.price_sim, where="pre", color=C["replay"], lw=1.0, label="Replay (actual bids)")
        e = w.price_sim - w.price_actual
        ax.set_title(f"{title}: {pd.Timestamp(start):%d %b %Y}   ·   median |error| "
                     f"\\${e.abs().median():.1f}, mean |error| \\${e.abs().mean():.0f}",
                     loc="left", fontsize=9)
        if symlog:
            ax.set_yscale("symlog", linthresh=300, linscale=2)
            ax.set_yticks([-1000, -100, 0, 100, 200, 300, 1000, 3000, 10000])
        ax.yaxis.set_major_formatter(plt.FuncFormatter(money))
        ax.set_ylabel("Price ($/MWh)")
        ax.xaxis.set_major_locator(mdates.DayLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d"))
        ax.set_xlim(w.index[0], w.index[-1])
    axes[0].legend(loc="upper right", frameon=False, ncol=2)
    axes[1].text(0.005, 0.97, "linear below \\$300, log above", transform=axes[1].transAxes,
                 va="top", fontsize=7.5, color="#666666")
    save(fig, "replay_weeks")


def scatter(r):
    lo, hi = -100, 500
    a, s = r.price_actual.clip(lo, hi), r.price_sim.clip(lo, hi)
    fig, ax = plt.subplots(figsize=(4.6, 4.3), layout="constrained")
    hb = ax.hexbin(a, s, gridsize=70, extent=(lo, hi, lo, hi), bins="log", cmap="Blues", mincnt=1, lw=0)
    ax.plot([lo, hi], [lo, hi], color="#191919", lw=0.9, ls=(0, (4, 2)))
    e = r.price_sim - r.price_actual
    corr = np.corrcoef(r.price_sim.clip(-1000, 1000), r.price_actual.clip(-1000, 1000))[0, 1]
    ax.text(0.03, 0.97,
            f"{len(r):,} intervals\nmedian |error| \\${e.abs().median():.1f}\n"
            f"within \\$10: {(e.abs() <= 10).mean():.0%}\nwithin \\$50: {(e.abs() <= 50).mean():.0%}\n"
            f"correlation {corr:.2f}",
            transform=ax.transAxes, va="top", fontsize=8, linespacing=1.4)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(money))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(money))
    ax.set_xlabel("Actual price ($/MWh)")
    ax.set_ylabel("Replay price ($/MWh)")
    cb = fig.colorbar(hb, ax=ax, shrink=0.8, pad=0.02)
    cb.set_label("Intervals (log scale)")
    ax.text(0.99, 0.01, f"prices clipped to [{money(lo)}, {money(hi)}]".replace("$", "\\$"), transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7, color="#666666")
    save(fig, "replay_scatter")


def error_patterns(r):
    e = r.price_sim - r.price_actual
    # period-ending timestamps: interval (t-5min, t] -> hour of the interval start
    hour = (r.index - pd.Timedelta("5min")).hour + (r.index - pd.Timedelta("5min")).minute / 60
    g = e.groupby(np.floor(hour * 2) / 2)   # half-hour bins
    q = g.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).unstack()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.9), layout="constrained",
                                   gridspec_kw={"width_ratios": [1.5, 1]})
    x = q.index + 0.25
    ax1.fill_between(x, q[0.1], q[0.9], color=C["replay"], alpha=0.12, lw=0, label="10–90%")
    ax1.fill_between(x, q[0.25], q[0.75], color=C["replay"], alpha=0.25, lw=0, label="25–75%")
    ax1.plot(x, q[0.5], color=C["replay"], lw=1.6, label="Median")
    ax1.axhline(0, color="#191919", lw=0.9)
    ax1.set_xlim(0, 24)
    ax1.set_xticks(range(0, 25, 3))
    ax1.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 3)])
    ax1.set_ylabel("Replay − actual ($/MWh)")
    ax1.set_title("Error by time of day", loc="left", fontsize=9)
    ax1.legend(loc="lower left", frameon=False, ncol=3)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(money))

    bands = [-np.inf, 0, 100, 300, 1000, np.inf]
    labels = ["< \\$0", "\\$0–100", "\\$100–300", "\\$300–1k", "> \\$1k"]
    cut = pd.cut(r.price_actual, bands, labels=labels)
    stats = e.abs().groupby(cut, observed=True).agg(["median", "mean", "size"])
    y = np.arange(len(stats))
    ax2.barh(y + 0.2, stats["median"], 0.38, color=C["replay"], label="Median |error|")
    ax2.barh(y - 0.2, stats["mean"], 0.38, color=C["replay"], alpha=0.4, label="Mean |error|")
    ax2.set_xscale("log")
    ax2.set_yticks(y)
    ax2.set_yticklabels([f"{l}\n(n={n:,})" for l, n in zip(stats.index, stats["size"])], fontsize=7.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("|Error| ($/MWh, log scale)")
    ax2.set_title("Error by actual price band", loc="left", fontsize=9)
    ax2.legend(loc="upper right", frameon=False)
    ax2.grid(axis="y", visible=False)
    save(fig, "replay_error_patterns")


def duration_monthly(r):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.9), layout="constrained")
    n = len(r)
    pct = np.arange(1, n + 1) / n * 100
    for col, key, label in [("price_actual", "actual", "Actual"), ("price_sim", "replay", "Replay")]:
        ax1.plot(pct, np.sort(r[col].to_numpy())[::-1], color=C[key], lw=1.4, label=label)
    ax1.set_yscale("symlog", linthresh=300, linscale=2)
    ax1.set_yticks([-1000, -100, 0, 100, 200, 300, 1000, 10000])
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(money))
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Share of intervals (%)")
    ax1.set_ylabel("Price ($/MWh)")
    ax1.set_title("Price duration curve", loc="left", fontsize=9)
    ax1.legend(loc="upper right", frameon=False)
    ax1.text(0.02, 0.03, "linear below \\$300, log above", transform=ax1.transAxes, fontsize=7,
             color="#666666")

    m = r[["price_actual", "price_sim"]].groupby(r.index.to_period("M")).mean()
    m = m[m.index < pd.Period("2025-07")]
    x = np.arange(len(m))
    ax2.bar(x - 0.2, m.price_actual, 0.38, color=C["actual"], label="Actual")
    ax2.bar(x + 0.2, m.price_sim, 0.38, color=C["replay"], label="Replay")
    ax2.set_xticks(x)
    ax2.set_xticklabels([p.strftime("%b") for p in m.index], fontsize=7.5)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(money))
    ax2.set_ylabel("Mean price ($/MWh)")
    ax2.set_title("Monthly mean price", loc="left", fontsize=9)
    ax2.set_ylim(0, m.to_numpy().max() * 1.2)   # headroom so the legend clears the bars
    ax2.legend(loc="upper left", frameon=False, ncol=2)
    ax2.grid(axis="x", visible=False)
    save(fig, "replay_duration_monthly")


def summary(r):
    """Report figure: a typical week, actual vs replay prices. Saved to figures/."""
    fig, ax = plt.subplots(figsize=(6.5, 2.8), layout="constrained")
    w = r.loc[pd.Timestamp(TYPICAL_WEEK):pd.Timestamp(TYPICAL_WEEK) + pd.Timedelta("7D")]
    ax.step(w.index, w.price_actual, where="pre", color=C["actual"], lw=0.9, label="Actual (AEMO)")
    ax.step(w.index, w.price_sim, where="pre", color=C["replay"], lw=0.9, label="Replay (actual bids)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(money))
    ax.set_ylabel("Price ($/MWh)")
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))
    ax.set_xlim(w.index[0], w.index[-1])
    ax.legend(loc="upper right", frameon=False, ncol=2)

    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"replay_validation_FY2024-25.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {ROOT / 'figures' / 'replay_validation_FY2024-25'}.png")


def main():
    r = pd.read_parquet(RESULTS).set_index("timestep")
    summary(r)
    weeks(r)
    scatter(r)
    error_patterns(r)
    duration_monthly(r)


if __name__ == "__main__":
    main()
