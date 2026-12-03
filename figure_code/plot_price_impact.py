"""Fig (b): the impact of the price-taking assumption. A new battery entering the QLD energy market,
running our agent (GRU + value-to-go DP bidder), on the merit-order replay of FY2024-25
(2024-08-01 .. 2025-06-30, 5-min; no July bid data).

  price taker   cleared against the replay prices, which it cannot move
  price maker   its bands added to everyone's actual bids; the market clears with them in the stack

Panels:
  (i)  cumulative revenue of the 100 MW / 200 MWh battery, price taker vs price maker
  (ii) annual revenue vs power rating (2-hour batteries), with the % revenue drop taker -> maker

Reads outputs/entrant/p{MW}/ written by scripts/run_price_maker.py.

Usage:
    python figure_code/plot_price_impact.py [--runs outputs/entrant] [--base 100]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "figures"
OUT_NAME = "fig_b_price_impact_FY2024-25"

TAKER, MAKER = "Price taker", "Price maker"
STYLE = {TAKER: dict(color="#257de0", lw=2.0, ls="-", marker="o"),
         MAKER: dict(color="#f47230", lw=2.0, ls="-", marker="s")}
ARROW_COLOR = "#444444"
ARROW_MIN_GAP = 0.06    # draw an arrow when the taker-maker gap is at least this share of the y-axis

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
    "grid.color": "#e5e5e5",
    "grid.linewidth": 0.6,
    "savefig.dpi": 300,
})


def load_sweep(runs: Path) -> pd.DataFrame:
    rows = []
    for f in runs.glob("p*/summary.json"):
        s = json.loads(f.read_text())
        pe = s["price_effect_maker_minus_replay"]
        rows.append({
            "p_max_mw": s["battery"]["p_max_mw"], "e_max_mwh": s["battery"]["e_max_mwh"],
            "taker_$M": s["revenue"]["price_taker"]["revenue"] / 1e6,
            "maker_$M": s["revenue"]["price_maker"]["revenue"] / 1e6,
            "maker/taker": s["revenue"]["maker_over_taker"],
            "taker_cycles": s["revenue"]["price_taker"]["cycles"],
            "maker_cycles": s["revenue"]["price_maker"]["cycles"],
            "mean_price_change": pe["mean_change"],
            "share_intervals_changed": pe["share_intervals_changed"],
            "n_above_1000_replay": pe["intervals_above_1000"]["replay"],
            "n_above_1000_maker": pe["intervals_above_1000"]["price_maker"],
            "n_negative_replay": pe["intervals_negative"]["replay"],
            "n_negative_maker": pe["intervals_negative"]["price_maker"],
        })
    if not rows:
        raise FileNotFoundError(f"no runs in {runs}; run scripts/run_price_maker.py first")
    return pd.DataFrame(rows).sort_values("p_max_mw").set_index("p_max_mw")


def month_fmt(x, _):
    d = mdates.num2date(x)
    return f"{d:%b}\n{d:%Y}" if d.month in (1, 8) else f"{d:%b}"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, default=ROOT / "outputs" / "entrant")
    p.add_argument("--base", type=float, default=100.0, help="power rating (MW) shown in panel (i)")
    a = p.parse_args(argv)

    sweep = load_sweep(a.runs)
    base = pd.read_parquet(a.runs / f"p{a.base:g}" / "results_5min.parquet").set_index("timestep")
    cum = {TAKER: base.pt_revenue.cumsum() / 1e6, MAKER: base.pm_revenue.cumsum() / 1e6}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 3.0), layout="constrained",
                                   gridspec_kw=dict(width_ratios=[1.35, 1]))
    gap = 100 * (cum[MAKER].iloc[-1] / cum[TAKER].iloc[-1] - 1)
    for name, c in cum.items():
        st = {k: v for k, v in STYLE[name].items() if k != "marker"}
        extra = f", {gap:.0f}%" if name == MAKER else ""
        ax1.plot(c.index, c.to_numpy(), label=f"{name} (\\${c.iloc[-1]:.1f}M{extra})", **st)
    e_base = sweep.loc[a.base, "e_max_mwh"]
    ax1.set_title(f"(i) {a.base:g} MW / {e_base:g} MWh battery", fontsize=9, loc="left")
    ax1.set_ylabel("Cumulative revenue ($ million)")
    ax1.set_ylim(bottom=0)
    ax1.set_xlim(base.index[0].floor("D"), base.index[-1])
    ax1.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(8, 10, 12, 2, 4, 6)))
    ax1.xaxis.set_major_formatter(plt.FuncFormatter(month_fmt))
    ax1.legend(loc="upper left", frameon=False)

    x = sweep.index.to_numpy()
    ax2.plot(x, sweep["taker_$M"], label=TAKER, ms=4, **STYLE[TAKER])
    ax2.plot(x, sweep["maker_$M"], label=MAKER, ms=4, **STYLE[MAKER])
    ax2.set_title("(ii) Revenue vs battery size (2-hour)", fontsize=9, loc="left")
    ax2.set_xlabel("Battery power rating (MW)")
    ax2.set_ylabel("Revenue ($ million)")
    ax2.set_xticks(x)
    ax2.set_xlim(0, x.max() * 1.08)
    ax2.set_ylim(0, sweep["taker_$M"].max() * 1.05)
    # Revenue drop from taker to maker: an arrow where the gap is visible, a label alone where the
    # two points nearly touch.
    span = ax2.get_ylim()[1] - ax2.get_ylim()[0]
    for mw, r in sweep.iterrows():
        top, bot = r["taker_$M"], r["maker_$M"]
        label = f"−{100 * (1 - r['maker/taker']):.0f}%"
        if (top - bot) / span >= ARROW_MIN_GAP:
            ax2.annotate("", xy=(mw, bot), xytext=(mw, top),
                         arrowprops=dict(arrowstyle="-|>", color=ARROW_COLOR, lw=0.9,
                                         shrinkA=4, shrinkB=4, mutation_scale=7))
            ax2.annotate(label, (mw, (top + bot) / 2), textcoords="offset points", xytext=(4, 0),
                         ha="left", va="center", fontsize=7, color=ARROW_COLOR)
        else:   # above the taker point, where the plot is empty
            ax2.annotate(label, (mw, top), textcoords="offset points", xytext=(0, 10),
                         ha="center", va="bottom", fontsize=7, color=ARROW_COLOR)
    ax2.legend(loc="upper left", frameon=False)

    OUT_DIR.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{OUT_NAME}.{ext}", bbox_inches="tight")
    print(f"Saved {OUT_DIR / OUT_NAME}.pdf/.png")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(sweep.round(3).to_string())


if __name__ == "__main__":
    main()
