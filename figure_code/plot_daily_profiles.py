"""Average daily profiles for QLD, FY2024-25.

Left:  demand (MW) and spot price ($/MWh) on twin y-axes.
Right: wind and solar output (MW).

Solid lines show the central estimate across all days of the year for each
half-hour interval; shaded bands show the inter-quantile range (default IQR).

Usage:
    python figure_code/plot_daily_profiles.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "QLD_FY2024-25_scada.csv"
OUT_DIR = ROOT / "figures"
OUT_NAME = "daily_profiles_FY2024-25"

CENTRAL = "mean"      # "mean" or "median"
BAND = (0.25, 0.75)   # lower / upper quantiles for the shaded band
BAND_ALPHA = 0.20

COLORS = {
    "demand": "#2a78d6",  # blue
    "price": "#eb6834",   # orange
    "wind": "#1baf7a",    # aqua
    "solar": "#eda100",   # yellow
}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.grid": True,
    "grid.color": "#e5e5e5",
    "grid.linewidth": 0.6,
    "savefig.dpi": 300,
})


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_profiles(path: Path) -> pd.DataFrame:
    """Return central / lower / upper statistics per half-hour of day.

    Timesteps are period-ending (AEMO convention), so 00:00 is mapped to hour
    24.0 and the x-axis runs 0.5 .. 24.0.
    """
    df = pd.read_csv(path, parse_dates=["timestep"])
    df = df.rename(columns={"price_$/MWh": "price", "demand_MW": "demand",
                            "wind_MW": "wind", "solar_MW": "solar"})
    ts = df["timestep"]
    hour = ts.dt.hour + ts.dt.minute / 60
    df["hour"] = hour.where(hour > 0, 24.0)

    cols = ["demand", "price", "wind", "solar"]
    g = df.groupby("hour")[cols]
    centre = g.mean() if CENTRAL == "mean" else g.median()
    lo, hi = g.quantile(BAND[0]), g.quantile(BAND[1])
    return pd.concat({"centre": centre, "lo": lo, "hi": hi}, axis=1)


def plot_series(ax, stats, col, label):
    c = COLORS[col]
    x = stats.index
    ax.fill_between(x, stats[("lo", col)], stats[("hi", col)],
                    color=c, alpha=BAND_ALPHA, linewidth=0)
    (line,) = ax.plot(x, stats[("centre", col)], color=c, lw=1.8, label=label)
    return line


def format_hour_axis(ax):
    ax.set_xlim(0, 24)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(4))
    ax.xaxis.set_minor_locator(mticker.MultipleLocator(1))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):02d}:00"))
    ax.set_xlabel("Time of day (AEST)")


# ----------------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------------
def main():
    stats = load_profiles(DATA_FILE)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(7.2, 2.9), constrained_layout=True)
    fig.get_layout_engine().set(wspace=0.12)  # extra gap between panels

    # --- Left: demand + price (twin axes) ---------------------------------
    ax_p = ax_l.twinx()
    ax_p.grid(False)
    ax_p.spines["top"].set_visible(False)
    l1 = plot_series(ax_l, stats, "demand", "Demand")
    l2 = plot_series(ax_p, stats, "price", "Price")

    ax_l.set_ylabel("Demand (MW)", color=COLORS["demand"])
    ax_p.set_ylabel("Price ($/MWh)", color=COLORS["price"])
    ax_l.tick_params(axis="y", colors=COLORS["demand"])
    ax_p.tick_params(axis="y", colors=COLORS["price"])
    ax_l.spines["left"].set_color(COLORS["demand"])
    ax_p.spines["right"].set_color(COLORS["price"])
    ax_p.spines["left"].set_visible(False)
    ax_p.axhline(0, color="#999999", lw=0.6, ls=":")
    ax_l.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax_l.set_title("(a) Demand and price")
    format_hour_axis(ax_l)
    ax_l.legend([l1, l2], [l1.get_label(), l2.get_label()],
                loc="upper left", frameon=False)

    # --- Right: wind + solar ----------------------------------------------
    plot_series(ax_r, stats, "wind", "Wind")
    plot_series(ax_r, stats, "solar", "Solar")
    ax_r.set_ylabel("Generation (MW)")
    ax_r.set_ylim(bottom=0)
    ax_r.spines["right"].set_visible(False)
    ax_r.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax_r.set_title("(b) Wind and solar output")
    format_hour_axis(ax_r)
    ax_r.legend(loc="upper left", frameon=False)

    OUT_DIR.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{OUT_NAME}.{ext}", bbox_inches="tight")
    print(f"Saved to {OUT_DIR / OUT_NAME}.{{pdf,png}}")


if __name__ == "__main__":
    main()
