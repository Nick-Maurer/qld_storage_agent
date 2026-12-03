"""Fig (a): the value of the forecasting module. Cumulative FY2024-25 energy-market revenue of a
new 100 MW / 200 MWh battery in QLD, as a price taker on the actual 30-min QLD prices.

All three use the same value-to-go DP bidder, so only the forecast changes:
  Perfect foresight   oracle forecast (the true prices over a 48-h horizon) + DP bidder; the
                      ceiling for any forecaster (a full-year DP gives the same revenue to 0.001%)
  Our forecast        deployed GRU (models/gru/LATEST) + DP bidder
  Seasonal naive      yesterday's prices + DP bidder

All runs start at 50% SoC. Simulations are cached in outputs/entrant100__*/ (pass --rerun to redo).

Usage:
    python figure_code/plot_forecast_value.py [--rerun]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from storage_agent.agent import StorageAgent  # noqa: E402
from storage_agent.bidding import ValueToGoBidder  # noqa: E402
from storage_agent.config import BatteryConfig, SimConfig  # noqa: E402
from storage_agent.data import load_market_data  # noqa: E402
from storage_agent.forecast import Oracle, SeasonalNaive  # noqa: E402
from storage_agent.simulation import Simulator  # noqa: E402

OUT_DIR = ROOT / "figures"
OUT_NAME = "fig_a_forecast_value_FY2024-25"
BATTERY = BatteryConfig(p_max=100.0, e_max=200.0)
PREFIX = "entrant100"

ORACLE, OURS, NAIVE = "Perfect foresight", "Our forecast (GRU)", "Seasonal naive"
# Categorical slots of the reference palette; the perfect-foresight bound is neutral.
STYLE = {
    ORACLE: dict(color="#666666", lw=1.4, ls=(0, (4, 2))),
    OURS:  dict(color="#257de0", lw=2.0, ls="-"),
    NAIVE: dict(color="#00b894", lw=1.6, ls="-"),
}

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


def simulate(name: str, make_agent, data: pd.DataFrame, rerun: bool) -> pd.Series:
    """Revenue per interval ($), indexed by period-ending timestamp; cached in outputs/."""
    run = f"{PREFIX}__{name}"
    path = ROOT / "outputs" / run / "results.parquet"
    if rerun or not path.exists():
        sim = Simulator(make_agent(), data, BATTERY, SimConfig(run_name=run))
        sim.save(sim.run())
    return pd.read_parquet(path).set_index("timestamp")["revenue"]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rerun", action="store_true", help="re-run the cached simulations")
    a = p.parse_args(argv)

    data = load_market_data()
    from storage_agent.forecast.gru import GRUForecaster  # needs torch

    def dp_agent(forecaster):
        return lambda: StorageAgent(forecaster(), ValueToGoBidder(backend="dp"))

    revenue = {
        ORACLE: simulate("oracle__value_dp", dp_agent(lambda: Oracle(data["price"])), data, a.rerun),
        OURS: simulate("gru__value_dp", dp_agent(GRUForecaster.from_registry), data, a.rerun),
        NAIVE: simulate("seasonal_naive__value_dp", dp_agent(lambda: SeasonalNaive(lag=48)), data, a.rerun),
    }
    cumulative = {k: revenue[k].cumsum() / 1e6 for k in (ORACLE, OURS, NAIVE)}

    fig, ax = plt.subplots(figsize=(6.5, 3.6), layout="constrained")
    for name, c in cumulative.items():
        # Total in the legend (escaped $ so matplotlib does not read it as mathtext)
        ax.plot(c.index, c.to_numpy(), label=f"{name} (\\${c.iloc[-1]:.1f}M)", **STYLE[name])
    ax.set_ylabel("Cumulative revenue ($ million)")
    ax.set_ylim(bottom=0)
    ax.set_xlim(pd.Timestamp("2024-07-01"), max(c.index[-1] for c in cumulative.values()))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(plt.FuncFormatter(
        lambda x, _: (lambda d: f"{d:%b}\n{d:%Y}" if d.month in (1, 7) else f"{d:%b}")(mdates.num2date(x))))
    ax.legend(loc="upper left", frameon=False)

    OUT_DIR.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{OUT_NAME}.{ext}", bbox_inches="tight")
    print(f"Saved {OUT_DIR / OUT_NAME}.pdf/.png")

    tot = pd.Series({k: v.sum() for k, v in revenue.items()})
    table = pd.DataFrame({"revenue_$M": tot / 1e6,
                          "pct_of_perfect_foresight": 100 * tot / tot[ORACLE]})
    print(table.round(2).to_string())
    gap = (tot[OURS] - tot[NAIVE]) / (tot[ORACLE] - tot[NAIVE])
    print(f"GRU vs seasonal naive: +${(tot[OURS] - tot[NAIVE]) / 1e6:.2f}M "
          f"(+{100 * (tot[OURS] / tot[NAIVE] - 1):.1f}%); closes {100 * gap:.1f}% of the naive -> "
          f"perfect-foresight gap")


if __name__ == "__main__":
    main()
