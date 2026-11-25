"""Summary statistics for a simulation run."""

from __future__ import annotations

import pandas as pd

from .config import BatteryConfig

INTERVALS_PER_YEAR = 365 * 48


def summarize(results: pd.DataFrame, battery: BatteryConfig) -> dict:
    dt = battery.dt
    n = len(results)
    dis_mwh = float((results["discharge_mw"] * dt).sum())
    chg_mwh = float((results["charge_mw"] * dt).sum())
    total = float(results["revenue"].sum())

    def vwap(qty_col):
        q = results[qty_col]
        return float((results["price"] * q).sum() / q.sum()) if q.sum() > 0 else float("nan")

    dis_price, chg_price = vwap("discharge_mw"), vwap("charge_mw")
    return {
        "n_intervals": n,
        "start": str(results["timestamp"].iloc[0]),
        "end": str(results["timestamp"].iloc[-1]),
        "total_revenue": total,
        "revenue_per_mw_yr": total * (INTERVALS_PER_YEAR / n) / battery.p_max,
        "discharged_mwh": dis_mwh,
        "charged_mwh": chg_mwh,
        # Full cycles: energy withdrawn from storage / usable capacity.
        "cycles": dis_mwh / battery.eta_d / (battery.soc_max - battery.soc_min),
        "pct_discharging": float((results["discharge_mw"] > 0).mean() * 100),
        "pct_charging": float((results["charge_mw"] > 0).mean() * 100),
        "avg_discharge_price": dis_price,
        "avg_charge_price": chg_price,
        "avg_spread_captured": dis_price - chg_price,
        "soc_initial": float(results["soc_start"].iloc[0]),
        "soc_final": float(results["soc_end"].iloc[-1]),
    }
