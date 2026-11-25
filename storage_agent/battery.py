"""Battery physics: power and energy limits, and the SoC update."""

from __future__ import annotations

from .config import BatteryConfig


def max_discharge_mw(battery: BatteryConfig, soc: float) -> float:
    """Largest discharge power the battery can deliver this interval."""
    energy_limit = max(soc - battery.soc_min, 0.0) * battery.eta_d / battery.dt
    return min(battery.p_max, energy_limit)


def max_charge_mw(battery: BatteryConfig, soc: float) -> float:
    """Largest charge power the battery can absorb this interval."""
    energy_limit = max(battery.soc_max - soc, 0.0) / (battery.eta_c * battery.dt)
    return min(battery.p_max, energy_limit)


def next_soc(battery: BatteryConfig, soc: float, charge_mw: float, discharge_mw: float) -> float:
    """SoC after one interval. Result is clipped to [soc_min, soc_max] to remove float noise."""
    soc_new = soc + battery.eta_c * charge_mw * battery.dt - discharge_mw * battery.dt / battery.eta_d
    return min(max(soc_new, battery.soc_min), battery.soc_max)
