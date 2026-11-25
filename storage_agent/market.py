"""Market clearing. This is the only place where bids meet the realized price."""

from __future__ import annotations

from .battery import next_soc
from .config import BatteryConfig
from .types import BidPacket, ClearingResult


def clear(bids: BidPacket, price: float, battery: BatteryConfig, soc: float) -> ClearingResult:
    """Clear a bid packet against the realized spot price (price-taker).

    The packet must be feasible at the current SoC (checked here, so an
    infeasible packet can never be cleared). Every band priced through the spot
    price is dispatched in full; nothing is curtailed.
    """
    bids.validate(battery, soc)
    dis = sum(b.quantity for b in bids.discharge if price >= b.price)
    chg = sum(b.quantity for b in bids.charge if price <= b.price)

    revenue = price * (dis - chg) * battery.dt - battery.degradation_cost * (dis + chg) * battery.dt
    return ClearingResult(
        charge_mw=chg,
        discharge_mw=dis,
        revenue=revenue,
        soc_start=soc,
        soc_end=next_soc(battery, soc, chg, dis),
    )
