"""Placeholder bidders that exercise the harness. They are not real strategies."""

from __future__ import annotations

import numpy as np

from ..config import MARKET_CAP, MARKET_FLOOR
from ..types import BidBand, BidPacket, Forecast, State
from .base import Bidder


class IdleBidder(Bidder):
    """Never bids. Gives a zero-revenue baseline."""

    name = "idle"

    def bid(self, state: State, forecast: Forecast) -> BidPacket:
        return BidPacket()


class ThresholdBidder(Bidder):
    """One band per side at forecast quantiles over the horizon.

    Bid to charge at the q_low quantile of forecast prices and offer to
    discharge at the q_high quantile, each for the largest feasible quantity. The discharge
    price is kept at least `min_spread` above the charge price.
    """

    name = "threshold"

    def __init__(self, q_low: float = 0.25, q_high: float = 0.75, min_spread: float = 10.0):
        self.q_low, self.q_high, self.min_spread = q_low, q_high, min_spread

    def bid(self, state: State, forecast: Forecast) -> BidPacket:
        lo, hi = np.quantile(forecast.price, [self.q_low, self.q_high])
        charge_price = float(np.clip(lo, MARKET_FLOOR, MARKET_CAP - self.min_spread))
        discharge_price = float(min(max(hi, charge_price + self.min_spread), MARKET_CAP))
        return BidPacket(discharge=[BidBand(discharge_price, state.max_discharge_mw)],
                         charge=[BidBand(charge_price, state.max_charge_mw)])

    def params(self) -> dict:
        return {"q_low": self.q_low, "q_high": self.q_high, "min_spread": self.min_spread}
