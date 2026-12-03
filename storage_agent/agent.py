"""The storage agent: a forecaster followed by a bidder."""

from __future__ import annotations

from .bidding.base import Bidder
from .forecast.base import Forecaster
from .types import BidPacket, Forecast, State


class StorageAgent:
    def __init__(self, forecaster: Forecaster, bidder: Bidder, horizon: int = 96):
        self.forecaster, self.bidder, self.horizon = forecaster, bidder, horizon

    @property
    def effective_horizon(self) -> int:
        """The requested horizon, capped at what the forecaster can produce."""
        cap = self.forecaster.max_horizon
        return self.horizon if cap is None else min(self.horizon, cap)

    def act(self, state: State) -> tuple[Forecast, BidPacket]:
        forecast = self.forecaster.predict(state, self.effective_horizon)
        bids = self.bidder.bid(state, forecast)
        bids.validate(state.battery, state.soc_mwh)
        return forecast, bids

    def describe(self) -> dict:
        return {
            "forecaster": {"name": self.forecaster.name, "params": self.forecaster.params()},
            "bidder": {"name": self.bidder.name, "params": self.bidder.params()},
            "horizon": self.horizon,
            "effective_horizon": self.effective_horizon,
        }
