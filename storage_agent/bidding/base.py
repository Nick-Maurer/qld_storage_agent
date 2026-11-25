"""Bidder interface. The real bidding strategy plugs in here."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..types import BidPacket, Forecast, State


class Bidder(ABC):
    """Turns a State and a Forecast into a BidPacket.

    A bidder may keep internal state between intervals (e.g. a planned
    schedule). The simulator calls `reset()` once before each run.
    """

    name: str = "bidder"

    def reset(self) -> None:
        """Clear any internal state before a new run."""

    @abstractmethod
    def bid(self, state: State, forecast: Forecast) -> BidPacket:
        ...

    def params(self) -> dict:
        return {}
