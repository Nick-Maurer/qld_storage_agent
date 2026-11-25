"""Core data types shared by the agent, the market and the harness."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .battery import max_charge_mw, max_discharge_mw
from .config import MARKET_CAP, MARKET_FLOOR, MAX_BANDS, BatteryConfig


class InvalidBidError(ValueError):
    """Raised when a bid packet breaks a market or battery rule."""


@dataclass(frozen=True)
class State:
    """What the agent knows when it bids for one interval.

    `timestamp` is the period-ending time of the interval being bid.
    `history` holds only realized data strictly before that interval.
    """
    timestamp: pd.Timestamp
    step: int
    soc_mwh: float
    history: pd.DataFrame
    battery: BatteryConfig

    @property
    def max_discharge_mw(self) -> float:
        """Largest discharge quantity that can be offered this interval."""
        return max_discharge_mw(self.battery, self.soc_mwh)

    @property
    def max_charge_mw(self) -> float:
        """Largest charge quantity that can be bid this interval."""
        return max_charge_mw(self.battery, self.soc_mwh)


@dataclass
class Forecast:
    """A price forecast over the horizon starting at the current interval.

    `quantiles` maps a level (e.g. 0.1) to an array of shape (H,).
    `scenarios` is an array of shape (S, H).
    """
    timestamps: pd.DatetimeIndex
    price: np.ndarray
    quantiles: Optional[dict[float, np.ndarray]] = None
    scenarios: Optional[np.ndarray] = None

    def __post_init__(self):
        self.price = np.asarray(self.price, dtype=float)
        if len(self.timestamps) != len(self.price):
            raise ValueError("Forecast timestamps and price must have the same length")

    @property
    def horizon(self) -> int:
        return len(self.price)


@dataclass(frozen=True)
class BidBand:
    price: float     # $/MWh
    quantity: float  # MW


@dataclass
class BidPacket:
    """NEM-style bids for one interval.

    A discharge band clears if spot >= band.price.
    A charge band clears if spot <= band.price.
    Bands are kept sorted by price (ascending) so the packet has one canonical form.
    """
    discharge: list[BidBand] = field(default_factory=list)
    charge: list[BidBand] = field(default_factory=list)

    def __post_init__(self):
        self.discharge = sorted((BidBand(float(b.price), float(b.quantity)) for b in self.discharge),
                                key=lambda b: b.price)
        self.charge = sorted((BidBand(float(b.price), float(b.quantity)) for b in self.charge),
                             key=lambda b: b.price)

    def validate(self, battery: BatteryConfig, soc: float, tol: float = 1e-9) -> None:
        """Raise InvalidBidError unless the packet is valid and physically feasible.

        Feasible means that if every band on a side cleared, the battery could
        deliver that total from its current SoC (power and energy limits).
        """
        limits = {"discharge": max_discharge_mw(battery, soc), "charge": max_charge_mw(battery, soc)}
        for side, bands in (("discharge", self.discharge), ("charge", self.charge)):
            if len(bands) > MAX_BANDS:
                raise InvalidBidError(f"{side}: {len(bands)} bands exceeds the limit of {MAX_BANDS}")
            for b in bands:
                if not (math.isfinite(b.price) and math.isfinite(b.quantity)):
                    raise InvalidBidError(f"{side}: non-finite band {b}")
                if not (MARKET_FLOOR <= b.price <= MARKET_CAP):
                    raise InvalidBidError(f"{side}: price {b.price} outside [{MARKET_FLOOR}, {MARKET_CAP}]")
                if b.quantity < 0:
                    raise InvalidBidError(f"{side}: negative quantity {b.quantity}")
            total = sum(b.quantity for b in bands)
            if total > limits[side] + tol:
                raise InvalidBidError(
                    f"{side}: total {total:.4f} MW exceeds the feasible {limits[side]:.4f} MW "
                    f"(p_max {battery.p_max} MW, soc {soc:.4f} MWh)")
        dis = [b.price for b in self.discharge if b.quantity > 0]
        chg = [b.price for b in self.charge if b.quantity > 0]
        if dis and chg and max(chg) >= min(dis):
            raise InvalidBidError(
                f"Charge price {max(chg)} >= discharge price {min(dis)}: one spot price could clear both")

    def to_flat(self) -> dict[str, float]:
        """Flatten into fixed-width columns dis_p1..N, dis_q1..N, chg_p1..N, chg_q1..N."""
        out: dict[str, float] = {}
        for prefix, bands in (("dis", self.discharge), ("chg", self.charge)):
            for i in range(MAX_BANDS):
                b = bands[i] if i < len(bands) else None
                out[f"{prefix}_p{i + 1}"] = b.price if b else np.nan
                out[f"{prefix}_q{i + 1}"] = b.quantity if b else np.nan
        return out

    @classmethod
    def from_flat(cls, row) -> "BidPacket":
        sides = {}
        for prefix in ("dis", "chg"):
            bands = []
            for i in range(1, MAX_BANDS + 1):
                p, q = row[f"{prefix}_p{i}"], row[f"{prefix}_q{i}"]
                if not (pd.isna(p) or pd.isna(q)):
                    bands.append(BidBand(p, q))
            sides[prefix] = bands
        return cls(discharge=sides["dis"], charge=sides["chg"])


@dataclass(frozen=True)
class ClearingResult:
    charge_mw: float
    discharge_mw: float
    revenue: float
    soc_start: float
    soc_end: float


@dataclass
class StepRecord:
    timestamp: pd.Timestamp
    price: float
    result: ClearingResult
    bids: BidPacket
    forecast: Optional[Forecast] = None

    def to_row(self) -> dict:
        r = self.result
        row = {
            "timestamp": self.timestamp,
            "price": self.price,
            "revenue": r.revenue,
            "soc_start": r.soc_start,
            "soc_end": r.soc_end,
            "charge_mw": r.charge_mw,
            "discharge_mw": r.discharge_mw,
        }
        row.update(self.bids.to_flat())
        return row
