"""Configuration dataclasses for the battery and the simulation."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Optional

# NEM market price limits ($/MWh). The cap changes each FY; 17,500 applies to FY24-25.
MARKET_FLOOR = -1000.0
MARKET_CAP = 17500.0
MAX_BANDS = 10


@dataclass(frozen=True)
class BatteryConfig:
    p_max: float = 100.0            # MW, charge and discharge power limit
    e_max: float = 200.0            # MWh, energy capacity
    soc_min: float = 0.0            # MWh
    soc_max: Optional[float] = None  # MWh, defaults to e_max
    soc_init: Optional[float] = None  # MWh, defaults to 0.5 * e_max
    rte: float = 0.90               # round-trip efficiency
    dt: float = 0.5                 # hours per interval
    degradation_cost: float = 0.0   # $/MWh of throughput (charge + discharge)

    def __post_init__(self):
        if self.soc_max is None:
            object.__setattr__(self, "soc_max", self.e_max)
        if self.soc_init is None:
            object.__setattr__(self, "soc_init", 0.5 * self.e_max)
        if not (0 <= self.soc_min <= self.soc_init <= self.soc_max <= self.e_max):
            raise ValueError("Require 0 <= soc_min <= soc_init <= soc_max <= e_max")
        if not (0 < self.rte <= 1):
            raise ValueError("rte must be in (0, 1]")

    @property
    def eta_c(self) -> float:
        return math.sqrt(self.rte)

    @property
    def eta_d(self) -> float:
        return math.sqrt(self.rte)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SimConfig:
    train_start: str = "2022-07-01 00:30"
    train_end: str = "2024-07-01 00:00"      # inclusive, period-ending
    sim_start: str = "2024-07-01 00:30"
    sim_end: str = "2025-07-01 00:00"        # inclusive, period-ending
    horizon: int = 96                        # forecast intervals (48 h)
    run_name: str = "run"
    output_dir: str = "outputs"
    save_forecasts: bool = False
    log_every: int = 1000
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)
