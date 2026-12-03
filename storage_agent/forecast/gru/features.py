"""Feature construction for the GRU, shared by training and live forecasting.

For a forecast made at origin t (the first interval not yet observed), target
step h (h = 0..H-1, i.e. interval t+h) gets one feature row:
  - price, demand, wind, solar at t+h-lag for each lag (default 1, 2, 7, 14 days)
  - six calendar features (daily/weekly/annual sin, cos) of the target timestamp
Every lag is >= H, so every lagged value is observed before the origin.

Training and inference both go through `build_inputs`, so the model sees the
same features in the harness as it did in training.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from ...data import FREQ

STEP = pd.Timedelta(FREQ)
SERIES = ("price", "demand", "wind", "solar")
CALENDAR = ("daily_sin", "daily_cos", "weekly_sin", "weekly_cos", "annual_sin", "annual_cos")


@dataclass(frozen=True)
class FeatureSpec:
    lags: tuple[int, ...] = (48, 96, 336, 672)   # intervals: 1, 2, 7, 14 days
    horizon: int = 48
    series: tuple[str, ...] = SERIES

    def __post_init__(self):
        object.__setattr__(self, "lags", tuple(int(x) for x in self.lags))
        object.__setattr__(self, "series", tuple(self.series))
        if min(self.lags) < self.horizon:
            raise ValueError("Every lag must be >= horizon so all inputs precede the forecast origin")
        if self.series[0] != "price":
            raise ValueError("price must be the first series (it is the target)")

    @property
    def max_lag(self) -> int:
        return max(self.lags)

    @property
    def input_size(self) -> int:
        return len(self.lags) * len(self.series) + len(CALENDAR)

    def feature_names(self) -> list[str]:
        lagged = [f"{s}_lag{lag}" for lag in self.lags for s in self.series]
        return lagged + list(CALENDAR)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Scaler:
    """Per-series mean and population std, fit on training rows only."""
    mean: dict[str, float]
    scale: dict[str, float]

    @classmethod
    def fit(cls, df: pd.DataFrame, series=SERIES) -> "Scaler":
        mean = df[list(series)].mean()
        scale = df[list(series)].std(ddof=0).replace(0, 1)
        return cls({k: float(v) for k, v in mean.items()}, {k: float(v) for k, v in scale.items()})

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        cols = list(self.mean)
        mean = np.array([self.mean[c] for c in cols])
        scale = np.array([self.scale[c] for c in cols])
        return ((df[cols].to_numpy(dtype=float) - mean) / scale).astype(np.float32)

    def inverse_price(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=np.float64) * self.scale["price"] + self.mean["price"]

    def to_dict(self) -> dict:
        return {"mean": self.mean, "scale": self.scale}


def calendar_features(index: pd.DatetimeIndex) -> np.ndarray:
    """Six cyclical calendar features per timestamp, shape (N, 6)."""
    day_fraction = (index.hour * 60 + index.minute) / (24 * 60)
    year_days = np.where(index.is_leap_year, 366, 365)
    phases = [
        day_fraction,
        (index.dayofweek + day_fraction) / 7,
        (index.dayofyear - 1 + day_fraction) / year_days,
    ]
    cols = []
    for frac in phases:
        angle = 2 * np.pi * np.asarray(frac, dtype=float)
        cols += [np.sin(angle), np.cos(angle)]
    return np.stack(cols, axis=-1).astype(np.float32)


def build_inputs(scaled: np.ndarray, calendar_targets: np.ndarray,
                 target_rows: np.ndarray, lags) -> np.ndarray:
    """Model inputs of shape (B, H, F).

    `target_rows` (B, H) are positions of the target intervals in the same
    coordinates as `scaled`; the lagged rows `target_rows - lag` must exist in
    `scaled`. `calendar_targets` (B, H, 6) holds the targets' calendar features.
    """
    history = [scaled[target_rows - lag] for lag in lags]
    return np.concatenate([*history, calendar_targets], axis=-1)


def inference_inputs(history: pd.DataFrame, origin: pd.Timestamp,
                     spec: FeatureSpec, scaler: Scaler) -> np.ndarray:
    """Inputs (1, H, F) for one forecast, using only data strictly before `origin`."""
    tail = history.iloc[-spec.max_lag:]
    if len(tail) < spec.max_lag:
        raise ValueError(f"GRU needs {spec.max_lag} intervals of history, got {len(tail)}")
    if tail.index[-1] != origin - STEP:
        raise ValueError(f"History must end one interval before the origin {origin}, ends {tail.index[-1]}")
    if tail.index[-1] - tail.index[0] != (spec.max_lag - 1) * STEP:
        raise ValueError("History has gaps: the lagged inputs would be misaligned")
    scaled = scaler.transform(tail)
    target_rows = spec.max_lag + np.arange(spec.horizon)[None, :]
    targets = pd.date_range(origin, periods=spec.horizon, freq=FREQ)
    return build_inputs(scaled, calendar_features(targets)[None], target_rows, spec.lags)


class WindowDataset:
    """All forecast windows over a continuous dataset, for training and backtests."""

    def __init__(self, data: pd.DataFrame, spec: FeatureSpec, scaler: Scaler):
        self.index = data.index
        self.spec = spec
        self.scaled = scaler.transform(data)
        self.calendar = calendar_features(data.index)

    def origins(self, start, end) -> np.ndarray:
        """Positions of eligible forecast origins in [start, end] (inclusive).

        An origin is eligible if all its lagged inputs exist and its whole
        target window lies inside [start, end].
        """
        lo = self.index.searchsorted(pd.Timestamp(start), side="left")
        hi = self.index.searchsorted(pd.Timestamp(end), side="right")  # one past the last row
        first = max(lo, self.spec.max_lag)
        last = hi - self.spec.horizon  # last origin whose window ends at hi - 1
        return np.arange(first, last + 1) if last >= first else np.arange(0)

    def target_rows(self, positions: np.ndarray) -> np.ndarray:
        return np.asarray(positions)[:, None] + np.arange(self.spec.horizon)

    def batch(self, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rows = self.target_rows(positions)
        x = build_inputs(self.scaled, self.calendar[rows], rows, self.spec.lags)
        y = self.scaled[rows, 0]
        return x, y

    def iter_batches(self, positions: np.ndarray, batch_size: int):
        for i in range(0, len(positions), batch_size):
            yield self.batch(positions[i:i + batch_size])
