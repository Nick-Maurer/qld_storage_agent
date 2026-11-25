"""Baseline price forecasters and a perfect-foresight oracle."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..types import Forecast, State
from .base import Forecaster, horizon_index

DAY = 48    # intervals per day
WEEK = 336  # intervals per week


class Persistence(Forecaster):
    """The last observed price, repeated across the horizon."""

    name = "persistence"

    def predict(self, state: State, horizon: int) -> Forecast:
        last = float(state.history["price"].iloc[-1])
        return Forecast(horizon_index(state.timestamp, horizon), np.full(horizon, last))


class SeasonalMean(Forecaster):
    """The mean (or median) price at the same point in the cycle over the last n cycles.

    The last `period * n_periods` observations are reshaped to (n, period) and
    averaged into one cycle. The forecast for step h is cycle[h % period], so
    horizons longer than one period simply repeat the cycle.
    """

    name = "seasonal_mean"

    def __init__(self, period: int = DAY, n_periods: int = 1, stat: str = "mean"):
        if stat not in ("mean", "median"):
            raise ValueError("stat must be 'mean' or 'median'")
        self.period, self.n_periods, self.stat = period, n_periods, stat

    def predict(self, state: State, horizon: int) -> Forecast:
        prices = state.history["price"].to_numpy()
        n = min(self.n_periods, len(prices) // self.period)
        if n == 0:  # not enough history yet: fall back to persistence
            values = np.full(horizon, prices[-1])
        else:
            block = prices[-n * self.period:].reshape(n, self.period)
            cycle = block.mean(axis=0) if self.stat == "mean" else np.median(block, axis=0)
            values = cycle[np.arange(horizon) % self.period]
        return Forecast(horizon_index(state.timestamp, horizon), values)

    def params(self) -> dict:
        return {"period": self.period, "n_periods": self.n_periods, "stat": self.stat}


class SeasonalNaive(SeasonalMean):
    """The price exactly `lag` intervals ago (48 = yesterday, 336 = last week)."""

    name = "seasonal_naive"

    def __init__(self, lag: int = DAY):
        super().__init__(period=lag, n_periods=1)


class WeeklyProfile(SeasonalMean):
    """The mean price at the same (day-of-week, half-hour) over the last n weeks."""

    name = "weekly_profile"

    def __init__(self, n_weeks: int = 4, stat: str = "mean"):
        super().__init__(period=WEEK, n_periods=n_weeks, stat=stat)


class Oracle(Forecaster):
    """Perfect foresight: returns the true future prices.

    It is given the full price series when constructed. Near the end of the
    data the horizon is cut short rather than padded.
    """

    name = "oracle"

    def __init__(self, prices: pd.Series):
        self.prices = prices.sort_index()

    def predict(self, state: State, horizon: int) -> Forecast:
        start = self.prices.index.get_loc(state.timestamp)
        window = self.prices.iloc[start:start + horizon]
        return Forecast(pd.DatetimeIndex(window.index), window.to_numpy())
