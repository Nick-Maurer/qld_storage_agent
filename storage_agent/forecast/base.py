"""Forecaster interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from ..data import FREQ
from ..types import Forecast, State


def horizon_index(start: pd.Timestamp, horizon: int) -> pd.DatetimeIndex:
    """Period-ending timestamps for `horizon` intervals starting at `start`."""
    return pd.date_range(start, periods=horizon, freq=FREQ)


class Forecaster(ABC):
    """Turns a State into a Forecast.

    `predict` must use only `state.history`, which holds realized data strictly
    before `state.timestamp`. The Oracle is the one deliberate exception.
    """

    name: str = "forecaster"

    def fit(self, train_df: pd.DataFrame) -> None:
        """Fit on the training window. Baselines do not need this."""

    @abstractmethod
    def predict(self, state: State, horizon: int) -> Forecast:
        ...

    def params(self) -> dict:
        return {}
