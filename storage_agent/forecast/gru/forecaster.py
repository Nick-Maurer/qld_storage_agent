"""Harness-facing GRU forecaster: loads a trained version and forecasts each interval."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
import torch

from ... import registry
from ...types import Forecast, State
from ..base import Forecaster, horizon_index
from .features import inference_inputs
from .train import MODEL_NAME, TrainedGRU, load_trained


class GRUForecaster(Forecaster):
    """Wraps a model trained offline. `fit` does not train; it checks for data leakage.

    Its maximum horizon is the model's horizon (48 by default): requests for a
    longer horizon return 48 steps.
    """

    name = "gru"

    def __init__(self, trained: TrainedGRU, version: Optional[str] = None,
                 path: Optional[Path] = None, allow_overlap: bool = False):
        self.trained, self.version, self.path = trained, version, path
        self.allow_overlap = allow_overlap
        self.max_horizon = trained.spec.horizon
        self.trained.model.eval()

    @classmethod
    def from_registry(cls, version: Optional[str] = None, root: Path = registry.MODELS_DIR,
                      name: str = MODEL_NAME, **kw) -> "GRUForecaster":
        """Load a saved version; with version=None, the deployed (LATEST) one."""
        trained, version, path = load_trained(version, root, name)
        return cls(trained, version, path, **kw)

    def fit(self, train_df: pd.DataFrame) -> None:
        """Refuse a model that has seen data from the simulation window."""
        through = self.trained.config.trained_through
        if len(train_df) and through > train_df.index[-1] and not self.allow_overlap:
            raise ValueError(
                f"GRU version {self.version} was trained on data through {through}, after the "
                f"harness training window ends ({train_df.index[-1]}). Its forecasts would leak "
                f"simulation-period prices. Retrain on earlier data or pass allow_overlap=True.")

    def predict(self, state: State, horizon: int) -> Forecast:
        h = min(horizon, self.max_horizon)
        x = inference_inputs(state.history, state.timestamp, self.trained.spec, self.trained.scaler)
        with torch.inference_mode():
            y = self.trained.model(torch.from_numpy(x)).numpy()[0, :h]
        return Forecast(horizon_index(state.timestamp, h), self.trained.scaler.inverse_price(y))

    def params(self) -> dict:
        cfg = self.trained.config
        return {
            "version": self.version,
            "path": str(self.path) if self.path else None,
            "trained_through": str(cfg.trained_through),
            "hidden_size": cfg.hidden_size, "num_layers": cfg.num_layers,
            "lags": list(cfg.lags), "horizon": cfg.horizon,
        }
