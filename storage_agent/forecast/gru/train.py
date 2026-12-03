"""Offline training, evaluation and saving for the GRU forecaster.

This runs outside the harness. A typical loop:

    from storage_agent.data import load_market_data
    from storage_agent.forecast.gru import GRUConfig, train_gru, save_trained

    data = load_market_data()
    trained = train_gru(data, GRUConfig(hidden_size=64, epochs=30, val_start="2024-01-01 00:30"))
    trained.metrics            # validation / test MAE vs. lag benchmarks
    save_trained(trained, promote=True)   # new version in models/gru/, deployed as LATEST

`scripts/train_gru.py` wraps the same steps as a command-line tool.
"""

from __future__ import annotations

import copy
import platform
import subprocess
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import torch
from torch import nn

from ... import registry
from ...data import ROOT
from .features import FeatureSpec, Scaler, WindowDataset
from .model import PriceGRU

MODEL_NAME = "gru"


@dataclass
class GRUConfig:
    # Architecture and features
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.1
    lags: tuple[int, ...] = (48, 96, 336, 672)
    horizon: int = 48
    # Optimisation
    lr: float = 1e-3
    epochs: int = 30
    batch_size: int = 64
    seed: int = 42
    patience: Optional[int] = None   # early stopping on validation loss (needs val_start)
    # Peak-weighted MAE (gated_recurrent_unit_forecasting_peak_weighted.ipynb): errors on target
    # prices >= the peak_quantile of training prices get peak_weight; 1.0 is ordinary MAE.
    peak_weight: float = 1.0
    peak_quantile: float = 0.90
    device: str = "cpu"
    # Data windows (inclusive, period-ending timestamps)
    train_start: str = "2022-07-01 00:30"
    train_end: str = "2024-07-01 00:00"
    val_start: Optional[str] = None  # if set, [val_start, train_end] is held out for tuning
    test_start: Optional[str] = "2024-07-01 00:30"  # report only: never used to select a model
    test_end: Optional[str] = "2025-07-01 00:00"
    notes: str = ""

    def __post_init__(self):
        self.lags = tuple(int(x) for x in self.lags)
        if self.patience is not None and self.val_start is None:
            raise ValueError("Early stopping (patience) needs a validation window (val_start)")

    @property
    def spec(self) -> FeatureSpec:
        return FeatureSpec(lags=self.lags, horizon=self.horizon)

    def peak_threshold(self, data: pd.DataFrame) -> float:
        """Peak price threshold ($/MWh), fit on the fitting rows only."""
        return float(data.loc[pd.Timestamp(self.train_start):self.fit_end, "price"].quantile(self.peak_quantile))

    @property
    def fit_end(self) -> pd.Timestamp:
        """Last timestamp whose target the model is fit on."""
        if self.val_start is None:
            return pd.Timestamp(self.train_end)
        return pd.Timestamp(self.val_start) - pd.Timedelta("30min")

    @property
    def trained_through(self) -> pd.Timestamp:
        """Last timestamp used for fitting or model selection. The harness must start after it."""
        return pd.Timestamp(self.train_end)


@dataclass
class TrainedGRU:
    model: PriceGRU
    scaler: Scaler
    config: GRUConfig
    history: list[dict] = field(default_factory=list)   # per-epoch metrics
    metrics: dict = field(default_factory=dict)          # final val/test evaluation

    @property
    def spec(self) -> FeatureSpec:
        return self.config.spec


class PeakWeightedMAE(nn.Module):
    """Sum of weighted absolute errors / sum of weights; targets >= threshold get peak_weight."""

    def __init__(self, threshold: float, peak_weight: float):
        super().__init__()
        self.threshold, self.peak_weight = threshold, peak_weight

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        weights = torch.where(targets >= self.threshold, self.peak_weight, 1.0)
        return (weights * (predictions - targets).abs()).sum() / weights.sum()


def peak_weighted_mae(forecast: np.ndarray, actual: np.ndarray, threshold: float, weight: float) -> float:
    w = np.where(actual >= threshold, weight, 1.0)
    return float((w * np.abs(forecast - actual)).sum() / w.sum())


def make_model(cfg: GRUConfig) -> PriceGRU:
    torch.manual_seed(cfg.seed)
    return PriceGRU(cfg.spec.input_size, cfg.hidden_size, cfg.num_layers, cfg.dropout).to(cfg.device)


def predict_prices(model: PriceGRU, ds: WindowDataset, positions: np.ndarray, scaler: Scaler,
                   batch_size: int = 1024, device: str = "cpu") -> np.ndarray:
    """Price forecasts in $/MWh, shape (len(positions), H)."""
    model.eval()
    out = []
    with torch.inference_mode():
        for x, _ in ds.iter_batches(positions, batch_size):
            out.append(model(torch.from_numpy(x).to(device)).cpu().numpy())
    return scaler.inverse_price(np.concatenate(out)) if out else np.empty((0, ds.spec.horizon))


def evaluate(model: PriceGRU, ds: WindowDataset, positions: np.ndarray, scaler: Scaler,
             data: pd.DataFrame, device: str = "cpu", peak_threshold: Optional[float] = None) -> dict:
    """MAE of the GRU and of 1-day / 7-day price-lag benchmarks over these origins.

    With peak_threshold, also MAE and bias on target prices at or above it."""
    if len(positions) == 0:
        return {}
    rows = ds.target_rows(positions)
    prices = data["price"].to_numpy()
    actual = prices[rows]
    forecasts = {
        "gru": predict_prices(model, ds, positions, scaler, device=device),
        "lag_1d": prices[rows - 48],
        "lag_7d": prices[rows - 336],
    }
    errors = {k: np.abs(v - actual) for k, v in forecasts.items()}
    out = {
        "n_origins": int(len(positions)),
        "start": str(ds.index[positions[0]]),
        "end": str(ds.index[rows[-1, -1]]),
        "mae": {k: float(e.mean()) for k, e in errors.items()},
        "mae_by_lead": {k: [float(x) for x in e.mean(axis=0)] for k, e in errors.items()},
    }
    if peak_threshold is not None:
        peak = actual >= peak_threshold
        out["peak_threshold"] = peak_threshold
        out["peak_mae"] = {k: float(e[peak].mean()) for k, e in errors.items()}
        out["peak_bias"] = {k: float((v - actual)[peak].mean()) for k, v in forecasts.items()}
    return out


def train_gru(data: pd.DataFrame, cfg: GRUConfig,
              log: Callable[[str], None] = print) -> TrainedGRU:
    """Train a GRU on cfg's training window (same procedure as the notebook)."""
    spec = cfg.spec
    fit_rows = data.loc[pd.Timestamp(cfg.train_start):cfg.fit_end]
    scaler = Scaler.fit(fit_rows, spec.series)
    ds = WindowDataset(data, spec, scaler)

    train_pos = ds.origins(cfg.train_start, cfg.fit_end)
    val_pos = ds.origins(cfg.val_start, cfg.train_end) if cfg.val_start else np.arange(0)
    if len(train_pos) == 0:
        raise ValueError("No complete training windows")
    log(f"Training on {len(train_pos):,} windows ({ds.index[train_pos[0]]} .. {cfg.fit_end}); "
        f"validation windows: {len(val_pos):,}; device {cfg.device}")

    model = make_model(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    price_scale = scaler.scale["price"]
    threshold = cfg.peak_threshold(data)
    peak = cfg.peak_weight != 1.0
    if peak:
        criterion = PeakWeightedMAE((threshold - scaler.mean["price"]) / price_scale, cfg.peak_weight)
        log(f"Peak-weighted MAE: weight {cfg.peak_weight:g} on prices >= {threshold:.2f} $/MWh "
            f"(q{cfg.peak_quantile:g} of training prices)")
    else:
        criterion = nn.L1Loss()
    rng = np.random.default_rng(cfg.seed)

    history, best_val, best_state, bad_epochs = [], np.inf, None, 0
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        err_sum, count = 0.0, 0  # training loss in $/MWh (weighted MAE if peak-weighted)
        for x, y in ds.iter_batches(train_pos[rng.permutation(len(train_pos))], cfg.batch_size):
            x, y = torch.from_numpy(x).to(cfg.device), torch.from_numpy(y).to(cfg.device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            err_sum += loss.item() * y.numel()
            count += y.numel()
        train_loss = err_sum / count * price_scale
        if not np.isfinite(train_loss):
            raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")

        key = "train_wmae" if peak else "train_mae"
        row = {"epoch": epoch, key: train_loss, "seconds": time.perf_counter() - t0}
        msg = f"Epoch {epoch:02d} | {key.replace('_', ' ')} {train_loss:7.2f}"
        if len(val_pos):
            fc = predict_prices(model, ds, val_pos, scaler, device=cfg.device)
            actual = data["price"].to_numpy()[ds.target_rows(val_pos)]
            row["val_mae"] = float(np.abs(fc - actual).mean())
            msg += f" | val MAE {row['val_mae']:7.2f}"
            val_loss = row["val_mae"]  # early stopping uses the training objective
            if peak:
                val_loss = row["val_wmae"] = peak_weighted_mae(fc, actual, threshold, cfg.peak_weight)
                msg += f" | val wMAE {val_loss:7.2f}"
            if val_loss < best_val:
                best_val, best_state, bad_epochs = val_loss, copy.deepcopy(model.state_dict()), 0
            else:
                bad_epochs += 1
        history.append(row)
        log(f"{msg} | {row['seconds']:.1f}s")
        if cfg.patience is not None and bad_epochs >= cfg.patience:
            log(f"Early stopping: no validation improvement for {cfg.patience} epochs")
            break

    if best_state is not None and cfg.patience is not None:
        model.load_state_dict(best_state)
        log(f"Restored best validation epoch (val loss {best_val:.2f})")

    metrics = {}
    if len(val_pos):
        metrics["val"] = evaluate(model, ds, val_pos, scaler, data, cfg.device, threshold)
    if cfg.test_start and cfg.test_end:
        test_pos = ds.origins(cfg.test_start, cfg.test_end)
        if len(test_pos):
            metrics["test"] = evaluate(model, ds, test_pos, scaler, data, cfg.device, threshold)
    for split, m in metrics.items():
        log(f"{split} MAE: " + ", ".join(f"{k} {v:.2f}" for k, v in m["mae"].items()))
    return TrainedGRU(model.cpu(), scaler, cfg, history, metrics)


def _git_commit() -> Optional[str]:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return None


def save_trained(trained: TrainedGRU, root: Path = registry.MODELS_DIR, name: str = MODEL_NAME,
                 promote: bool = True, tag: Optional[str] = None) -> str:
    """Save as a new registry version. With promote=True it becomes the deployed (LATEST) model."""
    version, path = registry.create_version(name, root, tag)
    torch.save(trained.model.state_dict(), path / "model.pt")
    cfg = asdict(trained.config)
    cfg["device"] = "cpu"
    registry.write_json(path / "config.json", {
        "model": name,
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "trained_through": str(trained.config.trained_through),
        "gru_config": cfg,
        "feature_spec": trained.spec.to_dict(),
        "feature_names": trained.spec.feature_names(),
        "scaler": trained.scaler.to_dict(),
    })
    registry.write_json(path / "metrics.json", {"history": trained.history, **trained.metrics})
    if promote:
        registry.set_latest(name, version, root)
    return version


def load_trained(version: Optional[str] = None, root: Path = registry.MODELS_DIR,
                 name: str = MODEL_NAME) -> tuple[TrainedGRU, str, Path]:
    """Load a saved version (the deployed LATEST one when version is None)."""
    path = registry.resolve(name, version, root)
    meta = registry.read_json(path / "config.json")
    cfg = GRUConfig(**meta["gru_config"])
    scaler = Scaler(**meta["scaler"])
    model = PriceGRU(cfg.spec.input_size, cfg.hidden_size, cfg.num_layers, cfg.dropout)
    model.load_state_dict(torch.load(path / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    metrics_path = path / "metrics.json"
    metrics = registry.read_json(metrics_path) if metrics_path.exists() else {}
    history = metrics.pop("history", [])
    return TrainedGRU(model, scaler, cfg, history, metrics), meta["version"], path
