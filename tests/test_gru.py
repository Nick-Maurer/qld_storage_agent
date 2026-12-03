import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from storage_agent import registry  # noqa: E402
from storage_agent.agent import StorageAgent  # noqa: E402
from storage_agent.bidding import ThresholdBidder  # noqa: E402
from storage_agent.config import SimConfig  # noqa: E402
from storage_agent.forecast.gru import (FeatureSpec, GRUConfig, GRUForecaster, Scaler,  # noqa: E402
                                        WindowDataset, inference_inputs, load_trained,
                                        save_trained, train_gru)
from storage_agent.simulation import Simulator  # noqa: E402
from storage_agent.types import State  # noqa: E402

SHORT_LAGS = (48, 96)


def tiny_cfg(df, **kw):
    base = dict(hidden_size=8, num_layers=1, dropout=0.0, lags=SHORT_LAGS, epochs=2,
                train_start=str(df.index[0]), train_end=str(df.index[48 * 14 - 1]),
                test_start=None, test_end=None)
    base.update(kw)
    return GRUConfig(**base)


@pytest.fixture
def trained(synthetic_data):
    return train_gru(synthetic_data, tiny_cfg(synthetic_data), log=lambda m: None)


def test_train_and_serve_features_match(synthetic_data):
    """Harness inputs are identical to the training inputs for the same origin."""
    spec = FeatureSpec()  # default 1/2/7/14-day lags
    scaler = Scaler.fit(synthetic_data)
    ds = WindowDataset(synthetic_data, spec, scaler)
    for pos in (672, 700, len(synthetic_data) - 48):
        x_train, _ = ds.batch(np.array([pos]))
        x_serve = inference_inputs(synthetic_data.iloc[:pos], synthetic_data.index[pos], spec, scaler)
        assert x_serve.shape == (1, 48, spec.input_size)
        np.testing.assert_array_equal(x_train, x_serve)


def test_features_use_no_future_data(synthetic_data):
    spec = FeatureSpec()
    scaler = Scaler.fit(synthetic_data)
    pos = 700
    x0, _ = WindowDataset(synthetic_data, spec, scaler).batch(np.array([pos]))
    poisoned = synthetic_data.copy()
    poisoned.iloc[pos:, :] = 1e6  # change everything from the origin onwards
    x1, _ = WindowDataset(poisoned, spec, scaler).batch(np.array([pos]))
    np.testing.assert_array_equal(x0, x1)


def test_inference_rejects_misaligned_history(synthetic_data):
    spec, scaler = FeatureSpec(), Scaler.fit(synthetic_data)
    with pytest.raises(ValueError):  # history stops two intervals before the origin
        inference_inputs(synthetic_data.iloc[:699], synthetic_data.index[700], spec, scaler)
    with pytest.raises(ValueError):  # not enough history for the 14-day lag
        inference_inputs(synthetic_data.iloc[:600], synthetic_data.index[600], spec, scaler)


def test_spec_rejects_lag_shorter_than_horizon():
    with pytest.raises(ValueError):
        FeatureSpec(lags=(24, 48), horizon=48)


def test_origins_keep_target_window_inside_split(synthetic_data):
    ds = WindowDataset(synthetic_data, FeatureSpec(lags=SHORT_LAGS), Scaler.fit(synthetic_data))
    end = synthetic_data.index[400]
    pos = ds.origins(synthetic_data.index[0], end)
    assert pos[0] == 96
    assert pos[-1] + 47 == 400


def test_training_reduces_error(synthetic_data):
    t = train_gru(synthetic_data, tiny_cfg(synthetic_data, epochs=5, hidden_size=16),
                  log=lambda m: None)
    assert t.history[-1]["train_mae"] < t.history[0]["train_mae"]


def test_validation_and_early_stopping(synthetic_data):
    cfg = tiny_cfg(synthetic_data, epochs=3, val_start=str(synthetic_data.index[48 * 10]),
                   patience=1, test_start=str(synthetic_data.index[48 * 14]),
                   test_end=str(synthetic_data.index[-1]))
    t = train_gru(synthetic_data, cfg, log=lambda m: None)
    assert "val_mae" in t.history[0]
    assert set(t.metrics) == {"val", "test"}
    assert set(t.metrics["test"]["mae"]) == {"gru", "lag_1d", "lag_7d"}
    # Scaler is fit on the fitting rows only, not on the validation window.
    fit_rows = synthetic_data.loc[:cfg.fit_end]
    assert t.scaler.mean["price"] == pytest.approx(fit_rows["price"].mean())


def test_save_load_round_trip_and_promote(trained, synthetic_data, tmp_path):
    v1 = save_trained(trained, tmp_path, promote=True)
    v2 = save_trained(trained, tmp_path, promote=False, tag="candidate")
    assert registry.get_latest("gru", tmp_path) == v1     # v2 saved but not deployed
    assert registry.list_versions("gru", tmp_path) == sorted([v1, v2])

    loaded, version, path = load_trained(root=tmp_path)
    assert version == v1
    meta = json.loads((path / "config.json").read_text())
    assert meta["feature_names"][0] == "price_lag48" and len(meta["feature_names"]) == 14

    ds = WindowDataset(synthetic_data, trained.spec, trained.scaler)
    x, _ = ds.batch(np.array([200, 300]))
    trained.model.eval()
    with torch.inference_mode():
        np.testing.assert_allclose(trained.model(torch.from_numpy(x)).numpy(),
                                   loaded.model(torch.from_numpy(x)).numpy(), rtol=1e-6)

    registry.set_latest("gru", v2, tmp_path)
    assert GRUForecaster.from_registry(root=tmp_path).version == v2
    with pytest.raises(FileNotFoundError):
        registry.set_latest("gru", "nope", tmp_path)


def sim_cfg(df, tmp_path):
    return SimConfig(train_start=str(df.index[0]), train_end=str(df.index[48 * 14 - 1]),
                     sim_start=str(df.index[48 * 14]), sim_end=str(df.index[-1]),
                     output_dir=str(tmp_path), run_name="gru", log_every=0, save_forecasts=True)


def test_gru_runs_in_harness(trained, synthetic_data, battery, tmp_path):
    save_trained(trained, tmp_path / "models")
    fc = GRUForecaster.from_registry(root=tmp_path / "models")
    agent = StorageAgent(fc, ThresholdBidder(), horizon=96)
    assert agent.effective_horizon == 48
    sim = Simulator(agent, synthetic_data, battery, sim_cfg(synthetic_data, tmp_path))
    out = sim.save(sim.run())
    f = pd.read_parquet(out / "forecasts.parquet")
    assert f[[f"f_{k}" for k in range(48)]].notna().all().all()
    assert f[[f"f_{k}" for k in range(48, 96)]].isna().all().all()
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["agent"]["forecaster"]["params"]["version"] == fc.version
    assert cfg["agent"]["effective_horizon"] == 48

    # The harness forecast matches the model's batch prediction for the same origin.
    pos = 48 * 14 + 5
    state = State(synthetic_data.index[pos], 5, 100.0, synthetic_data.iloc[:pos], battery)
    x, _ = WindowDataset(synthetic_data, trained.spec, trained.scaler).batch(np.array([pos]))
    with torch.inference_mode():
        expected = trained.scaler.inverse_price(trained.model(torch.from_numpy(x)).numpy()[0])
    np.testing.assert_allclose(fc.predict(state, 48).price, expected, rtol=1e-5)


def test_harness_rejects_model_trained_on_sim_period(synthetic_data, battery, tmp_path):
    leaky = train_gru(synthetic_data, tiny_cfg(synthetic_data, epochs=1,
                                               train_end=str(synthetic_data.index[-1])),
                      log=lambda m: None)
    sim = Simulator(StorageAgent(GRUForecaster(leaky), ThresholdBidder()), synthetic_data, battery,
                    sim_cfg(synthetic_data, tmp_path))
    with pytest.raises(ValueError, match="leak"):
        sim.run()
    ok = Simulator(StorageAgent(GRUForecaster(leaky, allow_overlap=True), ThresholdBidder()),
                   synthetic_data, battery, sim_cfg(synthetic_data, tmp_path))
    ok.run()


def test_peak_weighted_mae():
    from storage_agent.forecast.gru.train import PeakWeightedMAE, peak_weighted_mae
    pred, y = torch.tensor([[0.0, 0.0, 0.0]]), torch.tensor([[1.0, 2.0, 5.0]])
    # errors 1, 2, 5; weights 1, 1, 4 (only y=5 is a peak) -> (1 + 2 + 20) / 6
    assert PeakWeightedMAE(3.0, 4.0)(pred, y).item() == pytest.approx(23 / 6)
    assert PeakWeightedMAE(3.0, 1.0)(pred, y).item() == pytest.approx(8 / 3)  # ordinary MAE
    assert peak_weighted_mae(pred.numpy(), y.numpy(), 3.0, 4.0) == pytest.approx(23 / 6)


def test_peak_weighted_training_and_early_stopping(synthetic_data):
    cfg = tiny_cfg(synthetic_data, epochs=3, peak_weight=5.0, val_start=str(synthetic_data.index[48 * 10]),
                   patience=1, test_start=str(synthetic_data.index[48 * 14]),
                   test_end=str(synthetic_data.index[-1]))
    t = train_gru(synthetic_data, cfg, log=lambda m: None)
    assert {"train_wmae", "val_mae", "val_wmae"} <= set(t.history[0])
    # Threshold fit on the fitting rows only.
    thr = synthetic_data.loc[:cfg.fit_end, "price"].quantile(0.9)
    assert t.metrics["test"]["peak_threshold"] == pytest.approx(thr)
    assert set(t.metrics["test"]["peak_mae"]) == {"gru", "lag_1d", "lag_7d"}
