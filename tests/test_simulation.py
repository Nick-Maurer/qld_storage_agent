import json

import numpy as np
import pandas as pd
import pytest

from storage_agent.agent import StorageAgent
from storage_agent.bidding import IdleBidder, ThresholdBidder
from storage_agent.config import SimConfig
from storage_agent.forecast import Oracle, Persistence, SeasonalNaive
from storage_agent.simulation import Simulator
from storage_agent.types import BidBand, BidPacket, InvalidBidError


def sim_cfg(df, tmp_path, **kw):
    return SimConfig(train_start=str(df.index[0]), train_end=str(df.index[48 * 14 - 1]),
                     sim_start=str(df.index[48 * 14]), sim_end=str(df.index[-1]),
                     output_dir=str(tmp_path), run_name="test", log_every=0, **kw)


class SpyForecaster(SeasonalNaive):
    """Checks the no-lookahead rule on every call."""

    def __init__(self):
        super().__init__(48)
        self.calls = 0

    def predict(self, state, horizon):
        assert state.history.index.max() < state.timestamp
        assert len(state.history) > 0
        self.calls += 1
        return super().predict(state, horizon)


def test_no_lookahead(synthetic_data, battery, tmp_path):
    spy = SpyForecaster()
    sim = Simulator(StorageAgent(spy, ThresholdBidder()), synthetic_data, battery,
                    sim_cfg(synthetic_data, tmp_path))
    sim.run()
    assert spy.calls == 96


def test_energy_balance_and_limits(synthetic_data, battery, tmp_path):
    sim = Simulator(StorageAgent(SeasonalNaive(48), ThresholdBidder()), synthetic_data, battery,
                    sim_cfg(synthetic_data, tmp_path))
    r = sim.run()
    assert (r["soc_end"] >= battery.soc_min - 1e-9).all()
    assert (r["soc_end"] <= battery.soc_max + 1e-9).all()
    assert np.allclose(r["soc_start"].iloc[1:].to_numpy(), r["soc_end"].iloc[:-1].to_numpy())
    flows = (battery.eta_c * r["charge_mw"] - r["discharge_mw"] / battery.eta_d) * battery.dt
    assert r["soc_end"].iloc[-1] == pytest.approx(battery.soc_init + flows.sum())
    assert ((r["charge_mw"] == 0) | (r["discharge_mw"] == 0)).all()
    # Every submitted packet was feasible at the SoC it was bid from.
    for rec in sim.records:
        rec.bids.validate(battery, rec.result.soc_start)
    assert (r["discharge_mw"] > 0).any() and (r["charge_mw"] > 0).any()


def test_outputs_saved_and_consistent(synthetic_data, battery, tmp_path):
    sim = Simulator(StorageAgent(Persistence(), ThresholdBidder()), synthetic_data, battery,
                    sim_cfg(synthetic_data, tmp_path, save_forecasts=True))
    out = sim.save(sim.run())
    res = pd.read_parquet(out / "results.parquet")
    summary = json.loads((out / "summary.json").read_text())
    assert summary["total_revenue"] == pytest.approx(res["revenue"].sum())
    assert len(res) == 96
    assert BidPacket.from_flat(res.iloc[0]) == sim.records[0].bids
    fc = pd.read_parquet(out / "forecasts.parquet")
    assert fc.shape == (96, 97)
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["agent"]["forecaster"]["name"] == "persistence"


class GreedyBidder(ThresholdBidder):
    """Ignores the SoC limits and always offers p_max."""

    def bid(self, state, forecast):
        return BidPacket(discharge=[BidBand(1e3, state.battery.p_max)],
                         charge=[BidBand(-1e3 + 1, state.battery.p_max)])


def test_infeasible_bidder_stops_simulation(synthetic_data, tmp_path):
    from storage_agent.config import BatteryConfig
    b = BatteryConfig(soc_init=0.0)  # empty: offering p_max discharge is infeasible
    sim = Simulator(StorageAgent(Persistence(), GreedyBidder()), synthetic_data, b,
                    sim_cfg(synthetic_data, tmp_path))
    with pytest.raises(InvalidBidError):
        sim.run()


def test_idle_earns_nothing(synthetic_data, battery, tmp_path):
    sim = Simulator(StorageAgent(Persistence(), IdleBidder()), synthetic_data, battery,
                    sim_cfg(synthetic_data, tmp_path))
    r = sim.run()
    assert r["revenue"].abs().sum() == 0
    assert (r["soc_end"] == battery.soc_init).all()


def test_oracle_beats_persistence(synthetic_data, battery, tmp_path):
    def run(f):
        sim = Simulator(StorageAgent(f, ThresholdBidder()), synthetic_data, battery,
                        sim_cfg(synthetic_data, tmp_path))
        return sim.run()["revenue"].sum()
    assert run(Oracle(synthetic_data["price"])) >= run(Persistence())
