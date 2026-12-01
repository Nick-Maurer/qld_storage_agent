import itertools

import numpy as np
import pandas as pd
import pytest

from storage_agent.agent import StorageAgent
from storage_agent.battery import max_charge_mw, max_discharge_mw, next_soc
from storage_agent.bidding import ThresholdBidder, ValueToGoBidder, ValueToGoDP, ValueToGoMILP
from storage_agent.config import BatteryConfig
from storage_agent.forecast import Oracle
from storage_agent.simulation import Simulator
from storage_agent.types import Forecast, State
from test_simulation import sim_cfg

BATTERIES = [
    BatteryConfig(),
    BatteryConfig(rte=0.8, soc_min=20.0, degradation_cost=3.0),
    BatteryConfig(p_max=150.0, e_max=200.0, rte=1.0),
]


def brute_force_value(b, prices, s0):
    """Enumerate all 3^K action paths with the harness battery physics."""
    best = -np.inf
    for acts in itertools.product((-1, 0, 1), repeat=len(prices)):
        s, v = s0, 0.0
        for a, lam in zip(acts, prices):
            if a == 1:
                q = max_discharge_mw(b, s)
                v += (lam - b.degradation_cost) * q * b.dt
                s = next_soc(b, s, 0.0, q)
            elif a == -1:
                q = max_charge_mw(b, s)
                v -= (lam + b.degradation_cost) * q * b.dt
                s = next_soc(b, s, q, 0.0)
        best = max(best, v)
    return best


@pytest.mark.parametrize("b", BATTERIES)
def test_milp_and_dp_match_brute_force(b):
    rng = np.random.default_rng(0)
    milp, dp = ValueToGoMILP(b), ValueToGoDP(b)
    for _ in range(6):
        prices = rng.normal(80, 150, 6)
        s0 = rng.uniform(b.soc_min, b.soc_max)
        ref = brute_force_value(b, prices, s0)
        assert milp.value(prices, s0) == pytest.approx(ref, abs=1e-4)
        assert dp.value(prices, s0) == pytest.approx(ref, abs=1e-6)


def test_milp_schedule_is_consistent(battery):
    prices = np.array([20.0, -30.0, 300.0, 50.0, 400.0, 10.0])
    sol = ValueToGoMILP(battery).solve(prices, 100.0)
    assert sol.value == pytest.approx(float(prices @ (sol.discharge - sol.charge)), abs=1e-6)
    assert ((sol.discharge < 1e-6) | (sol.charge < 1e-6)).all()
    flows = battery.eta_c * sol.charge - sol.discharge / battery.eta_d
    assert np.allclose(np.diff(sol.soc), flows, atol=1e-6)


def test_dp_matches_milp_on_long_horizon(battery):
    rng = np.random.default_rng(1)
    k = np.arange(47)
    prices = 80 + 60 * np.sin(2 * np.pi * k / 48) + rng.normal(0, 30, len(k))
    milp, dp = ValueToGoMILP(battery), ValueToGoDP(battery)
    states = [0.0, 37.2, 150.0]
    assert np.allclose(dp.values(prices, states), milp.values(prices, states), atol=1e-3)


def _state(b, soc, history_end="2024-01-01 00:00"):
    hist = pd.DataFrame({"price": [0.0]}, index=[pd.Timestamp(history_end)])
    return State(timestamp=pd.Timestamp(history_end) + pd.Timedelta("30min"), step=0,
                 soc_mwh=soc, history=hist, battery=b)


def _forecast(prices):
    idx = pd.date_range("2024-01-01 00:30", periods=len(prices), freq="30min")
    return Forecast(idx, np.asarray(prices, dtype=float))


@pytest.mark.parametrize("b", BATTERIES)
def test_bids_are_valid_best_responses(b):
    """For any spot price, what the packet clears is the action the value function prefers."""
    rng = np.random.default_rng(2)
    bidder, dp = ValueToGoBidder("dp"), ValueToGoDP(b)
    for _ in range(40):
        soc = float(rng.choice([b.soc_min, b.soc_max, rng.uniform(b.soc_min, b.soc_max)]))
        prices = rng.normal(80, 150, 25)
        state = _state(b, soc)
        packet = bidder.bid(state, _forecast(prices))
        packet.validate(b, soc)

        qd, qc = state.max_discharge_mw * b.dt, state.max_charge_mw * b.dt
        v0, v_minus, v_plus = dp.values(prices[1:], [soc, soc - qd / b.eta_d, soc + b.eta_c * qc])
        for lam in np.linspace(-300, 600, 181):
            gain = {"idle": 0.0,
                    "discharge": (lam - b.degradation_cost) * qd + v_minus - v0 if qd > 1e-6 else -np.inf,
                    "charge": v_plus - v0 - (lam + b.degradation_cost) * qc if qc > 1e-6 else -np.inf}
            dis = any(lam >= x.price for x in packet.discharge)
            chg = any(lam <= x.price for x in packet.charge)
            got = "discharge" if dis else "charge" if chg else "idle"
            assert gain[got] >= max(gain.values()) - 0.02 * max(qd, qc, 1.0)


def test_milp_and_dp_bidders_agree(battery):
    prices = 80 + 60 * np.sin(2 * np.pi * np.arange(13) / 12)
    for soc in (0.0, 60.0, 200.0):
        a = ValueToGoBidder("milp").bid(_state(battery, soc), _forecast(prices))
        c = ValueToGoBidder("dp").bid(_state(battery, soc), _forecast(prices))
        for x, y in zip(a.discharge + a.charge, c.discharge + c.charge):
            assert x.quantity == pytest.approx(y.quantity)
            assert x.price == pytest.approx(y.price, abs=1e-3)


def test_value_bidder_in_simulation(synthetic_data, battery, tmp_path):
    def run(bidder):
        sim = Simulator(StorageAgent(Oracle(synthetic_data["price"]), bidder, horizon=48),
                        synthetic_data, battery, sim_cfg(synthetic_data, tmp_path))
        r = sim.run()
        for rec in sim.records:
            rec.bids.validate(battery, rec.result.soc_start)
        return r

    r = run(ValueToGoBidder("dp"))
    assert (r["discharge_mw"] > 0).any() and (r["charge_mw"] > 0).any()
    assert r["revenue"].sum() > run(ThresholdBidder())["revenue"].sum()


@pytest.mark.parametrize("b", BATTERIES)
def test_gurobi_matches_brute_force(b):
    pytest.importorskip("gurobipy")
    rng = np.random.default_rng(3)
    grb = ValueToGoMILP(b, solver="gurobi")
    for _ in range(6):
        prices = rng.normal(80, 150, 6)
        s0 = rng.uniform(b.soc_min, b.soc_max)
        assert grb.value(prices, s0) == pytest.approx(brute_force_value(b, prices, s0), abs=1e-4)


def test_gurobi_bidder_matches_dp(battery):
    pytest.importorskip("gurobipy")
    rng = np.random.default_rng(4)
    prices = 80 + 60 * np.sin(2 * np.pi * np.arange(48) / 48) + rng.normal(0, 30, 48)
    for soc in (0.0, 73.0, 200.0):
        a = ValueToGoBidder("milp", solver="gurobi").bid(_state(battery, soc), _forecast(prices))
        c = ValueToGoBidder("dp").bid(_state(battery, soc), _forecast(prices))
        for x, y in zip(a.discharge + a.charge, c.discharge + c.charge):
            assert x.quantity == pytest.approx(y.quantity)
            assert x.price == pytest.approx(y.price, abs=1e-3)
