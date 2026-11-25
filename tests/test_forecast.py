import numpy as np
import pandas as pd
import pytest

from storage_agent.config import BatteryConfig
from storage_agent.forecast import Oracle, Persistence, SeasonalNaive, WeeklyProfile
from storage_agent.types import State


def make_state(df, i):
    return State(timestamp=df.index[i], step=0, soc_mwh=100, history=df.iloc[:i],
                 battery=BatteryConfig())


def test_persistence(synthetic_data):
    s = make_state(synthetic_data, 500)
    f = Persistence().predict(s, 96)
    assert np.all(f.price == synthetic_data["price"].iloc[499])
    assert f.timestamps[0] == synthetic_data.index[500]
    assert len(f.timestamps) == 96


def test_seasonal_naive(synthetic_data):
    i = 500
    s = make_state(synthetic_data, i)
    f = SeasonalNaive(48).predict(s, 96)
    p = synthetic_data["price"].to_numpy()
    assert np.allclose(f.price[:48], p[i - 48:i])
    assert np.allclose(f.price[48:], p[i - 48:i])  # cycle repeats past one period


def test_weekly_profile(synthetic_data):
    i = 48 * 14
    s = make_state(synthetic_data, i)
    f = WeeklyProfile(n_weeks=2).predict(s, 96)
    p = synthetic_data["price"].to_numpy()
    expected = (p[i - 672:i - 672 + 96] + p[i - 336:i - 336 + 96]) / 2
    assert np.allclose(f.price, expected)


def test_weekly_profile_short_history_falls_back(synthetic_data):
    s = make_state(synthetic_data, 100)
    f = WeeklyProfile(n_weeks=4).predict(s, 10)
    assert np.all(f.price == synthetic_data["price"].iloc[99])


def test_oracle(synthetic_data):
    o = Oracle(synthetic_data["price"])
    i = 500
    f = o.predict(make_state(synthetic_data, i), 96)
    assert np.allclose(f.price, synthetic_data["price"].iloc[i:i + 96])
    # Horizon is cut short at the end of the data.
    f = o.predict(make_state(synthetic_data, len(synthetic_data) - 10), 96)
    assert f.horizon == 10
