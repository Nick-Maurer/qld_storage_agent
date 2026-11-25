import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from storage_agent.config import BatteryConfig  # noqa: E402


@pytest.fixture
def battery():
    return BatteryConfig()


@pytest.fixture
def synthetic_data():
    """Two weeks of history plus two days of sim, with a daily price sine wave."""
    idx = pd.date_range("2024-01-01 00:30", periods=48 * 16, freq="30min")
    rng = np.random.default_rng(0)
    price = 80 + 60 * np.sin(2 * np.pi * np.arange(len(idx)) / 48) + rng.normal(0, 5, len(idx))
    return pd.DataFrame({"price": price, "demand": 6000.0, "wind": 300.0, "solar": 500.0}, index=idx)
