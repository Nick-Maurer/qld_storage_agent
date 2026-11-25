"""Market data loading and train/sim splitting."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FREQ = "30min"

RENAMES = {"price_$/MWh": "price", "demand_MW": "demand",
           "wind_MW": "wind", "solar_MW": "solar"}


def load_market_data(data_dir: Path = DATA_DIR, pattern: str = "QLD_FY*_scada.csv") -> pd.DataFrame:
    """Load and concatenate all FY CSVs into one DataFrame.

    The index is the period-ending timestamp (AEMO convention). Columns:
    price, demand, wind, solar.
    """
    files = sorted(Path(data_dir).glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matching {pattern} in {data_dir}")
    frames = [pd.read_csv(f, parse_dates=["timestep"]) for f in files]
    df = pd.concat(frames, ignore_index=True).rename(columns=RENAMES)
    df = df.set_index("timestep").sort_index()
    df.index.name = "timestamp"
    check_integrity(df)
    return df[["price", "demand", "wind", "solar"]].astype(float)


def check_integrity(df: pd.DataFrame) -> None:
    """Raise if the index has duplicates or gaps, or if prices are missing."""
    if df.index.has_duplicates:
        dups = df.index[df.index.duplicated()].unique()
        raise ValueError(f"Duplicate timestamps: {list(dups[:5])}")
    expected = pd.date_range(df.index[0], df.index[-1], freq=FREQ)
    missing = expected.difference(df.index)
    if len(missing):
        raise ValueError(f"{len(missing)} missing intervals, e.g. {list(missing[:5])}")
    if df["price"].isna().any():
        raise ValueError("NaN prices in market data")


def split(df: pd.DataFrame, train_start, train_end, sim_start, sim_end):
    """Return (train_df, sim_df) using inclusive timestamp bounds."""
    train = df.loc[pd.Timestamp(train_start):pd.Timestamp(train_end)]
    sim = df.loc[pd.Timestamp(sim_start):pd.Timestamp(sim_end)]
    if len(sim) == 0:
        raise ValueError("Simulation window is empty")
    if len(train) and train.index[-1] >= sim.index[0]:
        raise ValueError("Training window overlaps the simulation window")
    return train, sim
