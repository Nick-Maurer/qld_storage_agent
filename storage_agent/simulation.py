"""Rolling-horizon simulation harness."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Optional

import pandas as pd

from .agent import StorageAgent
from .config import BatteryConfig, SimConfig
from .data import split
from .market import clear
from .metrics import summarize
from .types import State, StepRecord

log = logging.getLogger(__name__)


class Simulator:
    """Rolls the agent through the simulation window one interval at a time.

    Each step: build the State (history strictly before the interval), let the
    agent forecast and bid, clear the bids against the realized price, update
    SoC and record the result.
    """

    def __init__(self, agent: StorageAgent, market_data: pd.DataFrame,
                 battery: BatteryConfig, sim_cfg: SimConfig):
        self.agent, self.battery, self.cfg = agent, battery, sim_cfg
        self.train_df, self.sim_df = split(market_data, sim_cfg.train_start, sim_cfg.train_end,
                                           sim_cfg.sim_start, sim_cfg.sim_end)
        # History available to the agent: everything from train_start up to the sim end.
        self.data = market_data.loc[pd.Timestamp(sim_cfg.train_start):self.sim_df.index[-1]]
        self.offset = self.data.index.get_loc(self.sim_df.index[0])
        if self.offset == 0:
            raise ValueError("No history before the simulation start")
        self.records: list[StepRecord] = []

    def run(self) -> pd.DataFrame:
        self.agent.forecaster.fit(self.train_df)
        self.agent.bidder.reset()
        self.records = []
        soc = self.battery.soc_init
        prices = self.sim_df["price"].to_numpy()
        n = len(self.sim_df)
        t0 = time.perf_counter()

        for i, ts in enumerate(self.sim_df.index):
            state = State(timestamp=ts, step=i, soc_mwh=soc,
                          history=self.data.iloc[:self.offset + i], battery=self.battery)
            forecast, bids = self.agent.act(state)
            result = clear(bids, float(prices[i]), self.battery, soc)
            soc = result.soc_end
            self.records.append(StepRecord(ts, float(prices[i]), result, bids,
                                           forecast if self.cfg.save_forecasts else None))
            if self.cfg.log_every and (i + 1) % self.cfg.log_every == 0:
                log.info("step %d/%d  %s  soc=%.1f  elapsed=%.1fs",
                         i + 1, n, ts, soc, time.perf_counter() - t0)

        log.info("Finished %d steps in %.1fs", n, time.perf_counter() - t0)
        return self.results()

    def results(self) -> pd.DataFrame:
        return pd.DataFrame([r.to_row() for r in self.records])

    def forecasts(self) -> Optional[pd.DataFrame]:
        rows = [r for r in self.records if r.forecast is not None]
        if not rows:
            return None
        h = self.cfg.horizon
        df = pd.DataFrame([list(r.forecast.price[:h]) + [float("nan")] * (h - r.forecast.horizon)
                           for r in rows], columns=[f"f_{k}" for k in range(h)])
        df.insert(0, "timestamp", [r.timestamp for r in rows])
        return df

    def save(self, results: Optional[pd.DataFrame] = None) -> Path:
        results = self.results() if results is None else results
        out = Path(self.cfg.output_dir) / self.cfg.run_name
        out.mkdir(parents=True, exist_ok=True)
        results.to_parquet(out / "results.parquet", index=False)
        fc = self.forecasts()
        if fc is not None:
            fc.to_parquet(out / "forecasts.parquet", index=False)
        config = {"battery": self.battery.to_dict(), "sim": self.cfg.to_dict(),
                  "agent": self.agent.describe()}
        (out / "config.json").write_text(json.dumps(config, indent=2, default=str))
        summary = summarize(results, self.battery)
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        return out
