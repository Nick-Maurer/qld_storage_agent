"""Run a storage bidding simulation and save the results.

Usage:
    python scripts/run_simulation.py --forecaster seasonal_naive --bidder threshold
    python scripts/run_simulation.py --forecaster oracle --start "2024-07-01 00:30" --end "2024-07-08 00:00"
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from storage_agent.agent import StorageAgent  # noqa: E402
from storage_agent.bidding import IdleBidder, ThresholdBidder  # noqa: E402
from storage_agent.config import BatteryConfig, SimConfig  # noqa: E402
from storage_agent.data import load_market_data  # noqa: E402
from storage_agent.forecast import (Oracle, Persistence, SeasonalNaive,  # noqa: E402
                                    WeeklyProfile)
from storage_agent.simulation import Simulator  # noqa: E402

FORECASTERS = {
    "persistence": lambda data: Persistence(),
    "seasonal_naive": lambda data: SeasonalNaive(lag=48),
    "seasonal_naive_week": lambda data: SeasonalNaive(lag=336),
    "weekly_profile": lambda data: WeeklyProfile(n_weeks=4),
    "oracle": lambda data: Oracle(data["price"]),
}

BIDDERS = {
    "threshold": ThresholdBidder,
    "idle": IdleBidder,
}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--forecaster", choices=FORECASTERS, default="seasonal_naive")
    p.add_argument("--bidder", choices=BIDDERS, default="threshold")
    p.add_argument("--start", help="first sim interval (period-ending), default FY24-25 start")
    p.add_argument("--end", help="last sim interval (period-ending, inclusive)")
    p.add_argument("--horizon", type=int, default=96)
    p.add_argument("--run-name")
    p.add_argument("--save-forecasts", action="store_true")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    data = load_market_data()
    sim_cfg = SimConfig(horizon=args.horizon, save_forecasts=args.save_forecasts,
                        run_name=args.run_name or f"{args.forecaster}__{args.bidder}")
    if args.start:
        sim_cfg.sim_start = args.start
    if args.end:
        sim_cfg.sim_end = args.end

    battery = BatteryConfig()
    agent = StorageAgent(FORECASTERS[args.forecaster](data), BIDDERS[args.bidder](), horizon=args.horizon)
    sim = Simulator(agent, data, battery, sim_cfg)
    results = sim.run()
    out = sim.save(results)
    print(json.dumps(json.loads((out / "summary.json").read_text()), indent=2))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
