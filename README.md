# qld_storage_agent
Repository for 15.S09 class project.

## Storage bidding agent

```
storage_agent/
  config.py      BatteryConfig (100 MW / 200 MWh, 90% RTE default), SimConfig
  data.py        load + integrity-check the QLD CSVs (period-ending, 30 min)
  types.py       State, Forecast, BidBand, BidPacket, ClearingResult, StepRecord
  battery.py     power/energy limits and SoC update
  market.py      price-taker clearing of a BidPacket against the realized price
  forecast/      Forecaster interface + baselines (persistence, seasonal naive, weekly profile, oracle)
  bidding/       Bidder interface + placeholders (threshold, idle)
  agent.py       StorageAgent = forecaster -> bidder -> validated BidPacket
  simulation.py  rolling-horizon harness; saves results.parquet, summary.json, config.json
```

Run a full FY24-25 simulation:

```
pip install -r requirements.txt
python scripts/run_simulation.py --forecaster seasonal_naive --bidder threshold
python -m pytest tests
```

Results go to `outputs/<forecaster>__<bidder>/`. Each row of `results.parquet` is one 30-min
interval: price, revenue, SoC, cleared charge/discharge MW and the bid packet (flattened into
`dis_p1..10, dis_q1..10, chg_p1..10, chg_q1..10`; rebuild with `BidPacket.from_flat(row)`).

To add a strategy, subclass `bidding.base.Bidder` (or `forecast.base.Forecaster`) and register it
in `scripts/run_simulation.py`.
