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
  forecast/gru/  GRU forecaster: shared features, model, offline training, harness wrapper
  registry.py    versioned model store in models/<name>/<version>/, deployed version in LATEST
  bidding/       Bidder interface + placeholders (threshold, idle)
                 value_bidder.py  value-to-go bidder: p^d, p^c from V_{t+1} differences
                 value_milp.py    the document's linearised MILP for V_{t+1}(s)
                 value_dp.py      exact DP for the same V (same optimum, ~1000x faster)
  agent.py       StorageAgent = forecaster -> bidder -> validated BidPacket
  simulation.py  rolling-horizon harness; saves results.parquet, summary.json, config.json
```

Run a full FY24-25 simulation:

```
pip install -r requirements.txt
python scripts/run_simulation.py --forecaster seasonal_naive --bidder threshold
python -m pytest tests
```

Value-to-go bidder (discrete actions, full-power quantities): `--bidder value_dp` for full
runs (~30 s/year), `--bidder value_gurobi` to solve the document's MILP with Gurobi
(~15 ms per solve, 3 solves per interval; needs `pip install gurobipy` and a license), or
`--bidder value_milp` for the same MILP with scipy's HiGHS (~0.1-1 s per solve).

Results go to `outputs/<forecaster>__<bidder>/`. Each row of `results.parquet` is one 30-min
interval: price, revenue, SoC, cleared charge/discharge MW and the bid packet (flattened into
`dis_p1..10, dis_q1..10, chg_p1..10, chg_q1..10`; rebuild with `BidPacket.from_flat(row)`).

To add a strategy, subclass `bidding.base.Bidder` (or `forecast.base.Forecaster`) and register it
in `scripts/run_simulation.py`.

### GRU forecaster: train offline, deploy to the harness

The GRU from `gated_recurrent_unit_forecasting.ipynb` is trained outside the harness and
saved as a versioned model. The harness loads whichever version is deployed.

```
python scripts/train_gru.py                          # train, save a new version, deploy it as LATEST
python scripts/train_gru.py --peak-weight 5 --val-start "2024-01-01 00:30" --patience 5 \
    --tag peak5_2layer                               # recipe of the deployed model
python scripts/train_gru.py --val-start "2024-01-01 00:30" --patience 5 \
    --hidden-size 128 --no-promote --tag h128        # tuning run: save without deploying
python scripts/models.py list                        # versions with val/test MAE (* = deployed)
python scripts/models.py promote gru <version>       # deploy a version
python scripts/run_simulation.py                     # simulate the deployed GRU with value_dp (defaults)
```

From a notebook, use `storage_agent.forecast.gru`: `train_gru(data, GRUConfig(...))` returns
the model plus metrics, and `save_trained(trained, promote=True)` deploys it.

- Tune on a validation window (`val_start`) inside the training years. The FY24-25 test
  metrics are only reported, so don't use them to choose models.
- The harness refuses a model trained on data after its training window ends (no leakage).
- The GRU forecasts at most 48 intervals ahead, so longer horizon requests are cut to 48.
