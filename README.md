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
  merit_order.py QLD merit-order market: clears each 5-min interval from the actual NEM bids,
                 optionally with our battery's bids added (the price-maker setting)
```

## Reproducing the report figures

The report, *From Price-Taker to Price-Maker: The Performance of a Storage Bidding Model in a
Real Market*, models a new 100 MW / 200 MWh battery entering the Queensland market in FY2024-25.
Run every command below from the repository root. Figures are written to `figures/` as both
PDF and PNG, and simulation caches go to `outputs/` (git-ignored).

### Setup and data

```
pip install -r requirements.txt
```

- **Market data (in the repo):** `data/QLD_FY20xx-xx_scada.csv` holds 30-min QLD price, demand,
  wind and solar data for FY2022-23 to FY2024-25.
- **Deployed forecaster (in the repo):** `models/gru/LATEST` points to
  `20261201T164932Z_peak5_2layer`. To retrain it, see the GRU section below.
- **Merit-order data (in the repo, about 42 MB, used for Figs 3 and 6):** `data/merit_order/`
  holds AEMO's public FY2024-25 data for QLD, downloaded from NEMWeb with NEMOSIS:

  | File | Contents |
  |---|---|
  | `QLD_bids_FY2024-25_peroffer.parquet` | 5-min band availability and MAXAVAIL for every QLD unit's energy bid |
  | `QLD_bids_FY2024-25_dayoffer.parquet` | Daily band prices for those bids |
  | `QLD_regionsum_FY2024-25.parquet` | 5-min regional totals: demand, net interchange, dispatched generation and load |
  | `QLD_loss_factors_FY2024-25.csv` | Transmission and distribution loss factors per unit |
  | `QLD_unit_availability_30min.parquet` | Wind and solar availability (UIGF) per unit |
  | `QLD_price_5min_FY2024-25.csv` | AEMO's actual 5-min QLD price, used to check the replay |

  The bid data covers 1 Aug 2024 – 30 Jun 2025; AEMO's July 2024 bids were not available.

### Figure by figure

| Report figure | Output in `figures/` | Command |
|---|---|---|
| 1. GRU architecture | drawn in LaTeX | none |
| 2. Average daily profiles | `daily_profiles_FY2024-25` | `python figure_code/plot_daily_profiles.py` |
| 3. Replay accuracy, typical week | `replay_validation_FY2024-25` | `python scripts/replay_merit_order.py`, then `python figure_code/plot_replay_validation.py` |
| 4. Forecasts in winter weeks | made in the notebook | `gated_recurrent_unit_forecasting_peak_weighted.ipynb`, seasonal-weeks cell |
| 5. Cumulative revenue (forecast value) | `fig_a_forecast_value_FY2024-25` | `python figure_code/plot_forecast_value.py` |
| 6. Price taker vs price maker | `fig_b_price_impact_FY2024-25` | `python scripts/run_price_maker.py --p-max 25 50 100 200 300`, then `python figure_code/plot_price_impact.py` |
| 7. Daily revenue distribution | `daily_revenue_distribution_FY2024-25` | `python figure_code/plot_daily_revenue_distribution.py` (after Fig 5) |
| 8. Day of operation, good day | `day_operations_2025-05-13` | `python figure_code/plot_day_operations.py --day 2025-05-13` (after Fig 5) |
| 9. Day of operation, poor day | `day_operations_2024-12-18` | `python figure_code/plot_day_operations.py --day 2024-12-18` (after Fig 5) |

Order matters for a few of these:

1. **Fig 5 first, for Figs 7–9.** `plot_forecast_value.py` runs three full-year simulations of
   the 100 MW battery as a price taker on actual prices: perfect foresight, the GRU and seasonal
   naive, all with the value-to-go DP bidder. It caches them in `outputs/entrant100__*/` and
   reuses them on later runs; pass `--rerun` to recompute. Figs 7–9 read those caches.
2. **The replay before Figs 3 and 6.** `scripts/replay_merit_order.py` clears every 5-min
   interval with all participants' actual bids and writes `outputs/merit_order_replay/`.
   `plot_replay_validation.py` and `run_price_maker.py` both read it.
3. **Fig 6.** `run_price_maker.py` runs the agent twice per battery size on the replay: as a
   price taker, and as a price maker with its bids added to the merit order. It saves each
   size to `outputs/entrant/p{MW}/`, about 2 minutes per size. `plot_price_impact.py` reads
   every size it finds there; panel (i) shows the 100 MW run.

The whole set:

```
python figure_code/plot_daily_profiles.py                          # Fig 2
python scripts/replay_merit_order.py                               # replay (Figs 3 and 6)
python figure_code/plot_replay_validation.py                       # Fig 3 (+ diagnostics in figures/replay_validation/)
python figure_code/plot_forecast_value.py                          # Fig 5 (runs and caches the simulations)
python scripts/run_price_maker.py --p-max 25 50 100 200 300        # price-maker runs
python figure_code/plot_price_impact.py                            # Fig 6
python figure_code/plot_daily_revenue_distribution.py              # Fig 7
python figure_code/plot_day_operations.py --day 2025-05-13         # Fig 8
python figure_code/plot_day_operations.py --day 2024-12-18         # Fig 9
```

Each script prints the numbers quoted in the report: revenue totals, maker/taker ratios, and
daily statistics.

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
