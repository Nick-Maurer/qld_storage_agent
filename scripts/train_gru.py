"""Train the GRU price forecaster offline and save it to the model registry.

The new version is deployed (written to models/gru/LATEST) unless --no-promote
is given. The harness then picks it up with `--forecaster gru`.

Examples:
    # Reproduce the notebook: train on FY22-24, report FY24-25 test MAE
    python scripts/train_gru.py

    # Peak-weighted MAE as in gated_recurrent_unit_forecasting_peak_weighted.ipynb
    python scripts/train_gru.py --num-layers 3 --peak-weight 5 --val-start "2024-01-01 00:30" \\
        --patience 5 --no-promote --tag peak5

    # Tune with a held-out validation window and early stopping, without deploying
    python scripts/train_gru.py --val-start "2024-01-01 00:30" --patience 5 \\
        --hidden-size 128 --no-promote --tag h128
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from storage_agent import registry  # noqa: E402
from storage_agent.data import load_market_data  # noqa: E402
from storage_agent.forecast.gru import GRUConfig, save_trained, train_gru  # noqa: E402


def main(argv=None):
    d = GRUConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hidden-size", type=int, default=d.hidden_size)
    p.add_argument("--num-layers", type=int, default=d.num_layers)
    p.add_argument("--dropout", type=float, default=d.dropout)
    p.add_argument("--lags", type=int, nargs="+", default=list(d.lags), help="lags in intervals")
    p.add_argument("--horizon", type=int, default=d.horizon)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--patience", type=int, help="early-stopping patience (needs --val-start)")
    p.add_argument("--peak-weight", type=float, default=d.peak_weight,
                   help="weight on errors at peak prices (1 = ordinary MAE; notebook uses 5)")
    p.add_argument("--peak-quantile", type=float, default=d.peak_quantile,
                   help="training-price quantile that defines a peak")
    p.add_argument("--device", default=d.device, help="cpu, cuda or mps")
    p.add_argument("--train-start", default=d.train_start)
    p.add_argument("--train-end", default=d.train_end)
    p.add_argument("--val-start", help="hold out [val-start, train-end] for validation")
    p.add_argument("--test-start", default=d.test_start)
    p.add_argument("--test-end", default=d.test_end)
    p.add_argument("--no-test", action="store_true", help="skip the test-window report")
    p.add_argument("--notes", default="")
    p.add_argument("--tag", help="suffix for the version name")
    p.add_argument("--no-promote", action="store_true", help="save without deploying as LATEST")
    p.add_argument("--models-dir", default=str(registry.MODELS_DIR))
    a = p.parse_args(argv)

    cfg = GRUConfig(
        hidden_size=a.hidden_size, num_layers=a.num_layers, dropout=a.dropout, lags=tuple(a.lags),
        horizon=a.horizon, lr=a.lr, epochs=a.epochs, batch_size=a.batch_size, seed=a.seed,
        patience=a.patience, peak_weight=a.peak_weight, peak_quantile=a.peak_quantile,
        device=a.device, train_start=a.train_start, train_end=a.train_end,
        val_start=a.val_start, test_start=None if a.no_test else a.test_start,
        test_end=None if a.no_test else a.test_end, notes=a.notes,
    )
    trained = train_gru(load_market_data(), cfg)
    version = save_trained(trained, Path(a.models_dir), promote=not a.no_promote, tag=a.tag)
    summary = {split: m["mae"] for split, m in trained.metrics.items()}
    print(json.dumps(summary, indent=2))
    print(f"Saved GRU version {version} to {Path(a.models_dir) / 'gru' / version}"
          + ("" if a.no_promote else "  (deployed as LATEST)"))


if __name__ == "__main__":
    main()
