"""A minimal on-disk model registry.

Layout:
    models/<name>/<version>/   one directory per trained model (weights, config, metrics)
    models/<name>/LATEST       the version deployed to the harness

Models are trained and tuned outside the harness, saved here as new versions,
and deployed by pointing LATEST at a version ("promoting" it).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .data import ROOT

MODELS_DIR = ROOT / "models"
LATEST_FILE = "LATEST"


def _model_dir(name: str, root: Path) -> Path:
    return Path(root) / name


def create_version(name: str, root: Path = MODELS_DIR, tag: Optional[str] = None) -> tuple[str, Path]:
    """Make a new empty version directory named by UTC time (plus an optional tag)."""
    version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if tag:
        version = f"{version}_{tag}"
    path = _model_dir(name, root) / version
    path.mkdir(parents=True, exist_ok=False)
    return version, path


def list_versions(name: str, root: Path = MODELS_DIR) -> list[str]:
    d = _model_dir(name, root)
    if not d.exists():
        return []
    return sorted(p.name for p in d.iterdir() if p.is_dir())


def set_latest(name: str, version: str, root: Path = MODELS_DIR) -> None:
    """Deploy `version`: the harness will load it when no version is given."""
    if version not in list_versions(name, root):
        raise FileNotFoundError(f"No version {version!r} for model {name!r} in {root}")
    (_model_dir(name, root) / LATEST_FILE).write_text(version + "\n")


def get_latest(name: str, root: Path = MODELS_DIR) -> str:
    f = _model_dir(name, root) / LATEST_FILE
    if not f.exists():
        raise FileNotFoundError(f"No deployed version for model {name!r}: {f} does not exist. "
                                f"Train one or promote an existing version.")
    return f.read_text().strip()


def resolve(name: str, version: Optional[str] = None, root: Path = MODELS_DIR) -> Path:
    """Path to a version directory; the deployed (LATEST) version when `version` is None."""
    version = version or get_latest(name, root)
    path = _model_dir(name, root) / version
    if not path.is_dir():
        raise FileNotFoundError(f"Model version directory not found: {path}")
    return path


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def write_json(path: Path, obj: dict) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, default=str))
