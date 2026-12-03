"""List and deploy trained model versions.

    python scripts/models.py list [gru]
    python scripts/models.py promote gru 20261125T160000Z
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from storage_agent import registry  # noqa: E402


def cmd_list(name: str, root: Path) -> None:
    versions = registry.list_versions(name, root)
    if not versions:
        print(f"No versions of {name!r} in {root}")
        return
    try:
        latest = registry.get_latest(name, root)
    except FileNotFoundError:
        latest = None
    for v in versions:
        mfile = root / name / v / "metrics.json"
        mae = ""
        if mfile.exists():
            m = registry.read_json(mfile)
            parts = [f"{s} {m[s]['mae']['gru']:.2f}" for s in ("val", "test") if s in m]
            mae = "  MAE: " + ", ".join(parts) if parts else ""
        through = registry.read_json(root / name / v / "config.json").get("trained_through", "?")
        print(f"{'*' if v == latest else ' '} {v}  trained_through={through}{mae}")
    print("(* = deployed LATEST)")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models-dir", default=str(registry.MODELS_DIR))
    sub = p.add_subparsers(dest="cmd", required=True)
    ls = sub.add_parser("list")
    ls.add_argument("name", nargs="?", default="gru")
    pr = sub.add_parser("promote")
    pr.add_argument("name")
    pr.add_argument("version")
    a = p.parse_args(argv)
    root = Path(a.models_dir)
    if a.cmd == "list":
        cmd_list(a.name, root)
    else:
        registry.set_latest(a.name, a.version, root)
        print(f"Deployed {a.name} version {a.version}")


if __name__ == "__main__":
    main()
