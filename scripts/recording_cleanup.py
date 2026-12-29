"""Verified past-day recording cleanup for the home PC.

Default is dry-run. Pass --delete to remove files that match the private archive.
Never stops SQRC看盘 (8765) or SQRC BOT.

python scripts/recording_cleanup.py --home %USERPROFILE%\\sqrc
python scripts/recording_cleanup.py --home %USERPROFILE%\\sqrc --delete
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402
from quant_lab.recording_cleanup import run_cleanup  # noqa: E402

assert PRODUCTION_WEIGHT == 0.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dry-run by default. --delete enables removal after archive verification.")
    parser.add_argument("--home", default="", help="SQRC home, default %%USERPROFILE%%\\sqrc")
    parser.add_argument("--delete", action="store_true", help="actually delete verified past-day files")
    parser.add_argument("--log", default="", help="log path, default <home>/logs/recording-cleanup.log")
    args = parser.parse_args(argv)
    home = Path(args.home) if args.home else Path.home() / "sqrc"
    report = run_cleanup(
        home=home,
        delete=bool(args.delete),
        log_path=Path(args.log) if args.log else None,
    )
    kept = sum(1 for d in report.decisions if d.action != "delete")
    deleted = sum(1 for d in report.decisions if d.action == "delete")
    mode = "delete" if args.delete else "dry-run"
    print(f"recording cleanup {mode}: decisions={len(report.decisions)} deleted={deleted} kept_or_skipped={kept}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
