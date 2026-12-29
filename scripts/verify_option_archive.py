"""Verify one completed private OCIM archive before the raw-data push."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab.ocim_v3.archive import verify_archive  # noqa: E402
from quant_lab import sip_sessions as ss  # noqa: E402


def verify_raw_stage(folder: Path, day: str, expected_manifest_sha256: str | None = None) -> dict:
    if not ss.session_schedule(day, day):
        return {"day": "", "manifest_sha256": "", "phase_seconds": 0}
    csv_path = folder / "option_trades" / f"{day}.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"raw option CSV missing for {day}")
    frame = pd.read_csv(csv_path)
    if frame.empty or "日期" not in frame or not frame["日期"].astype(str).str.startswith(day).all():
        raise ValueError("raw option CSV date/coverage mismatch")
    result = verify_archive(folder, day)
    if not result["manifest_sha256"]:
        raise ValueError("raw manifest checksum missing")
    if expected_manifest_sha256 and result["manifest_sha256"] != expected_manifest_sha256:
        raise ValueError("raw manifest SHA does not match the dependency output")
    return {"day": day, "manifest_sha256": result["manifest_sha256"]}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--day", required=True)
    parser.add_argument("--started-at", type=float)
    parser.add_argument("--expected-manifest-sha256")
    args = parser.parse_args()
    started = args.started_at if args.started_at is not None else time.time()
    result = verify_raw_stage(args.folder, args.day, args.expected_manifest_sha256)
    result["phase_seconds"] = round(max(0.0, time.time() - started), 3)
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as handle:
            for key, value in result.items():
                handle.write(f"{key}={value}\n")
    print(f"raw_archive_day={result['day'] or 'closed'} manifest_sha256={result['manifest_sha256'] or 'n/a'} phase_seconds={result['phase_seconds']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
