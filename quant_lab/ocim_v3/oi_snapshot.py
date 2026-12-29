"""Validate and fingerprint the option-trade input consumed by the OI writer."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from quant_lab.ocim_v3.archive import verify_archive


def option_oi_input_snapshot(folder: str | Path, day: str, expected_manifest_sha256: str, keep_days: int = 6, raw_archive_commit: str | None = None) -> dict:
    root, day = Path(folder), str(day)[:10]
    csv_dir = root / "option_trades"
    dates = sorted(p.stem for p in csv_dir.glob("20*.csv"))[-keep_days:]
    if not dates or dates[-1] != day:
        raise ValueError("OI input universe is stale: current archive day is absent")
    manifest_path = root / "option_ocim_quality" / f"{day}.manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"raw manifest missing for {day}")
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if manifest_sha != expected_manifest_sha256:
        raise ValueError("raw manifest SHA does not match the dependency output")
    verify_archive(root, day)
    rows = [(d, hashlib.sha256((csv_dir / f"{d}.csv").read_bytes()).hexdigest()) for d in dates]
    snapshot_sha = hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
    return {
        "archive_day": day,
        "raw_archive_commit": raw_archive_commit,
        "raw_manifest_sha256": manifest_sha,
        "coverage_dates": dates,
        "input_snapshot_sha256": snapshot_sha,
    }
