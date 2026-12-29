"""Input provenance for option-ticket generation."""
from __future__ import annotations
import hashlib
import json
import subprocess
from pathlib import Path
from quant_lab.ocim_v3.archive import sha256_file, verify_archive

def option_tickets_input_snapshot(folder: str | Path, day: str, manifest_sha256: str, raw_archive_commit: str) -> dict:
    root, day = Path(folder), str(day)[:10]
    manifest = root / "option_ocim_quality" / f"{day}.manifest.json"
    if not manifest.is_file() or sha256_file(manifest) != manifest_sha256:
        raise ValueError("raw manifest SHA does not match the dependency output")
    verified = verify_archive(root, day)
    if verified["manifest_sha256"] != manifest_sha256:
        raise ValueError("raw archive verification changed during snapshot")
    trade = root / "option_trades" / f"{day}.csv"
    market = root / "option_market" / f"{day}.csv"
    if not trade.is_file():
        raise FileNotFoundError(f"raw option CSV missing for {day}")
    input_files = {p.relative_to(root).as_posix(): sha256_file(p) if p.is_file() else None for p in (trade, market)}
    private_commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    result = {
        "archive_day": day,
        "raw_archive_commit": raw_archive_commit,
        "raw_manifest_sha256": manifest_sha256,
        "private_input_commit": private_commit,
        "input_files": input_files,
    }
    result["input_snapshot_sha256"] = hashlib.sha256(json.dumps(result, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return result
