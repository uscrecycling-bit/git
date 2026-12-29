"""Push one cloud recorder snapshot into private sqrc-data hourly shards.

python scripts/cloud_snapshot_to_db.py --day 2026-12-29 --workdir . --data-root private

Reads local sides.ocim01.jsonl / sides.jsonl (or decrypts sides.enc on this
runner). Writes only new or upgraded rows. Push failure exits non-zero so the
caller can continue-on-error; the next snapshot retries the backlog.
Observation only. PRODUCTION_WEIGHT stays 0.0. Logs counts and hashes, never ticks.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from quant_lab.cloud_snapshot_db import (  # noqa: E402
    clone_sqrc_data,
    ingest_local_snapshot,
)
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402

assert PRODUCTION_WEIGHT == 0.0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", required=True)
    ap.add_argument("--workdir", default=".")
    ap.add_argument("--data-root", default="")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--max-shard-bytes", type=int, default=0)
    a = ap.parse_args(argv)
    token = os.environ.get("SQRC_DATA_TOKEN", "").strip()
    data_root = Path(a.data_root) if a.data_root else Path("sqrc-data-private")
    try:
        if a.push:
            if not token:
                print("::warning::SQRC_DATA_TOKEN missing; snapshot stays in artifacts only", flush=True)
                return 0
            if not data_root.is_dir():
                clone_sqrc_data(data_root, token)
        kwargs = {}
        if a.max_shard_bytes:
            kwargs["max_shard_bytes"] = a.max_shard_bytes
        ingest_local_snapshot(Path(a.workdir), data_root, a.day, push=a.push, **kwargs)
        return 0
    except Exception as exc:  # noqa: BLE001  recording must continue; next snapshot retries
        print(f"::warning::cloud snapshot db failed: {type(exc).__name__}", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
