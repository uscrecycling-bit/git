"""Pack one UTC day of local Binance crypto recordings into Parquet shards.

Runtime jsonl.zst stays on the home PC under data/live_window/crypto/<day>/.
This script writes compact Parquet for the private repo uscrecycling-bit/sqrc-data.
It does not connect to Binance. GitHub Actions must not run a Binance download.

python scripts/crypto_archive.py --day 2026-12-29 --out D:\\sqrc-data
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from quant_lab.crypto_archive import archive_day  # noqa: E402
from quant_lab.crypto_live import default_crypto_dir, utc_day  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default="", help="UTC day YYYY-MM-DD; default yesterday UTC")
    ap.add_argument("--runtime", default="", help="runtime dir, default data/live_window/crypto")
    ap.add_argument("--out", required=True, help="output folder, typically a sqrc-data clone")
    ap.add_argument("--max-shard-bytes", type=int, default=0)
    a = ap.parse_args()
    day = a.day.strip() or utc_day()
    runtime = Path(a.runtime) if a.runtime else default_crypto_dir(ROOT)
    kwargs = {}
    if a.max_shard_bytes:
        kwargs["max_shard_bytes"] = a.max_shard_bytes
    manifest = archive_day(day, runtime_root=runtime, out_root=Path(a.out), **kwargs)
    print(json.dumps({"day": day, "files": manifest["files"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
