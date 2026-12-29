"""Pack local 8765 NBBO sidecars and quote tape into private Parquet shards.

python scripts/nbbo_archive.py --day 2026-12-28 --out D:\\sqrc-data

Reads data/live_window/nbbo and data/live_window/nbbo_quotes. Writes
option_nbbo_quotes/<day>/part-NNN.parquet. Does not call Alpaca. Home PC uploads
to uscrecycling-bit/sqrc-data. Observation only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from quant_lab.live_nbbo import default_nbbo_dir, default_quote_tape_dir  # noqa: E402
from quant_lab.live_record_io import load_closed_hour_records, load_day_records  # noqa: E402
from quant_lab.nbbo_archive import quotes_from_trade_rows, write_quote_archive  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402

assert PRODUCTION_WEIGHT == 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", required=True, help="ET day YYYY-MM-DD")
    ap.add_argument("--nbbo", default="", help="per-trade NBBO sidecar dir")
    ap.add_argument("--tape", default="", help="change-only quote tape dir")
    ap.add_argument("--ocim01", default="", help="optional OCIM-01 dir for causal pins")
    ap.add_argument("--out", required=True, help="sqrc-data clone or output folder")
    ap.add_argument("--max-shard-bytes", type=int, default=0)
    ap.add_argument(
        "--closed-hours-only",
        action="store_true",
        help="pack only finished hourly shards; skip the still-open ET hour",
    )
    a = ap.parse_args()
    day = str(a.day)[:10]
    nbbo_dir = Path(a.nbbo) if a.nbbo else default_nbbo_dir(ROOT)
    tape_dir = Path(a.tape) if a.tape else default_quote_tape_dir(ROOT)
    loader = load_closed_hour_records if a.closed_hours_only else load_day_records
    trades = loader(Path(a.ocim01), day) if a.ocim01 else []
    sidecar = loader(nbbo_dir, day)
    tape = loader(tape_dir, day)
    quotes = list(tape) + quotes_from_trade_rows(sidecar) + quotes_from_trade_rows(trades)
    kwargs = {}
    if a.max_shard_bytes:
        kwargs["max_shard_bytes"] = a.max_shard_bytes
    manifest = write_quote_archive(Path(a.out), day, quotes, trades or sidecar, **kwargs)
    print(json.dumps({"day": day, "rows": manifest["rows"], "files": manifest["files"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
