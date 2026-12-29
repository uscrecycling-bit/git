"""Build, query, or parity-check the local ArcticDB cache of sqrc-data archives.

Parquet / daily CSV in the private archive stay canonical. This cache is
rebuildable and must live outside the git repo.

  python scripts/arctic_store.py build --archive <sqrc-data> --start 2026-12-28
  python scripts/arctic_store.py parity --archive <sqrc-data> --day 2026-12-28
  python scripts/arctic_store.py read --table option_ocim_trades --start 2026-12-28 --ticker NVDA

Observation only. PRODUCTION_WEIGHT stays 0.0. Not investment advice.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant_lab.arctic_store import (  # noqa: E402
    DEFAULT_TABLES,
    default_map_size,
    default_store_path,
    open_store,
    parity_tables,
)
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402

assert PRODUCTION_WEIGHT == 0.0


def _tables(text: str | None) -> list[str] | None:
    if not text:
        return None
    return [part.strip() for part in text.split(",") if part.strip()]


def _tickers(text: str | None) -> list[str] | None:
    if not text:
        return None
    return [part.strip() for part in text.replace(",", " ").split() if part.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SQRC ArcticDB rebuildable query cache")
    parser.add_argument("--store", default=None, help="LMDB directory outside the repo")
    parser.add_argument("--map-size", default=None, help="LMDB map size, e.g. 2GB")
    sub = parser.add_subparsers(dest="cmd", required=True)

    build = sub.add_parser("build", help="Ingest archive shards for a date range")
    build.add_argument("--archive", required=True, help="Path to sqrc-data checkout or local copy")
    build.add_argument("--start", required=True)
    build.add_argument("--end", default=None)
    build.add_argument("--tables", default=None, help="Comma-separated table names")
    build.add_argument("--tickers", default=None)

    parity = sub.add_parser("parity", help="Compare archive vs ArcticDB for one day")
    parity.add_argument("--archive", required=True)
    parity.add_argument("--day", required=True)
    parity.add_argument("--tables", default=None)

    read = sub.add_parser("read", help="Query the cache")
    read.add_argument("--table", required=True)
    read.add_argument("--start", default=None)
    read.add_argument("--end", default=None)
    read.add_argument("--ticker", default=None)
    read.add_argument("--columns", default=None)
    read.add_argument("--limit", type=int, default=20)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    store = open_store(args.store or default_store_path(), map_size=args.map_size or default_map_size())
    if args.cmd == "build":
        reports = store.ingest_range(
            args.archive,
            args.start,
            args.end,
            tables=_tables(args.tables),
            tickers=_tickers(args.tickers),
        )
        written = sum(item["written_rows"] for item in reports)
        print(json.dumps({"days": reports, "written_rows": written, "store": str(store.path)}, ensure_ascii=False))
        return 0
    if args.cmd == "parity":
        reports = parity_tables(store, args.archive, args.day, tables=_tables(args.tables) or list(DEFAULT_TABLES))
        print(json.dumps(reports, ensure_ascii=False, indent=2))
        return 0 if reports and all(item["ok"] for item in reports) else 1
    frame = store.read(
        args.table,
        start=args.start,
        end=args.end,
        columns=_tables(args.columns),
        ticker=args.ticker,
    )
    print(f"rows={len(frame)}")
    if args.limit and len(frame):
        print(frame.head(args.limit).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
