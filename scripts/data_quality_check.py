"""Chunked Pandera quality check for SQRC recorded tables.

python scripts/data_quality_check.py --day 2026-12-29 --table option_ocim_trades
python scripts/data_quality_check.py --root private --day 2026-12-29 --table all --github-summary

SQRC_DQ_MODE=warn (default): hard violations are reported, archive is not blocked.
SQRC_DQ_MODE=enforce: hard failures restore/quarantine the matching table and exit 2.

Reads archive CSV / Parquet and live .jsonl / .jsonl.zst. Never loads a whole
day into memory. Observation only. PRODUCTION_WEIGHT = 0.0. Not investment advice.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from quant_lab.data_quality import (  # noqa: E402
    ALL_TABLES,
    CHUNK_ROWS,
    PRODUCTION_WEIGHT,
    canonical_table,
    format_summary,
    resolve_dq_mode,
    restore_failed_tables,
    validate_day,
    validate_table,
    write_github_summary,
)
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT as OCIM_WEIGHT  # noqa: E402

assert PRODUCTION_WEIGHT == 0.0
assert OCIM_WEIGHT == 0.0


def _tables(raw: str) -> list[str]:
    text = str(raw or "").strip()
    if text in {"all", "*"}:
        return list(ALL_TABLES)
    return [canonical_table(part) for part in text.replace(",", " ").split() if part]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SQRC Pandera data-quality gate")
    parser.add_argument("--day", required=True, help="YYYY-MM-DD")
    parser.add_argument("--table", required=True, help="table name, or all")
    parser.add_argument("--root", default=".", help="archive root, live_window parent, or private checkout")
    parser.add_argument("--chunk-rows", type=int, default=CHUNK_ROWS)
    parser.add_argument("--json-out", default="", help="write compact JSON report here")
    parser.add_argument("--github-summary", action="store_true")
    parser.add_argument("--mode", default="", help="warn | enforce; default SQRC_DQ_MODE or warn")
    parser.add_argument("--restore-on-hard", action="store_true", help="enforce only: git-restore hard-failed tables")
    parser.add_argument("--redact-samples", action="store_true", help="omit prices/symbols from samples")
    parser.add_argument("--keep-samples", action="store_true", help="keep samples even on GitHub Actions")
    args = parser.parse_args(argv)

    mode = resolve_dq_mode(args.mode or None)
    ci = os.environ.get("GITHUB_ACTIONS") == "true"
    redact = bool(args.redact_samples or (ci and not args.keep_samples))
    tables = _tables(args.table)
    root = Path(args.root)
    if len(tables) == 1:
        report = validate_table(root, args.day, tables[0], chunk_rows=args.chunk_rows, redact_samples=redact)
        wrapped = {"day": report["day"], "hard_fail": report["hard_fail"], "tables": [report], "production_weight": PRODUCTION_WEIGHT}
    else:
        wrapped = validate_day(root, args.day, tables, chunk_rows=args.chunk_rows, redact_samples=redact)
    wrapped["mode"] = mode

    summary = format_summary(wrapped, redact=redact, mode=mode)
    print(summary)
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(wrapped, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    if args.github_summary or ci:
        write_github_summary(summary)

    failed = [item["table"] for item in wrapped["tables"] if item["hard_fail"]]
    if mode != "enforce":
        if failed:
            print("::warning::data quality hard fail in warn mode; archive commit not blocked:", ", ".join(failed))
        elif any(item["soft"] for item in wrapped["tables"]):
            print("::warning::data quality soft warnings only; archive commit allowed")
        return 0

    restore = bool(args.restore_on_hard)
    if failed and restore:
        restored = restore_failed_tables(root, failed)
        print("quarantine: blocked archive tables:", ", ".join(restored) or "(none)")
        if args.github_summary or ci:
            write_github_summary("Quarantine: did not commit " + ", ".join(restored))
    if failed:
        print("::error::data quality hard fail:", ", ".join(failed))
        return 2
    if any(item["soft"] for item in wrapped["tables"]):
        print("::warning::data quality soft warnings only; archive commit allowed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
