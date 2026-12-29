"""Offline DuckDB ASOF quote match and single-leg direction recompute.

Pure offline. No Alpaca calls. Observation only; PRODUCTION_WEIGHT stays 0.0.

  python scripts/duckdb_recompute.py --day 2026-12-28 --data-root PATH

PATH may be the git checkout, a live_window folder, or a sqrc-data archive root.
Reads OCIM-01 / NBBO jsonl and jsonl.zst, plus option_ocim_trades / quotes Parquet.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant_lab.duckdb_recompute import (  # noqa: E402
    default_out_dir,
    format_summary_text,
    run_recompute,
)
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402

assert PRODUCTION_WEIGHT == 0.0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="SQRC offline DuckDB option quote match + direction recompute")
    p.add_argument("--day", required=True, help="YYYY-MM-DD")
    p.add_argument("--data-root", required=True, help="git checkout, live_window dir, or sqrc-data root")
    p.add_argument("--out", default="", help="output folder; default under data-root")
    p.add_argument("--json", action="store_true", help="print summary JSON")
    args = p.parse_args(argv)
    day = str(args.day)[:10]
    out = Path(args.out) if args.out else default_out_dir(args.data_root, day)
    try:
        summary = run_recompute(day, args.data_root, out_dir=out)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if args.json:
        json.dump(summary, sys.stdout, ensure_ascii=False, indent=2)
        sys.stdout.write("\n")
    else:
        sys.stdout.write(format_summary_text(summary) + "\n")
        sys.stdout.write(f"wrote {out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
