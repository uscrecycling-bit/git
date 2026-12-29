"""Compare tclf classical algorithms with SQRC single-leg direction.

Benchmark only. Does not change live SQRC看盘 output.

  python scripts/option_tclf_benchmark.py --day 2026-12-28
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from option_dir_replay import classify_prints, load_prints  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402
from quant_lab.option_tclf_benchmark import compare, load_tclf  # noqa: E402

assert PRODUCTION_WEIGHT == 0.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark tclf vs SQRC single-leg direction")
    parser.add_argument("--day", required=True)
    parser.add_argument("--ocim", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if load_tclf() is None:
        print("tclf is not installed; benchmark skipped (optional dependency)")
        return 0
    prints, meta = load_prints(args.day, ocim=args.ocim, data_root=args.data_root)
    rows = classify_prints(prints, mode="improved")
    report = compare(rows)
    report["day"] = args.day
    report["load"] = meta
    if args.json:
        slim = dict(report)
        for block in (slim.get("algorithms") or {}).values():
            block["disagreements"] = block.get("disagreements", [])[:50]
            block["sqrc_unknown_resolved_rows"] = block.get("sqrc_unknown_resolved_rows", [])[:50]
        print(json.dumps(slim, ensure_ascii=False, indent=2, default=str))
        return 0
    print(f"day {args.day} n={report['n']} SQRC ?={report.get('sqrc_unknown')} resolved_any={report.get('sqrc_unknown_resolved_any')}")
    for name, block in (report.get("algorithms") or {}).items():
        print(
            f"  {name}: agreement {block['agreement_pct']}% "
            f"({block['agree']}/{block['compared']}) "
            f"disagree {len(block['disagreements'])} "
            f"SQRC? resolved {block['sqrc_unknown_resolved']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
