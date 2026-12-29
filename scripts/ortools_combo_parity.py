"""Compare OR-Tools shadow combo pairing vs existing OCIM V3 pairing for one day.

Observation only; PRODUCTION_WEIGHT stays 0.0. Not investment advice.
Coverage is not accuracy. Missing inputs exit 2.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from quant_lab.ocim_v3.constants import PAIR_WINDOW_MS, PRODUCTION_WEIGHT  # noqa: E402
from quant_lab.ortools_combo_shadow import (  # noqa: E402
    DEFAULT_MAX_CLUSTER,
    DEFAULT_SOLVER_MS,
    DEFAULT_WINDOW_MS,
    compare_pairings,
    existing_pair_groups,
    load_day_prints,
    pair_prints_ortools,
    read_shadow,
    require_ortools,
    shadow_path,
)

assert PRODUCTION_WEIGHT == 0.0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="OR-Tools shadow vs existing combo pairing parity")
    p.add_argument("--day", required=True)
    p.add_argument("--shadow", default="", help="shadow jsonl; default data/live_window/shadow_combo/<day>.jsonl")
    p.add_argument("--ocim01", default="", help="OCIM-01 jsonl used to rebuild existing pairing")
    p.add_argument("--parquet-root", default="", help="optional sqrc-data root")
    p.add_argument("--window-ms", type=int, default=DEFAULT_WINDOW_MS, help="OR-Tools cluster window")
    p.add_argument("--baseline-window-ms", type=int, default=PAIR_WINDOW_MS, help="existing pair_prints window")
    p.add_argument("--solver-ms", type=int, default=DEFAULT_SOLVER_MS)
    p.add_argument("--max-cluster", type=int, default=DEFAULT_MAX_CLUSTER)
    p.add_argument("--rerun-shadow", action="store_true", help="recompute OR-Tools pairing instead of reading jsonl")
    p.add_argument("--report", default="", help="optional JSON report path")
    args = p.parse_args(argv)

    day = args.day[:10]
    prints = load_day_prints(
        day,
        ocim01=args.ocim01 or None,
        parquet_root=args.parquet_root or None,
    )
    if not prints:
        print(f"no OCIM-01 prints for {day}", file=sys.stderr)
        return 2

    if args.rerun_shadow:
        try:
            require_ortools()
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        shadow_groups = pair_prints_ortools(
            prints,
            window_ms=args.window_ms,
            timeout_ms=args.solver_ms,
            max_cluster=args.max_cluster,
        )
        shadow_rows = [g.compact() for g in shadow_groups]
        shadow_file = "(rerun)"
    else:
        shadow_file = Path(args.shadow) if args.shadow else shadow_path(day)
        if not Path(shadow_file).is_file():
            print(f"missing shadow file {shadow_file}", file=sys.stderr)
            return 2
        shadow_rows = read_shadow(Path(shadow_file))

    baseline_rows = existing_pair_groups(prints, window_ms=args.baseline_window_ms)
    report = compare_pairings(shadow_rows, baseline_rows)
    report["day"] = day
    report["shadow"] = str(shadow_file)
    report["n_prints"] = len(prints)
    report["ortools_window_ms"] = args.window_ms
    report["baseline_window_ms"] = args.baseline_window_ms
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
