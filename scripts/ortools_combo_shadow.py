"""Shadow OR-Tools combo pairing. Off unless --enable or SQRC_ORTOOLS_SHADOW=1.

Does not change live_window /data, recorder files, alerts, or archives.
Observation only; PRODUCTION_WEIGHT stays 0.0. Not investment advice.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402
from quant_lab.ortools_combo_shadow import (  # noqa: E402
    DEFAULT_MAX_CLUSTER,
    DEFAULT_SOLVER_MS,
    DEFAULT_WINDOW_MS,
    load_day_prints,
    ortools_status,
    require_ortools,
    run_replay,
    shadow_enabled,
    shadow_path,
    write_shadow,
)

assert PRODUCTION_WEIGHT == 0.0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="SQRC OR-Tools shadow combo pairing")
    p.add_argument("--enable", action="store_true", help="required unless SQRC_ORTOOLS_SHADOW=1")
    p.add_argument("--status", action="store_true", help="print ortools import status and exit")
    p.add_argument("--day", default="", help="YYYY-MM-DD")
    p.add_argument("--ocim01", default="", help="OCIM-01 jsonl path")
    p.add_argument("--parquet-root", default="", help="sqrc-data root with option_ocim_trades")
    p.add_argument("--out", default="", help="shadow jsonl path")
    p.add_argument("--window-ms", type=int, default=DEFAULT_WINDOW_MS)
    p.add_argument("--solver-ms", type=int, default=DEFAULT_SOLVER_MS)
    p.add_argument("--max-cluster", type=int, default=DEFAULT_MAX_CLUSTER)
    args = p.parse_args(argv)

    status = ortools_status()
    if args.status:
        print(json.dumps(status, ensure_ascii=False))
        return 0 if status["has_ortools"] else 2

    if not shadow_enabled(args.enable):
        print("OR-Tools combo shadow is off. Pass --enable or set SQRC_ORTOOLS_SHADOW=1.", file=sys.stderr)
        return 2
    try:
        require_ortools()
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    day = (args.day or "")[:10]
    if not day and not args.ocim01 and not args.parquet_root:
        print("replay needs --day and/or --ocim01 / --parquet-root", file=sys.stderr)
        return 2
    prints = load_day_prints(
        day or "1970-01-01",
        ocim01=args.ocim01 or None,
        parquet_root=args.parquet_root or None,
    )
    groups = run_replay(
        prints,
        window_ms=args.window_ms,
        timeout_ms=args.solver_ms,
        max_cluster=args.max_cluster,
    )
    out = Path(args.out) if args.out else (shadow_path(day) if day else None)
    if out is None:
        print("need --out or --day to write shadow jsonl", file=sys.stderr)
        return 2
    write_shadow(out, groups)
    print(json.dumps({
        "n_prints": len(prints),
        "n_groups": len(groups),
        "n_combos": sum(1 for g in groups if g.kind == "COMBO"),
        "out": str(out),
        "ortools": status,
        "window_ms": args.window_ms,
        "solver_ms": args.solver_ms,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
