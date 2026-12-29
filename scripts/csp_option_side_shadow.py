"""Shadow CSP single-leg option sides. Off unless --enable or SQRC_CSP_SHADOW=1.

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

from quant_lab.csp_option_side import (  # noqa: E402
    DEFAULT_FEED,
    csp_status,
    load_replay_inputs,
    require_csp,
    run_live_feed,
    run_live_tail,
    run_replay,
    run_simulated_live,
    shadow_enabled,
    shadow_path,
    write_shadow,
)
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402

assert PRODUCTION_WEIGHT == 0.0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="SQRC CSP shadow single-leg option sides")
    p.add_argument("--enable", action="store_true", help="required unless SQRC_CSP_SHADOW=1")
    p.add_argument("--status", action="store_true", help="print csp import status and exit")
    p.add_argument("--mode", choices=("replay", "sim-live", "live", "tail", "status"), default="replay")
    p.add_argument("--day", default="", help="YYYY-MM-DD")
    p.add_argument("--ocim01", default="", help="OCIM-01 jsonl path")
    p.add_argument("--parquet-root", default="", help="sqrc-data root with option_ocim_* tables")
    p.add_argument("--quotes", default="", help="optional quote jsonl")
    p.add_argument("--out", default="", help="shadow jsonl path")
    p.add_argument("--feed", default=DEFAULT_FEED, help="live 8765 /data URL")
    p.add_argument("--tail", default="", help="recorded jsonl to tail")
    p.add_argument("--seconds", type=float, default=None, help="live/tail duration")
    p.add_argument("--poll", type=float, default=0.75)
    args = p.parse_args(argv)

    status = csp_status()
    if args.status or args.mode == "status":
        print(json.dumps(status, ensure_ascii=False))
        return 0 if status["has_csp"] else 2

    if not shadow_enabled(args.enable):
        print("CSP shadow is off. Pass --enable or set SQRC_CSP_SHADOW=1.", file=sys.stderr)
        return 2
    try:
        require_csp()
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    day = (args.day or "")[:10]
    out = Path(args.out) if args.out else (shadow_path(day) if day else None)

    if args.mode in {"replay", "sim-live"}:
        if not day and not args.ocim01 and not args.parquet_root:
            print("replay needs --day and/or --ocim01 / --parquet-root", file=sys.stderr)
            return 2
        trades, quotes = load_replay_inputs(
            day or "1970-01-01",
            ocim01=args.ocim01 or None,
            parquet_root=args.parquet_root or None,
            quotes_path=args.quotes or None,
        )
        rows = run_replay(trades, quotes) if args.mode == "replay" else run_simulated_live(trades, quotes)
        if out is None:
            print("need --out or --day to write shadow jsonl", file=sys.stderr)
            return 2
        write_shadow(out, rows)
        print(json.dumps({"mode": args.mode, "n": len(rows), "out": str(out), "csp": status}, ensure_ascii=False))
        return 0

    if out is None:
        print("live/tail needs --out or --day", file=sys.stderr)
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    if args.mode == "live":
        n = run_live_feed(day=day, out_path=out, url=args.feed, poll_s=args.poll, seconds=args.seconds)
    else:
        tail = Path(args.tail) if args.tail else None
        if tail is None:
            print("tail mode needs --tail", file=sys.stderr)
            return 2
        n = run_live_tail(path=tail, out_path=out, seconds=args.seconds, from_start=True)
    print(json.dumps({"mode": args.mode, "n": n, "out": str(out)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
