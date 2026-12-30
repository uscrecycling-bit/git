"""After-close hourly gzip compact for finished 看盘 day files.

  python scripts/compact_finished_days.py --root data/live_window --dry-run

Never touches today's file, never runs 09:20-16:20 ET on trading days, never
compresses or deletes nbbo_quotes. Originals move to _raw_archive only after
count and hash checks pass. PRODUCTION_WEIGHT stays 0.0.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant_lab.live_day_compact import (  # noqa: E402
    COMPACT_STORES,
    alert_failure,
    compact_live_window,
)
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402

assert PRODUCTION_WEIGHT == 0.0
ET = ZoneInfo("America/New_York")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Compact finished 看盘 day JSONL into hourly gzip shards")
    p.add_argument("--root", default="", help="live_window data folder; default data/live_window")
    p.add_argument("--day", default="", help="YYYY-MM-DD; default every finished day found")
    p.add_argument("--store", action="append", default=[], help="ocim01 / dark / nbbo; repeatable")
    p.add_argument("--dry-run", action="store_true", help="plan only; write nothing")
    p.add_argument("--now", default="", help="ISO timestamp override for tests")
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    p.add_argument("--log", default="", help="append a one-line result to this log file")
    args = p.parse_args(argv)

    root = Path(args.root) if args.root else ROOT / "data" / "live_window"
    now = None
    if args.now:
        now = datetime.fromisoformat(args.now.replace("Z", "+00:00"))
        if now.tzinfo is None:
            now = now.replace(tzinfo=ET)
    stores = tuple(args.store) if args.store else COMPACT_STORES
    days = [args.day[:10]] if args.day else None
    report = compact_live_window(root, now=now, dry_run=args.dry_run, stores=stores, days=days)
    text = json.dumps(report, ensure_ascii=False, indent=2 if args.json else None)
    if args.json:
        sys.stdout.write(text + "\n")
    else:
        status = "ok" if report.get("ok") else "FAILED"
        skipped = report.get("skipped") or ""
        sys.stdout.write(
            f"compact {status} dry_run={args.dry_run} today={report.get('today')} "
            f"market_hours={report.get('market_hours')} {skipped}\n"
        )
        for item in report.get("results") or []:
            sys.stdout.write(
                f"  {item.get('store')} {item.get('day', '')} "
                f"{item.get('reason')} ok={item.get('ok')}\n"
            )
    if args.log:
        log_path = Path(args.log)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        line = (
            f"{datetime.now(ET).strftime('%Y-%m-%d %H:%M')} "
            f"ok={report.get('ok')} dry_run={args.dry_run} "
            f"skipped={report.get('skipped') or ''} n={len(report.get('results') or [])}\n"
        )
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line)
    if not report.get("ok"):
        alert_failure("SQRC看盘收盘压缩失败：原始日文件仍留在原处，没有删除。")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
