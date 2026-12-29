"""Compare CSP shadow sides vs existing live_window / recorder sides for one day.

Exit 1 when agreement is below --threshold. Exit 2 on missing inputs.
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
    compare_sides,
    existing_live_sides,
    read_shadow,
    shadow_path,
)
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402

assert PRODUCTION_WEIGHT == 0.0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="CSP shadow vs live option-side parity")
    p.add_argument("--day", required=True)
    p.add_argument("--shadow", default="", help="shadow jsonl; default data/live_window/shadow_csp/<day>.jsonl")
    p.add_argument("--live", default="", help="live sides json/jsonl or /data dump")
    p.add_argument("--nbbo", default="", help="live_window NBBO sidecar")
    p.add_argument("--ocim01", default="", help="OCIM-01 jsonl fallback scored by live classifier")
    p.add_argument("--data-url", default="", help="optional http://127.0.0.1:8765/data")
    p.add_argument("--threshold", type=float, default=1.0, help="minimum agreement in [0,1]")
    p.add_argument("--report", default="", help="optional JSON report path")
    args = p.parse_args(argv)

    day = args.day[:10]
    shadow_file = Path(args.shadow) if args.shadow else shadow_path(day)
    if not shadow_file.is_file():
        print(f"missing shadow file {shadow_file}", file=sys.stderr)
        return 2
    shadow_rows = read_shadow(shadow_file)
    live_rows = existing_live_sides(
        day,
        live_path=args.live or None,
        nbbo_path=args.nbbo or None,
        ocim01=args.ocim01 or None,
        data_url=args.data_url or None,
    )
    report = compare_sides(shadow_rows, live_rows)
    report["day"] = day
    report["threshold"] = float(args.threshold)
    report["shadow"] = str(shadow_file)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
    if report["compared"] == 0 or report["agreement"] is None:
        print("no overlapping trades to compare", file=sys.stderr)
        return 2
    if float(report["agreement"]) + 1e-12 < float(args.threshold):
        print(
            f"agreement {report['agreement']:.4f} < threshold {float(args.threshold):.4f}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
