"""Run the SEE prediction-review loop without training or changing the model."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simons_evolution.forecast_review import load_forecasts, render_markdown, review  # noqa: E402
from simons_evolution.task_queue import queue_alert  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/forecast/spy_oos.csv")
    parser.add_argument("--out", default="reports/see/daily_review")
    parser.add_argument("--enqueue", action="store_true", help="Route a registered forecast-drift alert through the shared AOE queue")
    args = parser.parse_args()
    input_path = ROOT / args.input
    if not input_path.is_file():
        print(f"forecast file missing: {args.input}", file=sys.stderr)
        return 2
    result = review(load_forecasts(input_path))
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (out / f"{stamp}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / f"{stamp}.md").write_text(render_markdown(result), encoding="utf-8")
    print(json.dumps({"status": result["status"], "matured_n": result["matured_n"], "alert": result["alert"]}, ensure_ascii=False))
    if args.enqueue and result["alert"]:
        print(json.dumps({"queue": queue_alert(result["alert"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

