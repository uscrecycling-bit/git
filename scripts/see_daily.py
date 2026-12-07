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
from simons_evolution.error_learning import analyze_errors, render_error_markdown  # noqa: E402
from simons_evolution.task_queue import queue_alert, queue_error_tasks  # noqa: E402
from simons_evolution.hypothesis_bridge import register_error_hypotheses  # noqa: E402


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
    forecasts = load_forecasts(input_path)
    result = review(forecasts)
    error_analysis = analyze_errors(forecasts)
    result["error_analysis"] = error_analysis
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (out / f"{stamp}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / f"{stamp}.md").write_text(render_markdown(result) + chr(10) + render_error_markdown(error_analysis), encoding="utf-8")
    added = register_error_hypotheses(error_analysis)
    if added:
        print(json.dumps({"new_hypotheses": added}, ensure_ascii=False))
    print(json.dumps({"status": result["status"], "matured_n": result["matured_n"], "alert": result["alert"], "error_hypotheses": len(error_analysis.get("hypotheses", [])), "missing_dimensions": error_analysis.get("dimensions_missing", [])}, ensure_ascii=False))
    if args.enqueue:
        queued = {"drift_alert": None, "error_tasks": []}
        try:   # 排队失败（路由 / GitHub）不挡住假设登记和报告；错误原样打印
            if result["alert"]:
                queued["drift_alert"] = queue_alert(result["alert"])
            if error_analysis["status"] == "ok":
                queued["error_tasks"] = queue_error_tasks(error_analysis)
        except Exception as exc:  # noqa: BLE001
            queued["error"] = f"{type(exc).__name__}: {exc}"
            print(json.dumps({"queue": queued}, ensure_ascii=False))
            return 1
        print(json.dumps({"queue": queued}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

