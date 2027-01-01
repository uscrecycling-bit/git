"""8766 trial gate: copy already loaded, burst replay, stall/memory/count checks.

  python scripts/window_trial.py --port 8766 --live-port 8765 --seconds 20
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402
from quant_lab.window_replay import DEFAULT_MEMORY_CAP_MB, PAGE_STALL_S  # noqa: E402
from quant_lab.window_status import process_rss_mb  # noqa: E402

assert PRODUCTION_WEIGHT == 0.0


def fetch(url: str, timeout: float = 4.0):
    req = urllib.request.Request(url, headers={"Host": url.split("/")[2]})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read()
        kind = resp.headers.get("Content-Type") or ""
        if "json" in kind or url.endswith("/data") or "/api/" in url:
            return resp.status, json.loads(body.decode() or "{}")
        return resp.status, body.decode("utf-8", "replace")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--live-port", type=int, default=8765)
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--memory-cap-mb", type=float, default=DEFAULT_MEMORY_CAP_MB)
    p.add_argument("--pid", type=int, default=0)
    p.add_argument("--stall-s", type=float, default=PAGE_STALL_S)
    return p.parse_args(argv)


def counts(port: int) -> tuple[int, int]:
    _code, data = fetch(f"http://127.0.0.1:{port}/data")
    if not isinstance(data, dict):
        return 0, 0
    options = data.get("option_count")
    dark = data.get("dark_count")
    if options is None:
        options = len(data.get("options") or [])
    if dark is None:
        dark = len(data.get("dark") or [])
    return int(options or 0), int(dark or 0)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = {
        "ok": False,
        "page_ok": False,
        "status_ok": False,
        "stall": False,
        "memory_ok": False,
        "counts_ok": False,
        "reasons": [],
        "production_weight": PRODUCTION_WEIGHT,
    }
    try:
        code, html = fetch(f"http://127.0.0.1:{args.port}/")
        report["page_ok"] = code == 200 and "SQRC" in str(html)
    except Exception as exc:  # noqa: BLE001
        report["reasons"].append(f"page load failed: {type(exc).__name__}")
        print(json.dumps(report, ensure_ascii=False))
        return 1
    try:
        _c, status = fetch(f"http://127.0.0.1:{args.port}/api/status")
        report["status_ok"] = isinstance(status, dict) and "lights" in status
        if not report["status_ok"]:
            report["reasons"].append("/api/status missing lights")
    except Exception as exc:  # noqa: BLE001
        report["reasons"].append(f"/api/status failed: {type(exc).__name__}")
        print(json.dumps(report, ensure_ascii=False))
        return 1

    live_opt = live_dark = 0
    live_demo = False
    try:
        _c, live_data = fetch(f"http://127.0.0.1:{args.live_port}/data")
        if isinstance(live_data, dict):
            live_demo = str(live_data.get("day") or "") == "演示" or str(live_data.get("option_day") or "") == "演示"
            live_opt = int(live_data.get("option_count") or len(live_data.get("options") or []) or 0)
            live_dark = int(live_data.get("dark_count") or len(live_data.get("dark") or []) or 0)
    except Exception:
        live_opt = live_dark = 0
    try:
        trial_opt, trial_dark = counts(args.port)
    except Exception as exc:  # noqa: BLE001
        report["reasons"].append(f"trial /data failed: {type(exc).__name__}")
        print(json.dumps(report, ensure_ascii=False))
        return 1
    report["live_counts"] = {"option": live_opt, "dark": live_dark}
    report["trial_counts"] = {"option": trial_opt, "dark": trial_dark}
    report["live_demo"] = live_demo
    if live_demo:
        # 演示窗口的单子只在内存里，试跑进程刚起来时条数可以少于已经跑了一阵的线上演示。
        report["counts_ok"] = trial_opt > 0 and trial_dark > 0
    else:
        report["counts_ok"] = trial_opt >= live_opt and trial_dark >= live_dark
    deadline = time.time() + max(3.0, float(args.seconds))
    started = time.time()
    max_age = 0.0
    max_rss = 0.0
    last_now = None
    moved = False
    while time.time() < deadline:
        try:
            _c, health = fetch(f"http://127.0.0.1:{args.port}/api/status")
            age = health.get("page_age_s") if isinstance(health, dict) else None
            if age is not None:
                max_age = max(max_age, float(age))
                warmed = (time.time() - started) >= 8.0
                if warmed and float(age) > float(args.stall_s):
                    report["stall"] = True
                    report["reasons"].append(f"page stalled {age}s > {args.stall_s}s")
                    break
            _c, data = fetch(f"http://127.0.0.1:{args.port}/data")
            now = data.get("now") if isinstance(data, dict) else None
            if last_now and now and now != last_now:
                moved = True
            last_now = now or last_now
        except Exception as exc:  # noqa: BLE001
            report["reasons"].append(f"trial health poll failed: {type(exc).__name__}")
            report["stall"] = True
            break
        rss = process_rss_mb(args.pid or None)
        if rss is not None:
            max_rss = max(max_rss, rss)
            if rss > float(args.memory_cap_mb):
                report["reasons"].append(f"memory {rss} MB > cap {args.memory_cap_mb}")
                break
        time.sleep(0.4)
    report["max_page_age_s"] = round(max_age, 2)
    report["max_rss_mb"] = round(max_rss, 1) if max_rss else None
    report["memory_ok"] = max_rss <= float(args.memory_cap_mb) if max_rss else True
    try:
        end_opt, end_dark = counts(args.port)
        report["trial_counts_end"] = {"option": end_opt, "dark": end_dark}
        if live_demo:
            report["counts_ok"] = end_opt > 0 and end_dark > 0
        else:
            report["counts_ok"] = end_opt >= live_opt and end_dark >= live_dark
        if not report["counts_ok"] and "trial record counts shorter than live" not in report["reasons"]:
            report["reasons"].append("trial record counts shorter than live")
    except Exception:
        pass
    report["clock_moved"] = moved
    if not moved:
        report["reasons"].append("/data now did not advance")
    report["ok"] = bool(
        report["page_ok"]
        and report["status_ok"]
        and report["counts_ok"]
        and report["memory_ok"]
        and not report["stall"]
        and moved
        and not report["reasons"]
    )
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
