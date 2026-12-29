"""SQRC看盘自定义报警进程。

只读 8765 的 /data（或 /api/state），不进成交路径，不写行情，不录制。
看盘卡住或本进程退出都不影响 8765。PRODUCTION_WEIGHT 保持 0.0。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from quant_lab.window_alerts import (  # noqa: E402
    PRODUCTION_WEIGHT,
    deliver,
    fetch_json,
    load_config,
    load_state,
    save_state,
    scan_alerts,
)


def parent_alive(pid: int) -> bool:
    if pid <= 0:
        return True
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def poll_once(base: str, root: Path, timeout: float = 2.0) -> list[dict]:
    payload = None
    for path in ("/data", "/api/state"):
        try:
            payload = fetch_json(base, path, timeout=timeout)
            break
        except Exception:  # noqa: BLE001
            payload = None
    if not isinstance(payload, dict):
        return []
    cfg = load_config(root)
    state = load_state(root)
    events, new_state = scan_alerts(payload, cfg, state)
    if events:
        save_state(new_state, root)
        for event in events:
            deliver(event, cfg, root=root)
    elif new_state.get("fired") != state.get("fired"):
        save_state(new_state, root)
    return events


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("LIVE_WINDOW_ALERTS_BASE", "http://127.0.0.1:8765"))
    ap.add_argument("--interval", type=float, default=float(os.environ.get("LIVE_WINDOW_ALERTS_INTERVAL", "2")))
    ap.add_argument("--parent-pid", type=int, default=0)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--root", default="")
    args = ap.parse_args(argv)
    root = Path(args.root) if args.root else ROOT
    if PRODUCTION_WEIGHT != 0.0:
        print("PRODUCTION_WEIGHT changed", flush=True)
        return 2
    pid_file = root / "data" / "live_window" / "alerts.pid"
    try:
        pid_file.parent.mkdir(parents=True, exist_ok=True)
        pid_file.write_text(str(os.getpid()), encoding="utf-8")
    except OSError:
        pid_file = None
    interval = max(0.5, float(args.interval))
    try:
        while True:
            if args.parent_pid and not parent_alive(args.parent_pid):
                return 0
            try:
                poll_once(args.base, root)
            except Exception as exc:  # noqa: BLE001
                print(f"alert poll skipped: {type(exc).__name__}", flush=True)
            if args.once:
                return 0
            time.sleep(interval)
    finally:
        if pid_file is not None:
            try:
                if pid_file.is_file() and pid_file.read_text(encoding="utf-8").strip() == str(os.getpid()):
                    pid_file.unlink()
            except OSError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
