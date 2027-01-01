"""Start collector, compute and UI as separate processes.

Same port 8765 and the same page. Windows uses multiprocessing spawn.
Observation only. PRODUCTION_WEIGHT stays 0.0. Does not start crypto.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab.kanpan_collector import run_collector
from quant_lab.kanpan_compute import run_compute
from quant_lab.kanpan_runtime import data_root, process_alive, read_pid
from quant_lab.kanpan_ui import run_ui
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0
ET = ZoneInfo("America/New_York")


def _today() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d")


def start_role(role: str, day: str, port: int, root: str, feed: str, stop_file: str) -> mp.Process:
    ctx = mp.get_context("spawn")
    if role == "collector":
        target = run_collector
        args = (day, feed, root, stop_file)
    elif role == "compute":
        target = run_compute
        args = (day, root, stop_file)
    elif role == "ui":
        target = run_ui
        args = (day, port, root, stop_file)
    else:
        raise ValueError(role)
    proc = ctx.Process(target=target, args=args, name=f"kanpan-{role}", daemon=False)
    proc.start()
    return proc


def launch(day: str, port: int, root: str, feed: str, stop_file: str) -> int:
    os.environ.setdefault("CRYPTO_RECORDER", "0")
    if root:
        os.environ["SQRC_KANPAN_DATA"] = root
    data_root().mkdir(parents=True, exist_ok=True)
    stop = Path(stop_file) if stop_file else data_root() / "health" / "stop"
    if stop.exists():
        stop.unlink()
    children = {
        "collector": start_role("collector", day, port, root, feed, str(stop)),
        "compute": start_role("compute", day, port, root, feed, str(stop)),
        "ui": start_role("ui", day, port, root, feed, str(stop)),
    }
    print(f"窗口地址 http://127.0.0.1:{port}", flush=True)
    try:
        while True:
            if stop.exists():
                break
            time.sleep(0.5)
            # Launcher itself does not restart children. The watchdog restarts
            # only the process that died.
            if not any(proc.is_alive() for proc in children.values()):
                break
    except KeyboardInterrupt:
        stop.parent.mkdir(parents=True, exist_ok=True)
        stop.write_text("stop", encoding="utf-8")
    finally:
        stop.parent.mkdir(parents=True, exist_ok=True)
        if not stop.exists():
            stop.write_text("stop", encoding="utf-8")
        deadline = time.time() + 5
        for proc in children.values():
            proc.join(timeout=max(0.1, deadline - time.time()))
        for proc in children.values():
            if proc.is_alive():
                proc.terminate()
    return 0


def restart_role(role: str, day: str, port: int, root: str, feed: str = "") -> int | None:
    """Start one role if its pid is gone. Does not touch the other roles."""
    data = Path(root) if root else None
    pid = read_pid(role, data)
    if pid and process_alive(pid):
        return pid
    stop = (data or data_root()) / "health" / "stop"
    proc = start_role(role, day, port, root, feed, str(stop) if stop.exists() else "")
    return proc.pid


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--day", default="")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--root", default="")
    parser.add_argument("--feed", default="")
    parser.add_argument("--stop-file", default="")
    parser.add_argument("--role", default="", choices=["", "collector", "compute", "ui"])
    args = parser.parse_args(argv)
    day = args.day or _today()
    if args.role:
        if args.role == "collector":
            run_collector(day, args.feed, args.root, args.stop_file)
        elif args.role == "compute":
            run_compute(args.day or day, args.root, args.stop_file)
        else:
            run_ui(day, args.port, args.root, args.stop_file)
        return 0
    return launch(day, args.port, args.root, args.feed, args.stop_file)


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
