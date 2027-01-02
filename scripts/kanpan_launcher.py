"""Start collector, compute and UI as separate processes.

Same port 8765 and the same page. Windows uses multiprocessing spawn.
Observation only. PRODUCTION_WEIGHT stays 0.0. Does not start crypto.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab.kanpan_collector import run_collector
from quant_lab.kanpan_compute import run_compute
from quant_lab.kanpan_runtime import assign_to_job, create_kill_job, data_root, process_alive, read_pid, write_tree
from quant_lab.kanpan_ui import run_ui
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0
ET = ZoneInfo("America/New_York")


def _today() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d")


def _note_child_exit(role: str, code: int | None, root: str) -> None:
    folder = data_root(Path(root) if root else None) / "health"
    folder.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {role} exited code={code}\n"
    with (folder / "launcher.log").open("a", encoding="utf-8") as fh:
        fh.write(line)


def start_role(role: str, day: str, port: int, root: str, feed: str, stop_file: str):
    """Start one role with a command line the updater can find.

    multiprocessing.spawn hides the role behind `-c from multiprocessing...`.
    A normal subprocess keeps `kanpan-role=<role>` on the command line.
    """
    module = {
        "collector": "quant_lab.kanpan_collector",
        "compute": "quant_lab.kanpan_compute",
        "ui": "quant_lab.kanpan_ui",
    }.get(role)
    if not module:
        raise ValueError(role)
    cmd = [sys.executable, "-m", module, "--day", day, "--kanpan-role", role, "--kanpan-app", str(ROOT), "--root", root or "", "--stop-file", stop_file or ""]
    if role == "collector":
        cmd += ["--feed", feed or ""]
    if role == "ui":
        cmd += ["--port", str(port)]
    flags = 0
    if os.name == "nt":
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    env = os.environ.copy()
    env["SQRC_KANPAN_PARENT_PID"] = str(os.getpid())
    log_dir = data_root(Path(root) if root else None) / "health"
    log_dir.mkdir(parents=True, exist_ok=True)
    log = open(log_dir / f"{role}.log", "a", encoding="utf-8")
    kwargs = {"cwd": str(ROOT), "env": env, "creationflags": flags, "stdout": log, "stderr": log}
    if os.name != "nt":
        kwargs["start_new_session"] = True
    proc = subprocess.Popen(cmd, **kwargs)
    proc._kanpan_log = log
    return proc


def launch(day: str, port: int, root: str, feed: str, stop_file: str) -> int:
    os.environ.setdefault("CRYPTO_RECORDER", "0")
    if root:
        os.environ["SQRC_KANPAN_DATA"] = root
    data_root().mkdir(parents=True, exist_ok=True)
    stop = Path(stop_file) if stop_file else data_root() / "health" / "stop"
    if stop.exists():
        stop.unlink()
    job = create_kill_job()
    restarts: dict[str, int] = {}
    children = {
        "collector": start_role("collector", day, port, root, feed, str(stop)),
        "compute": start_role("compute", day, port, root, feed, str(stop)),
        "ui": start_role("ui", day, port, root, feed, str(stop)),
    }
    for proc in children.values():
        assign_to_job(job, proc.pid)
    write_tree({"launcher": os.getpid(), **{role: proc.pid for role, proc in children.items()}}, data_root())
    print(f"窗口地址 http://127.0.0.1:{port}", flush=True)
    try:
        while True:
            if stop.exists():
                break
            time.sleep(0.5)
            for role, proc in list(children.items()):
                if proc.poll() is None:
                    continue
                delay = min(8.0, 0.5 * (2 ** min(restarts.get(role, 0), 4)))
                restarts[role] = restarts.get(role, 0) + 1
                _note_child_exit(role, proc.returncode, root)
                time.sleep(delay)
                children[role] = start_role(role, day, port, root, feed, str(stop))
                assign_to_job(job, children[role].pid)
            write_tree({"launcher": os.getpid(), **{name: proc.pid for name, proc in children.items()}}, data_root())
            if not any(proc.poll() is None for proc in children.values()):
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
            try:
                proc.wait(timeout=max(0.1, deadline - time.time()))
            except Exception:
                pass
        for proc in children.values():
            if proc.poll() is None:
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
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args(argv)
    day = args.day or _today()
    if args.demo and not args.feed:
        feed = data_root() / "demo-feed.jsonl"
        write_demo_feed(feed, day)
        args.feed = str(feed)
        os.environ["SQRC_KANPAN_DEMO"] = "1"
    if args.role:
        if args.role == "collector":
            run_collector(day, args.feed, args.root, args.stop_file)
        elif args.role == "compute":
            run_compute(args.day or day, args.root, args.stop_file)
        else:
            run_ui(day, args.port, args.root, args.stop_file)
        return 0
    return launch(day, args.port, args.root, args.feed, args.stop_file)


def write_demo_feed(path: Path, day: str) -> None:
    """Small split-mode demo feed. No Alpaca request."""
    path.parent.mkdir(parents=True, exist_ok=True)
    base = 1_767_000_000_000_000_000
    lines = []
    for i in range(6):
        symbol = "SPY261231C00600000"
        ts = base + i * 1_000_000_000
        lines.append({"kind": "quote", "symbol": symbol, "bid": 4.8, "ask": 5.0, "quote_ts": ts})
        lines.append({
            "kind": "trade", "symbol": symbol, "underlying": "SPY", "price": 5.0, "size": 4000,
            "premium": 2_000_000, "time": ts + 200_000_000, "trade_id": f"demo-opt-{i}",
            "right": "C", "multi": False,
        })
        lines.append({
            "kind": "dark", "symbol": "SPY", "ticker": "SPY", "price": 500.35, "size": 4000,
            "money": 2_001_400, "bid": 500.0, "ask": 500.4, "quote_ts": ts, "time": ts + 100_000_000,
            "ns": ts + 100_000_000, "trade_id": f"demo-dark-{i}",
        })
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in lines), encoding="utf-8")


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
