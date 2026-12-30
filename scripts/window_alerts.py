"""SQRC看盘自定义报警进程。

只读 8765 的 /data（或 /api/state），不进成交路径，不写行情，不录制。
看盘卡住或本进程退出都不影响 8765。PRODUCTION_WEIGHT 保持 0.0。
没有规则时只看配置文件，不读 /data。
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
    alerts_dir,
    deliver,
    fetch_json,
    load_config,
    load_state,
    pid_alive,
    save_state,
    scan_alerts,
)

POLL_S = 4.0


class InstanceLock:
    """One alert process per data directory."""

    def __init__(self, path: Path):
        self.path = path
        self.fh = None

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(self.path, "a+")
        try:
            if os.name == "nt":
                import msvcrt

                self.fh.seek(0)
                msvcrt.locking(self.fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.fh.close()
            self.fh = None
            return False
        self.fh.seek(0)
        self.fh.truncate()
        self.fh.write(str(os.getpid()))
        self.fh.flush()
        return True

    def release(self) -> None:
        if self.fh is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                self.fh.seek(0)
                msvcrt.locking(self.fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            self.fh.close()
        except OSError:
            pass
        self.fh = None


def parent_alive(pid: int) -> bool:
    if pid <= 0:
        return True
    return pid_alive(pid)


def active_rules(cfg: dict) -> list:
    if not cfg.get("enabled"):
        return []
    return [r for r in (cfg.get("rules") or []) if r.get("enabled", True)]


def poll_once(base: str, root: Path, timeout: float = 2.0) -> list[dict]:
    cfg = load_config(root)
    if not active_rules(cfg):
        return []
    payload = None
    for path in ("/data", "/api/state"):
        try:
            payload = fetch_json(base, path, timeout=timeout)
            break
        except Exception:  # noqa: BLE001
            payload = None
    if not isinstance(payload, dict):
        return []
    state = load_state(root)
    events, new_state = scan_alerts(payload, cfg, state)
    if events or new_state.get("fingerprint") != state.get("fingerprint"):
        save_state(new_state, root)
    for event in events:
        deliver(event, cfg, root=root)
    return events


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("LIVE_WINDOW_ALERTS_BASE", "http://127.0.0.1:8765"))
    ap.add_argument("--interval", type=float, default=float(os.environ.get("LIVE_WINDOW_ALERTS_INTERVAL", str(POLL_S))))
    ap.add_argument("--parent-pid", type=int, default=0)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--root", default="")
    args = ap.parse_args(argv)
    root = Path(args.root) if args.root else ROOT
    if PRODUCTION_WEIGHT != 0.0:
        print("PRODUCTION_WEIGHT changed", flush=True)
        return 2
    lock = InstanceLock(alerts_dir(root) / "alerts.lock")
    if not args.once and not lock.acquire():
        return 0
    interval = float(args.interval)
    if interval < 3.0 and not os.environ.get("LIVE_WINDOW_ALERTS_INTERVAL") and args.interval == POLL_S:
        interval = POLL_S
    # Tests may pass a shorter interval. Production stays between 3 and 5 seconds.
    if args.interval == POLL_S or args.interval >= 3.0:
        interval = min(5.0, max(3.0, interval if interval >= 3.0 else POLL_S))
    else:
        interval = max(0.2, interval)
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
        lock.release()


if __name__ == "__main__":
    raise SystemExit(main())
