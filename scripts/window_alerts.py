"""Separate-process SQRC看盘 alerts. Polls local /data; never talks to Alpaca.

  python scripts/window_alerts.py --port 8765
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402
from quant_lab.window_alerts import (  # noqa: E402
    AlertEngine,
    config_path,
    load_config,
    post_discord,
)
from quant_lab.window_status import default_data_root  # noqa: E402

assert PRODUCTION_WEIGHT == 0.0


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes
            handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
            if handle:
                ctypes.windll.kernel32.CloseHandle(handle)
                return True
            return False
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def fetch_json(url: str, timeout: float = 3.0) -> dict | None:
    req = urllib.request.Request(url, headers={"Host": url.split("/")[2]})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode() or "{}")
    except Exception:
        return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--interval", type=float, default=4.0)
    p.add_argument("--once", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--data-root", default="")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_root = Path(args.data_root) if args.data_root else default_data_root(ROOT)
    engine = AlertEngine()
    lock_path = data_root / "alerts.lock"
    data_root.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
    except FileExistsError:
        try:
            old = int(lock_path.read_text(encoding="utf-8").strip() or "0")
        except Exception:
            old = 0
        alive = _pid_alive(old)
        if alive:
            return 0
        try:
            lock_path.unlink()
        except OSError:
            return 0
        return main(argv)

    try:
        while True:
            cfg = load_config(config_path(data_root))
            payload = fetch_json(f"http://127.0.0.1:{args.port}/data") or {}
            live = not bool(payload.get("history_day") or payload.get("replay"))
            hits = engine.evaluate(payload, cfg, live=live)
            toast_path = data_root / "alerts-recent.json"
            toast_path.write_text(json.dumps({"toasts": engine.recent()}, ensure_ascii=False), encoding="utf-8")
            if hits and cfg.get("discord", True):
                for hit in hits:
                    if not engine.allow_push():
                        break
                    post_discord(hit["title"] + " · 只观察，不构成投资建议", dry_run=args.dry_run)
            if args.once:
                return 0
            time.sleep(max(2.0, float(args.interval)))
    finally:
        try:
            lock_path.unlink()
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
