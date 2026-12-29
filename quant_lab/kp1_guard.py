"""KP1 OPRA exclusivity guard. Observation only. PRODUCTION_WEIGHT stays 0.0.

The account has one OPRA realtime connection. KP1 must not open it while the
old 看盘 recorder (scripts/live_window.py on port 8765) is running.
"""
from __future__ import annotations

import os
import socket
from pathlib import Path

from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0

OLD_WINDOW_PORT = 8765
LOCK_NAME = "kp1_opra.lock"


def _port_open(port: int, host: str = "127.0.0.1") -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(0.2)
    try:
        return sock.connect_ex((host, int(port))) == 0
    except OSError:
        return False
    finally:
        sock.close()


def _live_window_running() -> bool:
    proc = Path("/proc")
    if not proc.is_dir():
        return False
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmd = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "ignore")
        except Exception:
            continue
        if "live_window.py" in cmd:
            return True
    return False


def old_recorder_holds_opra(root: str | Path | None = None) -> str | None:
    """Return a reason if the old recorder still holds the single OPRA connection."""
    if _port_open(OLD_WINDOW_PORT):
        return "old_window_port_8765"
    if _live_window_running():
        return "live_window_process"
    if root is not None:
        lock = Path(root) / LOCK_NAME
        if lock.is_file():
            try:
                pid = int(lock.read_text(encoding="utf-8").strip().split()[0])
            except Exception:
                return "kp1_lock_unreadable"
            if pid != os.getpid() and Path(f"/proc/{pid}").exists():
                return "kp1_lock_held"
    return None


def acquire_opra_lock(root: str | Path) -> Path:
    reason = old_recorder_holds_opra(root)
    if reason:
        raise RuntimeError(f"KP1 refuses OPRA connection: {reason}")
    path = Path(root) / LOCK_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{os.getpid()}\n", encoding="utf-8")
    return path


def release_opra_lock(root: str | Path) -> None:
    path = Path(root) / LOCK_NAME
    try:
        if path.is_file() and path.read_text(encoding="utf-8").strip().startswith(str(os.getpid())):
            path.unlink()
    except Exception:
        pass
