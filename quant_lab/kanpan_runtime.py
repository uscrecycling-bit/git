"""Shared runtime for the split SQRC看盘 processes.

Collector, compute and UI are separate processes. This module holds paths,
Windows-safe file locks (msvcrt), heartbeats, RSS, and the memory caps.
Observation only. PRODUCTION_WEIGHT stays 0.0. Not investment advice.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0

# Whole system target <= 2 GB. Caps are per process.
MEMORY_CAP_MB = {
    "collector": 700.0,
    "compute": 700.0,
    "ui": 400.0,
}
SYSTEM_MEMORY_CAP_MB = 2048.0

ROLES = ("collector", "compute", "ui")
HEARTBEAT_STALE_S = 3.0
QUOTE_RING_PER_SYMBOL = 64
QUOTE_RING_SYMBOLS = 2500
COLLECTOR_QUEUE_MAX = 20_000
COMPUTE_BACKLOG_SHED = 2_000
SNAPSHOT_PAGE = 300


def data_root(root: Path | None = None) -> Path:
    env = os.environ.get("SQRC_KANPAN_DATA", "").strip()
    if env:
        return Path(env)
    base = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    return base / "data" / "live_window"


def health_dir(root: Path | None = None) -> Path:
    return data_root(root) / "health"


def spool_path(day: str, root: Path | None = None) -> Path:
    return data_root(root) / "spool" / str(day)[:10] / "events.jsonl"


def store_path(day: str, root: Path | None = None) -> Path:
    return data_root(root) / "index" / f"{str(day)[:10]}.sqlite"


def snapshot_path(root: Path | None = None) -> Path:
    return data_root(root) / "compute" / "snapshot.json"


def pid_path(role: str, root: Path | None = None) -> Path:
    return health_dir(root) / f"{role}.pid"


def rss_mb() -> float | None:
    """Resident set in MB. None means the measurement failed, not a zero-byte process."""
    try:
        import psutil
        rss = float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)
        if rss > 0:
            return rss
    except Exception:
        pass
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            handle = kernel32.GetCurrentProcess()
            if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return None
            rss = float(counters.WorkingSetSize) / (1024.0 * 1024.0)
            return rss if rss > 0 else None
        except Exception:
            return None
    try:
        with open("/proc/self/statm", encoding="utf-8") as fh:
            pages = int(fh.read().split()[1])
        rss = pages * (os.sysconf("SC_PAGE_SIZE") / (1024.0 * 1024.0))
        return rss if rss > 0 else None
    except Exception:
        return None


def lock_file(fh) -> None:
    """Exclusive lock. Windows uses msvcrt; POSIX uses fcntl."""
    if os.name == "nt":
        import msvcrt

        fh.seek(0)
        if fh.read(1) == b"":
            fh.write(b"0")
            fh.flush()
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
        return
    import fcntl

    fcntl.flock(fh.fileno(), fcntl.LOCK_EX)


def unlock_file(fh) -> None:
    if os.name == "nt":
        import msvcrt

        fh.seek(0)
        try:
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        return
    import fcntl

    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


class FileLock:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.fh = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(self.path, "a+b")
        lock_file(self.fh)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.fh is not None:
            unlock_file(self.fh)
            self.fh.close()
            self.fh = None
        return False


def atomic_write_json(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    last_error = None
    for attempt in range(8):
        try:
            tmp.replace(path)
            return
        except PermissionError as exc:
            last_error = exc
            time.sleep(0.02 * (attempt + 1))
    if last_error is not None:
        raise last_error


def write_heartbeat(role: str, extra: dict | None = None, root: Path | None = None) -> dict:
    measured = rss_mb()
    payload = {
        "role": role,
        "pid": os.getpid(),
        "ts": time.time(),
        "rss_mb": None if measured is None else round(measured, 2),
        "memory_cap_mb": MEMORY_CAP_MB.get(role),
        "production_weight": PRODUCTION_WEIGHT,
    }
    if extra:
        payload.update(extra)
    atomic_write_json(health_dir(root) / f"{role}.json", payload)
    pid_path(role, root).write_text(str(os.getpid()), encoding="utf-8")
    return payload


def read_heartbeat(role: str, root: Path | None = None) -> dict | None:
    path = health_dir(root) / f"{role}.json"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return doc if isinstance(doc, dict) else None


def heartbeat_age_s(role: str, root: Path | None = None, now: float | None = None) -> float | None:
    doc = read_heartbeat(role, root)
    if not doc:
        return None
    try:
        ts = float(doc.get("ts") or 0)
    except (TypeError, ValueError):
        return None
    if ts <= 0:
        return None
    return (time.time() if now is None else float(now)) - ts


def process_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes

            handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
            if not handle:
                # Access denied means the process exists but this user cannot query it.
                return int(ctypes.windll.kernel32.GetLastError()) == 5
            code = ctypes.c_ulong()
            ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
            ctypes.windll.kernel32.CloseHandle(handle)
            return bool(ok) and int(code.value) == 259
        except Exception:
            return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def read_pid(role: str, root: Path | None = None) -> int | None:
    try:
        return int(pid_path(role, root).read_text(encoding="utf-8").strip())
    except Exception:
        doc = read_heartbeat(role, root) or {}
        try:
            return int(doc.get("pid") or 0) or None
        except (TypeError, ValueError):
            return None


def append_jsonl(path: Path, rows: list[dict], *, sync: bool = False) -> int:
    """Append-only. Never truncates or rewrites an existing shard.

    Hot-path callers batch rows and leave fsync off. A crash can lose only the
    unflushed batch; the next start rebuilds from the shard that did land.
    """
    if not rows:
        return 0
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_suffix(path.suffix + ".lock")
    blob = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows)
    with FileLock(lock):
        with path.open("a", encoding="utf-8") as fh:
            fh.write(blob)
            fh.flush()
            if sync:
                os.fsync(fh.fileno())
    return len(rows)


def tree_path(root: Path | None = None) -> Path:
    return health_dir(root) / "tree.json"


def write_tree(pids: dict, root: Path | None = None) -> None:
    atomic_write_json(tree_path(root), {"pids": {str(k): int(v) for k, v in pids.items()}, "ts": time.time()})


def read_tree(root: Path | None = None) -> dict:
    try:
        doc = json.loads(tree_path(root).read_text(encoding="utf-8"))
    except Exception:
        return {}
    return doc if isinstance(doc, dict) else {}


def stop_path(root: Path | None = None) -> Path:
    return health_dir(root) / "stop"


def request_stop(root: Path | None = None) -> Path:
    path = stop_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("stop", encoding="utf-8")
    return path


def halt_tree(root: Path | None = None, *, wait_s: float = 4.0) -> list[int]:
    """Ask every role to stop, then kill any pid that is still alive."""
    request_stop(root)
    deadline = time.time() + max(0.2, float(wait_s))
    while time.time() < deadline:
        alive = [pid for pid in _tree_pids(root) if process_alive(pid)]
        if not alive:
            return []
        time.sleep(0.1)
    killed = []
    for pid in _tree_pids(root):
        if not process_alive(pid):
            continue
        try:
            if os.name == "nt":
                import ctypes
                handle = ctypes.windll.kernel32.OpenProcess(0x0001, False, int(pid))
                if handle:
                    ctypes.windll.kernel32.TerminateProcess(handle, 1)
                    ctypes.windll.kernel32.CloseHandle(handle)
            else:
                os.kill(pid, 15)
            killed.append(pid)
        except Exception:
            pass
    return killed


def _tree_pids(root: Path | None = None) -> list[int]:
    found = []
    doc = read_tree(root)
    pids = doc.get("pids") if isinstance(doc.get("pids"), dict) else {}
    for value in list(pids.values()) + [read_pid(role, root) for role in ROLES]:
        try:
            pid = int(value or 0)
        except (TypeError, ValueError):
            continue
        if pid > 0 and pid not in found:
            found.append(pid)
    return found


def python_exe() -> str:
    return sys.executable


def watch_parent() -> None:
    """Exit when the launcher that started this role is gone.

    SIGKILL cannot run the launcher cleanup, so each child watches the parent.
    """
    raw = os.environ.get("SQRC_KANPAN_PARENT_PID", "").strip()
    try:
        parent = int(raw)
    except ValueError:
        return
    if parent <= 0:
        return

    def loop():
        while True:
            if not process_alive(parent):
                try:
                    folder = health_dir()
                    folder.mkdir(parents=True, exist_ok=True)
                    with (folder / "parent-exit.log").open("a", encoding="utf-8") as fh:
                        fh.write(f"{time.time()} parent {parent} gone pid {os.getpid()}\n")
                except Exception:
                    pass
                os._exit(0)
            time.sleep(0.2)

    thread = __import__("threading").Thread(target=loop, name="kanpan-parent", daemon=True)
    thread.start()


def create_kill_job():
    """Windows job that kills assigned children when the launcher handle closes."""
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.windll.kernel32
    handle = kernel32.CreateJobObjectW(None, None)
    if not handle:
        return None

    class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [(name, ctypes.c_uint64) for name in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
        )]

    class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    kernel32.SetInformationJobObject(handle, 9, ctypes.byref(info), ctypes.sizeof(info))
    return handle


def assign_to_job(job, pid: int) -> None:
    if not job or os.name != "nt":
        return
    import ctypes
    kernel32 = ctypes.windll.kernel32
    proc = kernel32.OpenProcess(0x1F0FFF, False, int(pid))
    if proc:
        kernel32.AssignProcessToJobObject(job, proc)
        kernel32.CloseHandle(proc)
