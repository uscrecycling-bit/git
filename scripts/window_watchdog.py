"""SQRC看盘 watchdog: content freshness, not just HTTP port 8765.

409/429 explain stale market data only. A stale page, empty book, or dead
port still restarts after startup grace. Grace resets after every restart,
with exponential backoff. If graceful stop fails, do not launch a second
process. Restart never starts the crypto recorder.

Observation only. PRODUCTION_WEIGHT stays 0.0. Not investment advice.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402
from quant_lab.stream_health import sanitize_error  # noqa: E402

assert PRODUCTION_WEIGHT == 0.0

ET = ZoneInfo("America/New_York")
DISCORD_CHANNEL_ID = "1578609842476552385"
DEFAULT_PORT = 8765
PAGE_STALE_S = 20.0
UPDATE_STALE_MS = 30_000
STARTUP_GRACE_S = 180.0
ALERT_GAP_S = 600.0
RATE_LIMIT_RECENT_S = 120.0
RESTART_BACKOFF_MIN_S = 15.0
RESTART_BACKOFF_MAX_S = 300.0

NYSE_HOLIDAYS = frozenset({
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25",
    "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31",
    "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
})
def _early_closes() -> frozenset[str]:
    """NYSE 13:00 ET early closes. Prefer the exchange calendar when installed."""
    fallback = frozenset({"2026-11-27", "2026-12-24", "2027-11-26"})
    try:
        import pandas_market_calendars as mcal
        cal = mcal.get_calendar("NYSE")
        sched = cal.schedule(start_date="2026-01-01", end_date="2027-12-31")
        found = set()
        for idx, row in sched.iterrows():
            close = row["market_close"]
            local = close.tz_convert("America/New_York") if getattr(close, "tzinfo", None) else close
            if int(local.hour) < 16:
                found.add(str(idx.date()))
        return frozenset(found) or fallback
    except Exception:
        return fallback


NYSE_EARLY_CLOSE = _early_closes()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--once", action="store_true")
    p.add_argument("--interval", type=float, default=15.0)
    p.add_argument("--home", default=os.environ.get("SQRC_HOME") or str(Path.home() / "sqrc"))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--now", default="", help="ISO time for tests")
    return p.parse_args(argv)


def parse_now(raw: str = "") -> datetime:
    if raw:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=ET)
        return dt.astimezone(ET)
    return datetime.now(ET)


def market_hours(now: datetime) -> bool:
    day = now.date().isoformat()
    if now.weekday() >= 5 or day in NYSE_HOLIDAYS:
        return False
    hm = now.hour * 60 + now.minute
    close_hm = (13 * 60) if day in NYSE_EARLY_CLOSE else (16 * 60 + 15)
    return (9 * 60 + 30) <= hm <= close_hm


def fetch_json(url: str, timeout: float = 3.0) -> tuple[int | None, dict | None, str]:
    req = urllib.request.Request(url, headers={"Host": url.split("/")[2]})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
            return resp.status, json.loads(body.decode() or "{}"), ""
    except urllib.error.HTTPError as exc:
        return exc.code, None, f"HTTP {exc.code}"
    except Exception as exc:  # noqa: BLE001
        return None, None, type(exc).__name__


def _blob(health: dict) -> str:
    parts = [str(health.get("feed_status") or ""), str(health.get("last_error") or "")]
    streams = health.get("streams") or {}
    if isinstance(streams, dict):
        for row in streams.values():
            if isinstance(row, dict):
                parts.append(str(row.get("last_error") or ""))
    budget = health.get("rate_budget") or {}
    if isinstance(budget, dict):
        parts.append(str(budget.get("last_error") or ""))
    return " ".join(parts).lower()


def option_day_of(health: dict) -> str:
    return str(health.get("option_day") or health.get("opt_day") or "")[:10]


def rate_limited_now(health: dict, *, now_s: float | None = None) -> bool:
    if health.get("rate_limited"):
        return True
    budget = health.get("rate_budget") or {}
    try:
        last = float(budget.get("last_429_at") or 0)
    except (TypeError, ValueError):
        last = 0.0
    stamp = time.time() if now_s is None else float(now_s)
    return last > 0 and (stamp - last) <= RATE_LIMIT_RECENT_S


def classify(health: dict | None, *, port_ok: bool, now: datetime, started_at: float, clock=time.time) -> dict:
    """Return status: ok / entitlement / rate_limit / frozen / down / empty_book / starting."""
    warmed = (clock() - started_at) >= STARTUP_GRACE_S
    if not port_ok or not isinstance(health, dict):
        if not warmed:
            return {"status": "starting", "reason": "window still starting", "restart": False}
        return {"status": "down", "reason": "port or health unreachable", "restart": True}
    text = _blob(health)
    entitlement = bool(
        health.get("opra_entitlement")
        or "409" in text
        or "insufficient subscription" in text
        or "opra_error_409" in text
    )
    rate_limited = rate_limited_now(health, now_s=clock())
    page_age = health.get("page_age_s")
    option_rows = health.get("option_rows")
    if option_rows is None:
        option_rows = health.get("option_count")
    try:
        option_rows_n = int(option_rows or 0)
    except (TypeError, ValueError):
        option_rows_n = 0
    index_ok = health.get("option_index_ok")
    live = bool(health.get("option_live") or market_hours(now))
    age_ms = None
    streams = health.get("streams") or {}
    trades = streams.get("opra_trades") if isinstance(streams, dict) else None
    if isinstance(trades, dict):
        age_ms = trades.get("age_ms")
    stale_page = page_age is not None and float(page_age) >= PAGE_STALE_S
    stale_feed = live and age_ms is not None and int(age_ms) >= UPDATE_STALE_MS
    # Page freeze is independent of OPRA entitlement.
    if warmed and stale_page:
        return {"status": "frozen", "reason": "page stopped updating", "restart": True}
    if live and warmed and index_ok is False:
        return {
            "status": "empty_book",
            "reason": "option day index failed to load; options list empty",
            "restart": True,
        }
    day = option_day_of(health)
    free_or_entitled = entitlement or bool((health.get("alpaca_tier") or {}).get("free_tier"))
    if live and warmed and option_rows_n <= 0 and day:
        if stale_page:
            return {
                "status": "empty_book",
                "reason": "market hours with no options rows and a stale page",
                "restart": True,
            }
        if stale_feed and not free_or_entitled:
            return {
                "status": "empty_book",
                "reason": "market hours with no options rows and stale updates",
                "restart": True,
            }
    if rate_limited and not stale_page:
        return {
            "status": "rate_limit",
            "reason": "Alpaca HTTP 429 / rate limit; not a frozen process",
            "restart": False,
        }
    if free_or_entitled and not stale_page and (stale_feed or option_rows_n <= 0):
        return {
            "status": "entitlement",
            "reason": "free-tier or OPRA entitlement: data may be delayed; page is alive",
            "restart": False,
        }
    if entitlement and (stale_feed or not warmed):
        return {
            "status": "entitlement",
            "reason": "OPRA/data source entitlement or subscription problem (409)",
            "restart": False,
        }
    if warmed and stale_feed and not entitlement and not rate_limited and not free_or_entitled:
        return {"status": "frozen", "reason": "feed stopped updating", "restart": True}
    return {"status": "ok", "reason": "", "restart": False}


def find_window_pid(port: int) -> int | None:
    try:
        import psutil  # type: ignore
    except Exception:
        psutil = None
    if psutil is not None:
        for proc in psutil.process_iter(["pid", "cmdline"]):
            cmd = " ".join(proc.info.get("cmdline") or [])
            if "live_window.py" in cmd and (f"--port {port}" in cmd or f"--port={port}" in cmd or port == 8765):
                return int(proc.info["pid"])
    if os.name == "nt":
        return None
    try:
        out = subprocess.check_output(["ps", "-eo", "pid,args"], text=True, timeout=5)
    except Exception:
        return None
    for line in out.splitlines():
        if "live_window.py" in line:
            try:
                return int(line.split()[0])
            except (TypeError, ValueError):
                continue
    return None


def py_spy_dump(pid: int | None, log_path: Path) -> str:
    if not pid:
        return "py-spy skipped: no pid"
    try:
        got = subprocess.run(
            ["py-spy", "dump", "--pid", str(pid)],
            capture_output=True,
            text=True,
            timeout=8,
        )
        text = (got.stdout or "") + (got.stderr or "")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(text[-20000:], encoding="utf-8")
        if got.returncode != 0:
            return f"py-spy attach failed: exit {got.returncode}"
        return "py-spy dump saved"
    except Exception as exc:  # noqa: BLE001
        return f"py-spy attach failed: {type(exc).__name__}"


def graceful_stop(port: int, timeout: float = 12.0) -> bool:
    url = f"http://127.0.0.1:{port}/api/shutdown"
    req = urllib.request.Request(url, data=b"{}", method="POST", headers={"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=3).read()
    except Exception:
        pass
    deadline = time.time() + timeout
    while time.time() < deadline:
        status, _, err = fetch_json(f"http://127.0.0.1:{port}/api/stream_health", timeout=3.0)
        # A slow health reply is not proof the process exited. Only a refused
        # connection means the window is gone.
        if status is None and err in {"ConnectionRefusedError", "URLError"}:
            return True
        if status is None:
            continue
        time.sleep(0.3)
    return False


def webhook_channel_id(url: str) -> str:
    req = urllib.request.Request(url, method="GET", headers={"User-Agent": "sqrc-window-watchdog"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        payload = json.loads(resp.read().decode())
    return str(payload.get("channel_id") or "")


def post_discord(content: str, *, dry_run: bool = False) -> str:
    url = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
    if dry_run or not url:
        return "discord skipped"
    try:
        channel = webhook_channel_id(url)
    except Exception as exc:  # noqa: BLE001
        return f"discord channel check failed: {type(exc).__name__}"
    if channel != DISCORD_CHANNEL_ID:
        return "discord refused: webhook is not the SQRC alert channel"
    body = json.dumps({
        "content": content[:1900],
        "username": "SQRC看盘看门狗",
        "allowed_mentions": {"parse": []},
    }).encode()
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={"Content-Type": "application/json", "User-Agent": "sqrc-window-watchdog"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        resp.read()
    return "discord sent"


def split_health_root(home: Path) -> Path:
    env = os.environ.get("SQRC_KANPAN_DATA", "").strip()
    if env:
        return Path(env)
    installed = home / "window" / "data" / "live_window"
    if (installed / "health").is_dir():
        return installed
    return ROOT / "data" / "live_window"


def dead_roles(home: Path, *, now: float | None = None) -> list[str]:
    """Roles whose process is gone. A slow heartbeat alone does not kill a process."""
    from quant_lab.kanpan_runtime import ROLES, process_alive, read_pid

    root = split_health_root(home)
    health = root / "health"
    if not health.is_dir():
        return []
    dead = []
    for role in ROLES:
        pid = read_pid(role, root)
        if pid and not process_alive(pid):
            dead.append(role)
        elif pid is None and (health / f"{role}.json").is_file():
            dead.append(role)
    return dead


def _window_python(home: Path) -> Path:
    pythonw = home / "window-venv" / "Scripts" / "pythonw.exe"
    if pythonw.is_file():
        return pythonw
    py = home / "window-venv" / "Scripts" / "python.exe"
    if py.is_file():
        return py
    return Path(sys.executable)


def _load_window_keys(home: Path, env: dict) -> None:
    """Load APCA_* the same way SQRCWindow does. Never log the values."""
    if env.get("APCA_API_KEY_ID") and env.get("APCA_API_SECRET_KEY"):
        return
    key_file = home / "window-keys.xml"
    if os.name != "nt" or not key_file.is_file():
        return
    script = (
        "$keys = Import-Clixml -Path $env:SQRC_KEY_FILE; "
        "foreach ($k in $keys.Keys) { "
        "if (-not [string]::IsNullOrEmpty([string]$keys[$k])) { "
        "$plain = [Net.NetworkCredential]::new('', $keys[$k]).Password; "
        "Write-Output ($k + '=' + $plain) } }"
    )
    try:
        got = subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command", script],
            capture_output=True, text=True, timeout=20,
            env={**os.environ, "SQRC_KEY_FILE": str(key_file)},
        )
    except Exception:
        return
    for line in (got.stdout or "").splitlines():
        if "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.strip()
        if name and name not in env:
            env[name] = value.strip()


def restart_role(home: Path, port: int, role: str) -> str:
    """Restart only the named process. Never starts crypto. Never restarts the other roles."""
    py = _window_python(home)
    script = home / "window" / "scripts" / "live_window.py"
    if not script.is_file():
        script = ROOT / "scripts" / "live_window.py"
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("LIVE_WINDOW_KEEP", "1")
    env["CRYPTO_RECORDER"] = "0"
    env.setdefault("SQRC_ALPACA_TIER", "free")
    env.setdefault("SQRC_RATE_BUDGET_PATH", str(home / "logs" / "alpaca-rate-budget.json"))
    _load_window_keys(home, env)
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    subprocess.Popen(
        [str(py), str(script), "--role", role, "--port", str(port)],
        cwd=str(script.parents[1]),
        env=env,
        creationflags=flags,
    )
    return f"restart requested role={role}"


def restart_window(home: Path, port: int) -> str:
    """Restart through the normal launcher so keys and free-tier env are loaded. Never starts crypto."""
    app = home / "window"
    env_note = "CRYPTO_RECORDER=0"
    if os.name == "nt":
        try:
            started = subprocess.run(
                ["powershell.exe", "-NoProfile", "-Command", "Start-Service -Name SQRCWindow -ErrorAction Stop"],
                capture_output=True, timeout=30,
            )
            if started.returncode == 0:
                return "restart requested via SQRCWindow service"
        except Exception:
            pass
    launcher = app / "windows" / "winsw-window.ps1"
    if os.name == "nt" and launcher.is_file():
        subprocess.Popen(
            ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(launcher), "-Home2", str(home)],
            env={**os.environ, "CRYPTO_RECORDER": "0", "SQRC_ALPACA_TIER": os.environ.get("SQRC_ALPACA_TIER") or "free"},
        )
        return "restart requested via winsw-window.ps1"
    py = home / "window-venv" / "Scripts" / "python.exe"
    if not py.is_file():
        py = Path(sys.executable)
    script = app / "scripts" / "live_window.py"
    if not script.is_file():
        script = ROOT / "scripts" / "live_window.py"
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("LIVE_WINDOW_KEEP", "1")
    env.setdefault("APCA_REST_PER_MIN", "180")
    env["CRYPTO_RECORDER"] = "0"
    env.setdefault("SQRC_ALPACA_TIER", "free")
    if env.get("APCA_MIN_INTERVAL") in (None, "", "0.05"):
        env["APCA_MIN_INTERVAL"] = "0.34"
    subprocess.Popen(
        [str(py), str(script), "--port", str(port)],
        cwd=str(script.parents[1]),
        env=env,
    )
    return "restart requested " + env_note


def restart_backoff_s(consecutive: int) -> float:
    n = max(1, int(consecutive))
    return min(RESTART_BACKOFF_MAX_S, RESTART_BACKOFF_MIN_S * (2 ** (n - 1)))


class WatchState:
    def __init__(self, started_at: float | None = None, path: Path | None = None):
        self.path = path
        self.window_started_at = time.time() if started_at is None else float(started_at)
        self.consecutive_restarts = 0
        self.next_restart_at = 0.0
        self.last_alert: dict[str, float] = {}
        self.role_restarts: list[float] = []
        if path is not None:
            self.load()

    def load(self) -> None:
        if self.path is None or not self.path.is_file():
            return
        try:
            doc = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return
        self.window_started_at = float(doc.get("window_started_at") or self.window_started_at)
        self.consecutive_restarts = int(doc.get("consecutive_restarts") or 0)
        self.next_restart_at = float(doc.get("next_restart_at") or 0)
        alerts = doc.get("last_alert") or {}
        if isinstance(alerts, dict):
            self.last_alert = {str(k): float(v) for k, v in alerts.items()}
        restarts = doc.get("role_restarts") or []
        if isinstance(restarts, list):
            self.role_restarts = [float(v) for v in restarts]

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({
            "window_started_at": self.window_started_at,
            "consecutive_restarts": self.consecutive_restarts,
            "next_restart_at": self.next_restart_at,
            "last_alert": self.last_alert,
            "role_restarts": list(getattr(self, "role_restarts", []) or []),
        }), encoding="utf-8")
        tmp.replace(self.path)


def check_once(args, state: WatchState) -> dict:
    now = parse_now(args.now)
    status, health, err = fetch_json(f"http://127.0.0.1:{args.port}/api/stream_health")
    port_ok = status == 200 and isinstance(health, dict)
    verdict = classify(health, port_ok=port_ok, now=now, started_at=state.window_started_at)
    verdict["health_error"] = sanitize_error(err)
    verdict["port"] = args.port
    verdict["production_weight"] = PRODUCTION_WEIGHT
    home = Path(args.home)
    log_dir = home / "logs"
    missing = dead_roles(home)
    verdict["dead_roles"] = missing
    root = split_health_root(home)
    stop_file = root / "health" / "stop"
    update_lock = home / "logs" / "window-update.lock"
    started = float(getattr(state, "window_started_at", 0) or 0)
    in_grace = started > 0 and (time.time() - started) < 20
    if missing and (stop_file.exists() or update_lock.exists() or in_grace):
        verdict["restart"] = False
        verdict["reason"] = "role restart held: stop, update lock, or startup grace"
        return verdict
    if missing and not args.dry_run:
        # Restart only the process that died. Collector death is restarted only
        # when the process is gone; a stall is logged and not killed.
        recent = [ts for ts in list(getattr(state, "role_restarts", []) or []) if time.time() - float(ts) < 3600]
        if len(recent) >= 3:
            verdict["restart"] = False
            verdict["discord"] = post_discord(
                f"SQRC看盘 {args.port} role restart limit: " + ",".join(missing),
                dry_run=args.dry_run,
            )
            verdict["reason"] = "role restart limit 3 per hour"
            return verdict
        verdict["role_restarts"] = [restart_role(home, args.port, role) for role in missing]
        verdict["restart"] = "roles"
        recent.append(time.time())
        state.role_restarts = recent
        state.save()
        return verdict
    if missing:
        verdict["restart"] = False
        verdict["status"] = "down"
        verdict["reason"] = "dead roles: " + ",".join(missing)
        return verdict
    if verdict["status"] not in {"ok", "starting"}:
        key = verdict["status"]
        due = time.time() - float(state.last_alert.get(key) or 0) >= ALERT_GAP_S
        msg = f"SQRC看盘 {args.port} {verdict['status']}: {verdict['reason']}"
        if due:
            verdict["discord"] = post_discord(msg, dry_run=args.dry_run)
            state.last_alert[key] = time.time()
        if verdict.get("restart") and not args.dry_run:
            if time.time() < state.next_restart_at:
                verdict["restart"] = "backoff"
                verdict["restart_wait_s"] = round(state.next_restart_at - time.time(), 1)
                return verdict
            pid = find_window_pid(args.port)
            verdict["py_spy"] = py_spy_dump(pid, log_dir / "window-watchdog-pyspy.txt")
            stopped = graceful_stop(args.port)
            verdict["graceful_stop"] = stopped
            if not stopped:
                state.consecutive_restarts += 1
                state.next_restart_at = time.time() + restart_backoff_s(state.consecutive_restarts)
                state.save()
                verdict["restart"] = "skipped: graceful stop failed; not launching a second process"
                verdict["restart_wait_s"] = round(state.next_restart_at - time.time(), 1)
                return verdict
            verdict["restart"] = restart_window(home, args.port)
            state.consecutive_restarts += 1
            state.window_started_at = time.time()
            state.next_restart_at = time.time() + restart_backoff_s(state.consecutive_restarts)
            state.save()
    elif verdict["status"] == "ok":
        state.consecutive_restarts = 0
        state.save()
    else:
        state.save()
    return verdict


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    state = WatchState(path=Path(args.home) / "logs" / "window-watchdog-state.json")
    while True:
        verdict = check_once(args, state)
        print(json.dumps(verdict, ensure_ascii=False), flush=True)
        if args.once:
            return 0 if verdict.get("status") in {"ok", "starting", "entitlement", "rate_limit"} else 1
        time.sleep(max(5.0, float(args.interval)))


if __name__ == "__main__":
    raise SystemExit(main())
