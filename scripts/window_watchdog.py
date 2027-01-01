"""SQRC看盘 watchdog: content freshness, not just HTTP port 8765.

Distinguishes data-source entitlement/limit problems (409/429) from a frozen
process. Stops 8765 gracefully before restart. py-spy attach failure is logged
and ignored. Discord alerts go only to channel 1578609842476552385.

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
STARTUP_GRACE_S = 90.0
ALERT_GAP_S = 600.0

NYSE_HOLIDAYS = frozenset({
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25",
    "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31",
    "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
})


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
    if now.weekday() >= 5 or now.date().isoformat() in NYSE_HOLIDAYS:
        return False
    hm = now.hour * 60 + now.minute
    return (9 * 60 + 30) <= hm <= (16 * 60 + 15)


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


def classify(health: dict | None, *, port_ok: bool, now: datetime, started_at: float, clock=time.time) -> dict:
    """Return status: ok / entitlement / rate_limit / frozen / down / empty_book."""
    if not port_ok or not isinstance(health, dict):
        return {"status": "down", "reason": "port or health unreachable", "restart": True}
    text = _blob(health)
    entitlement = bool(
        health.get("opra_entitlement")
        or "409" in text
        or "insufficient subscription" in text
        or "opra_error_409" in text
    )
    rate_limited = bool(
        health.get("rate_limited")
        or "429" in text
        or int((health.get("rate_budget") or {}).get("http_429") or 0) > 0
    )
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
    warmed = (clock() - started_at) >= STARTUP_GRACE_S
    if entitlement:
        return {
            "status": "entitlement",
            "reason": "OPRA/data source entitlement or subscription problem (409)",
            "restart": False,
        }
    if rate_limited and (page_age is None or float(page_age) < PAGE_STALE_S):
        return {
            "status": "rate_limit",
            "reason": "Alpaca HTTP 429 / rate limit; not a frozen process",
            "restart": False,
        }
    if live and warmed and index_ok is False:
        return {
            "status": "empty_book",
            "reason": "option day index failed to load; options list empty",
            "restart": True,
        }
    if live and warmed and option_rows_n <= 0 and health.get("option_day"):
        # Empty can be a quiet tape; require stale updates too.
        stale_page = page_age is not None and float(page_age) >= PAGE_STALE_S
        stale_feed = age_ms is not None and int(age_ms) >= UPDATE_STALE_MS
        if stale_page or stale_feed:
            return {
                "status": "empty_book",
                "reason": "market hours with no options rows and stale updates",
                "restart": True,
            }
    stale_page = page_age is not None and float(page_age) >= PAGE_STALE_S
    stale_feed = live and age_ms is not None and int(age_ms) >= UPDATE_STALE_MS
    if warmed and (stale_page or stale_feed) and not entitlement and not rate_limited:
        return {"status": "frozen", "reason": "page or feed stopped updating", "restart": True}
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
        status, _, _ = fetch_json(f"http://127.0.0.1:{port}/api/stream_health", timeout=1.0)
        if status is None:
            return True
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


def restart_window(home: Path, port: int) -> str:
    app = home / "window"
    ps1 = app / "windows" / "window.ps1"
    if os.name == "nt" and ps1.is_file():
        subprocess.Popen(
            ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps1), "-Home2", str(home), "-Quiet"],
        )
        return "restart requested"
    py = sys.executable
    script = app / "scripts" / "live_window.py"
    if not script.is_file():
        script = ROOT / "scripts" / "live_window.py"
    subprocess.Popen([py, str(script), "--port", str(port)], cwd=str(script.parents[1]))
    return "restart requested"


def check_once(args, started_at: float, last_alert: dict) -> dict:
    now = parse_now(args.now)
    status, health, err = fetch_json(f"http://127.0.0.1:{args.port}/api/stream_health")
    port_ok = status == 200 and isinstance(health, dict)
    verdict = classify(health, port_ok=port_ok, now=now, started_at=started_at)
    verdict["health_error"] = sanitize_error(err)
    verdict["port"] = args.port
    verdict["production_weight"] = PRODUCTION_WEIGHT
    home = Path(args.home)
    log_dir = home / "logs"
    if verdict["status"] != "ok":
        key = verdict["status"]
        due = time.time() - float(last_alert.get(key) or 0) >= ALERT_GAP_S
        msg = f"SQRC看盘 {args.port} {verdict['status']}: {verdict['reason']}"
        if due:
            verdict["discord"] = post_discord(msg, dry_run=args.dry_run)
            last_alert[key] = time.time()
        if verdict.get("restart") and not args.dry_run:
            pid = find_window_pid(args.port)
            verdict["py_spy"] = py_spy_dump(pid, log_dir / "window-watchdog-pyspy.txt")
            verdict["graceful_stop"] = graceful_stop(args.port)
            verdict["restart"] = restart_window(home, args.port)
    return verdict


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    started_at = time.time()
    last_alert: dict[str, float] = {}
    while True:
        verdict = check_once(args, started_at, last_alert)
        print(json.dumps(verdict, ensure_ascii=False), flush=True)
        if args.once:
            return 0 if verdict.get("status") == "ok" else 1
        time.sleep(max(5.0, float(args.interval)))


if __name__ == "__main__":
    raise SystemExit(main())
