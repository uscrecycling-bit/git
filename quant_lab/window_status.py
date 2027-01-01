"""SQRC看盘 status lights. Reads in-memory health only; never talks to Alpaca.

Observation only. PRODUCTION_WEIGHT stays 0.0.
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0

ET = ZoneInfo("America/New_York")
SCHEMA = "sqrc-window-status-v1"

# Color meaning required by #407 item 2 / this task:
# green = realtime, amber = delayed/free-tier, red = stale/disconnected, gray = market closed.
GREEN, AMBER, RED, GRAY = "green", "amber", "red", "gray"

NYSE_HOLIDAYS = frozenset({
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25",
    "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31",
    "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
})
EARLY_CLOSE = frozenset({"2026-11-27", "2026-12-24", "2027-11-26"})

STALE_LIVE_S = {
    "option_quotes": 15.0,
    "option_trades": 20.0,
    "dark_pool": 90.0,  # free-tier SIP is ~15 min delayed; live SIP uses 20s below
    "stock_prices": 90.0,
}
PAGE_STALL_S = 2.0
WATCHDOG_STALE_S = 90.0
RECONCILE_STALE_S = 36 * 3600.0

SOURCES = (
    ("option_quotes", "期权报价"),
    ("option_trades", "期权成交"),
    ("dark_pool", "暗池"),
    ("stock_prices", "股价"),
    ("after_close", "收盘对账"),
    ("watchdog", "看门狗"),
)


def now_et(now: float | None = None) -> datetime:
    return datetime.fromtimestamp(time.time() if now is None else float(now), ET)


def is_trading_day(day: str, weekday: int) -> bool:
    return weekday < 5 and day not in NYSE_HOLIDAYS


def session_open(now: datetime | None = None, *, options: bool = False) -> bool:
    stamp = now or now_et()
    day = stamp.date().isoformat()
    if not is_trading_day(day, stamp.weekday()):
        return False
    hm = stamp.hour * 60 + stamp.minute
    close_hm = (13 * 60) if day in EARLY_CLOSE else (16 * 60 + (0 if options else 15))
    start = 9 * 60 + 30
    return start <= hm <= close_hm


def install_blocked(now: datetime | None = None) -> bool:
    """Refuse installs 09:20–16:20 ET on NYSE trading days."""
    stamp = now or now_et()
    day = stamp.date().isoformat()
    if not is_trading_day(day, stamp.weekday()):
        return False
    hm = stamp.hour * 60 + stamp.minute
    return (9 * 60 + 20) <= hm <= (16 * 60 + 20)


def _age_s(row: dict | None) -> float | None:
    if not isinstance(row, dict):
        return None
    age_ms = row.get("age_ms")
    try:
        if age_ms is None:
            return None
        return max(0.0, float(age_ms) / 1000.0)
    except (TypeError, ValueError):
        return None


def _tier_of(health: dict) -> str:
    tier = health.get("alpaca_tier") if isinstance(health.get("alpaca_tier"), dict) else {}
    if tier.get("free_tier") or str(tier.get("tier") or "").lower() == "free":
        return "free"
    feed = str(health.get("feed_status") or "")
    if "免费档" in feed:
        return "free"
    if str(tier.get("tier") or "").lower() == "paid":
        return "paid"
    return "paid" if not tier.get("free_tier") else "free"


def _light(name: str, label: str, color: str, *, age_s, tier: str, reason: str, live: bool) -> dict:
    return {
        "id": name,
        "label": label,
        "color": color,
        "age_s": None if age_s is None else round(float(age_s), 1),
        "tier": tier,
        "reason": reason,
        "live": bool(live),
    }


def _feed_light(
    name: str,
    label: str,
    row: dict | None,
    *,
    live: bool,
    delayed: bool,
    stale_s: float,
    tier: str,
) -> dict:
    age = _age_s(row)
    connected = bool(isinstance(row, dict) and row.get("connected"))
    if not live:
        return _light(name, label, GRAY, age_s=age, tier=tier, reason="休市", live=False)
    if delayed:
        if age is not None and age > max(stale_s, 20 * 60):
            return _light(name, label, RED, age_s=age, tier=tier, reason="延迟行情过期或断线", live=True)
        return _light(name, label, AMBER, age_s=age, tier=tier, reason="免费档 / 延迟行情", live=True)
    if not connected or (age is not None and age > stale_s):
        reason = "断线" if not connected else f"超过 {int(stale_s)} 秒没更新"
        err = str((row or {}).get("last_error") or "")
        if err:
            reason = reason + "：" + err[:80]
        return _light(name, label, RED, age_s=age, tier=tier, reason=reason, live=True)
    return _light(name, label, GREEN, age_s=age, tier=tier, reason="实时", live=True)


def _watchdog_light(path: Path | None, *, now: float, tier: str) -> dict:
    if path is None or not path.is_file():
        return _light("watchdog", "看门狗", GRAY, age_s=None, tier=tier, reason="还没有看门狗状态", live=False)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return _light("watchdog", "看门狗", RED, age_s=None, tier=tier, reason="看门狗状态读失败", live=True)
    stamp = payload.get("updated_at") or payload.get("checked_at") or payload.get("window_started_at")
    age = None
    try:
        if stamp is not None:
            age = max(0.0, now - float(stamp))
    except (TypeError, ValueError):
        age = None
    status = str(payload.get("status") or payload.get("last_status") or "")
    if age is None:
        mtime = path.stat().st_mtime
        age = max(0.0, now - mtime)
    if age > WATCHDOG_STALE_S:
        return _light("watchdog", "看门狗", RED, age_s=age, tier=tier, reason="看门狗心跳停了", live=True)
    if status in {"down", "frozen", "empty_book"}:
        return _light("watchdog", "看门狗", RED, age_s=age, tier=tier, reason=status, live=True)
    if status in {"rate_limit", "entitlement", "starting"}:
        return _light("watchdog", "看门狗", AMBER, age_s=age, tier=tier, reason=status, live=True)
    return _light("watchdog", "看门狗", GREEN, age_s=age, tier=tier, reason=status or "正常", live=True)


def _reconcile_light(data_root: Path | None, *, now_dt: datetime, tier: str) -> dict:
    live_session = session_open(now_dt, options=False)
    folder = None if data_root is None else Path(data_root) / "reconcile"
    latest = None
    age = None
    if folder is not None and folder.is_dir():
        files = sorted(folder.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        progress = sorted(folder.glob("*.progress"), key=lambda p: p.stat().st_mtime, reverse=True)
        pick = (files[:1] or progress[:1])
        if pick:
            latest = pick[0]
            age = max(0.0, time.time() - latest.stat().st_mtime)
    if live_session:
        return _light("after_close", "收盘对账", GRAY, age_s=age, tier=tier, reason="盘中不对账", live=False)
    if latest is None:
        # After the close on a trading day, missing reconcile is amber; weekends stay gray.
        if is_trading_day(now_dt.date().isoformat(), now_dt.weekday()) and now_dt.hour >= 16:
            return _light("after_close", "收盘对账", AMBER, age_s=None, tier=tier, reason="还没有今日对账", live=False)
        return _light("after_close", "收盘对账", GRAY, age_s=None, tier=tier, reason="休市", live=False)
    if age is not None and age > RECONCILE_STALE_S:
        return _light("after_close", "收盘对账", RED, age_s=age, tier=tier, reason="对账记录过期", live=False)
    return _light("after_close", "收盘对账", GREEN, age_s=age, tier=tier, reason="已对账", live=False)


def build_status(
    health: dict | None,
    *,
    page: dict | None = None,
    watchdog_path: Path | None = None,
    data_root: Path | None = None,
    now: float | None = None,
    memory_rss_mb: float | None = None,
    option_count: int | None = None,
    dark_count: int | None = None,
) -> dict:
    """Compose /api/status from already-collected health. No network I/O except local files."""
    stamp = time.time() if now is None else float(now)
    health = health if isinstance(health, dict) else {}
    page = page if isinstance(page, dict) else {}
    now_dt = now_et(stamp)
    tier = _tier_of(health)
    delayed = tier == "free"
    streams = health.get("streams") if isinstance(health.get("streams"), dict) else {}
    opt_live = bool(health.get("option_live")) or session_open(now_dt, options=True)
    eq_live = bool(health.get("equity_live")) or session_open(now_dt, options=False)
    lights = [
        _feed_light(
            "option_quotes", "期权报价", streams.get("opra_quotes"),
            live=opt_live, delayed=delayed, stale_s=STALE_LIVE_S["option_quotes"], tier=tier,
        ),
        _feed_light(
            "option_trades", "期权成交", streams.get("opra_trades"),
            live=opt_live, delayed=delayed, stale_s=STALE_LIVE_S["option_trades"], tier=tier,
        ),
        _feed_light(
            "dark_pool", "暗池", streams.get("sip_equity"),
            live=eq_live, delayed=delayed, stale_s=(20 * 60 if delayed else 20.0), tier=tier,
        ),
        _feed_light(
            "stock_prices", "股价", streams.get("sip_equity"),
            live=eq_live, delayed=delayed, stale_s=(120.0 if delayed else 20.0), tier=tier,
        ),
        _reconcile_light(data_root, now_dt=now_dt, tier=tier),
        _watchdog_light(watchdog_path, now=stamp, tier=tier),
    ]
    page_age = page.get("page_age_s", health.get("page_age_s"))
    page_error = str(page.get("page_error") or health.get("page_error") or "")
    try:
        page_age_f = None if page_age is None else float(page_age)
    except (TypeError, ValueError):
        page_age_f = None
    worst = GRAY
    rank = {GRAY: 0, GREEN: 1, AMBER: 2, RED: 3}
    for row in lights:
        if rank[row["color"]] > rank[worst]:
            worst = row["color"]
    if page_error or (page_age_f is not None and page_age_f > 15):
        worst = RED
    ok = worst != RED and not page_error
    return {
        "ok": bool(ok),
        "schema": SCHEMA,
        "production_weight": PRODUCTION_WEIGHT,
        "now_et": now_dt.isoformat(timespec="seconds"),
        "tier": tier,
        "page_age_s": page_age_f,
        "page_error": page_error,
        "page_stall": bool(page_age_f is not None and page_age_f > PAGE_STALL_S),
        "option_count": option_count if option_count is not None else health.get("option_count"),
        "dark_count": dark_count if dark_count is not None else health.get("dark_count"),
        "memory_rss_mb": memory_rss_mb,
        "lights": lights,
        "worst": worst,
        "alpaca_requests": 0,
    }


def default_watchdog_path() -> Path:
    home = os.environ.get("SQRC_HOME") or str(Path.home() / "sqrc")
    return Path(home) / "logs" / "window-watchdog-state.json"


def default_data_root(root: Path) -> Path:
    env = os.environ.get("LIVE_WINDOW_DATA_ROOT", "").strip()
    return Path(env) if env else Path(root) / "data" / "live_window"


def process_rss_mb(pid: int | None = None) -> float | None:
    """Best-effort RSS in MB. Linux /proc; Windows WorkingSet via ctypes. Never raises."""
    try:
        target = int(pid or os.getpid())
    except (TypeError, ValueError):
        return None
    try:
        status = Path(f"/proc/{target}/status")
        if status.is_file():
            for line in status.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("VmRSS:"):
                    kb = float(line.split()[1])
                    return round(kb / 1024.0, 1)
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
            handle = ctypes.windll.kernel32.OpenProcess(0x0410, False, target)
            if not handle:
                return None
            try:
                ok = ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
            if ok:
                return round(counters.WorkingSetSize / (1024.0 * 1024.0), 1)
        except Exception:
            return None
    return None
