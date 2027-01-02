"""私库大单明细自愈：审计最近交易日，缺的只合并补上。

观察用，0 票。PRODUCTION_WEIGHT 保持 0.0。不改正式方向规则。
原始逐笔只写私库；日志和公开库只留日期、只数、笔数。
"""
from __future__ import annotations

import json
import os
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Callable
from zoneinfo import ZoneInfo

import pandas as pd

from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0

ET = ZoneInfo("America/New_York")
WATCHLIST = (
    "QQQ", "SPY", "IWM", "TSLA", "SPCX", "SPX", "MU", "GOOGL", "NVDA", "AVGO",
    "VST", "SMH", "AMZN", "AMD", "META",
)
NO_DARK = frozenset({"SPX"})  # 指数没有股票 / 暗池成交
CORE_DARK = frozenset({"SPY", "QQQ", "IWM"})
DARK_FLOOR = 1_000_000
LOW_RATIO = 0.25
MIN_BASELINE_ROWS = 8
DEFAULT_AUDIT_DAYS = 5
DEFAULT_REQUEST_CAP = 80
DEFAULT_ALERT_AFTER = 3
BLACKOUT_START = time(9, 20)
BLACKOUT_END = time(16, 20)
STATE_DIR = "archive_repair"
STATE_FILE = "state.json"
AUDIT_FILE = "audit.json"

# 与 scripts/ssd_data_audit.py、scripts/option_sides_guard.py 同一份 NYSE 全日休市表
NYSE_HOLIDAYS = frozenset({
    "2025-01-01", "2025-01-09", "2025-01-20", "2025-02-17", "2025-04-18",
    "2025-05-26", "2025-06-19", "2025-07-04", "2025-09-01", "2025-11-27", "2025-12-25",
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25",
    "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31",
    "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
})


class BudgetExceeded(Exception):
    """本轮请求次数用完，下次接着补。"""


class RequestBudget:
    def __init__(self, cap: int):
        self.cap = max(0, int(cap))
        self.used = 0

    def consume(self, n: int = 1) -> None:
        if self.used + n > self.cap:
            raise BudgetExceeded(f"request cap {self.cap}")
        self.used += n

    def wrap_get(self, original: Callable):
        def counted(url, params, session=None):
            self.consume()
            return original(url, params, session)
        return counted


def env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def is_trading_day(day) -> bool:
    d = pd.Timestamp(day).date()
    return d.weekday() < 5 and d.isoformat() not in NYSE_HOLIDAYS


def recent_trading_days(asof, n: int, *, include_asof: bool = True) -> list[str]:
    """asof 往前数 n 个交易日。跳过周末和全日休市（含 2027-01-01）。"""
    d = pd.Timestamp(asof).date()
    if not include_asof:
        d -= timedelta(days=1)
    out: list[str] = []
    while len(out) < n:
        if is_trading_day(d):
            out.append(d.isoformat())
        d -= timedelta(days=1)
        if d.year < 2020:
            break
    return out


def in_backfill_blackout(now: datetime | None = None) -> bool:
    """交易日 09:20–16:20 ET 不跑回补，避免和家里电脑抢免费档额度。"""
    now = now or datetime.now(ET)
    if now.tzinfo is None:
        now = now.replace(tzinfo=ET)
    else:
        now = now.astimezone(ET)
    if not is_trading_day(now.date()):
        return False
    clock = now.time().replace(tzinfo=None)
    return BLACKOUT_START <= clock <= BLACKOUT_END


def session_complete(day: str, now: datetime | None = None) -> bool:
    """收盘后 30 分钟才审计这一天，避免把尚未收盘的当天当成缺口。"""
    now = now or datetime.now(ET)
    if now.tzinfo is None:
        now = now.replace(tzinfo=ET)
    else:
        now = now.astimezone(ET)
    close = datetime.combine(pd.Timestamp(day).date(), time(16, 30), tzinfo=ET)
    return now >= close


def dark_watchlist() -> list[str]:
    return [s for s in WATCHLIST if s not in NO_DARK]


def _read_csv(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    try:
        return pd.read_csv(path)
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    s = sorted(values)
    mid = len(s) // 2
    return float(s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2)


def _symbols_in(frame: pd.DataFrame | None) -> set[str]:
    if frame is None or frame.empty or "代码" not in frame.columns:
        return set()
    return {str(x) for x in frame["代码"].dropna().unique()}


def load_state(folder: Path) -> dict:
    path = folder / STATE_DIR / STATE_FILE
    if not path.is_file():
        return {"checked_empty": {}, "days": {}, "cursor": None}
    try:
        got = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {"checked_empty": {}, "days": {}, "cursor": None}
    got.setdefault("checked_empty", {})
    got.setdefault("days", {})
    got.setdefault("cursor", None)
    return got


def save_state(folder: Path, state: dict) -> None:
    box = folder / STATE_DIR
    box.mkdir(parents=True, exist_ok=True)
    (box / STATE_FILE).write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def write_audit(folder: Path, summary: dict) -> None:
    box = folder / STATE_DIR
    box.mkdir(parents=True, exist_ok=True)
    (box / AUDIT_FILE).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def audit_day(folder: Path, day: str, baseline_days: list[str], state: dict | None = None) -> dict:
    """只看文件是否在、名单代码是否缺、笔数是否明显偏低。不写原始逐笔。"""
    state = state or {}
    checked = (state.get("checked_empty") or {}).get(day) or {}
    opt = _read_csv(folder / "option_trades" / f"{day}.csv")
    dark = _read_csv(folder / "darkpool_trades" / f"{day}.csv")
    reasons: list[str] = []
    missing_dark: list[str] = []

    if opt is None:
        reasons.append("期权文件缺失")
    elif opt.empty:
        reasons.append("期权文件是空的")

    present = _symbols_in(dark)
    empty_ok = set(checked.get("dark") or [])
    if dark is None:
        reasons.append("暗池文件缺失")
        missing_dark = dark_watchlist()
    else:
        for sym in dark_watchlist():
            if sym not in present and sym not in empty_ok:
                missing_dark.append(sym)
        if missing_dark:
            reasons.append("暗池缺代码 " + " ".join(missing_dark))
        if CORE_DARK - present - empty_ok:
            core_miss = sorted(CORE_DARK - present - empty_ok)
            if core_miss and f"暗池缺代码 {' '.join(missing_dark)}" not in reasons:
                reasons.append("暗池缺核心代码 " + " ".join(core_miss))

    opt_counts, dark_counts, dark_sym_counts = [], [], []
    for other in baseline_days:
        if other == day:
            continue
        o = _read_csv(folder / "option_trades" / f"{other}.csv")
        d = _read_csv(folder / "darkpool_trades" / f"{other}.csv")
        if o is not None and len(o):
            opt_counts.append(len(o))
        if d is not None and len(d):
            dark_counts.append(len(d))
            dark_sym_counts.append(len(_symbols_in(d) & set(dark_watchlist())))

    if opt is not None and len(opt):
        med = _median(opt_counts)
        if med and med >= MIN_BASELINE_ROWS and len(opt) < LOW_RATIO * med:
            reasons.append(f"期权笔数偏低 {len(opt)}/{int(med)}")
    if dark is not None and len(dark):
        med = _median(dark_counts)
        if med and med >= MIN_BASELINE_ROWS and len(dark) < LOW_RATIO * med:
            reasons.append(f"暗池笔数偏低 {len(dark)}/{int(med)}")
        med_sym = _median(dark_sym_counts)
        have = len(present & set(dark_watchlist()))
        if med_sym and have + len(empty_ok) < max(1, med_sym - 2) and missing_dark:
            if not any(r.startswith("暗池缺代码") for r in reasons):
                reasons.append("暗池代码数偏低")

    return {
        "day": day,
        "ok": not reasons,
        "reasons": reasons,
        "option_rows": 0 if opt is None else int(len(opt)),
        "dark_rows": 0 if dark is None else int(len(dark)),
        "dark_symbols": sorted(present),
        "missing_dark": missing_dark,
        "option_missing": opt is None,
    }


def audit_window(folder: Path, days: list[str], state: dict | None = None) -> dict:
    reports = [audit_day(folder, day, days, state) for day in days]
    incomplete = [r for r in reports if not r["ok"]]
    return {
        "days": days,
        "ok": not incomplete,
        "incomplete": [{"day": r["day"], "reasons": r["reasons"]} for r in incomplete],
        "reports": reports,
    }


def merge_option(folder: Path, day: str, rows: list[dict]) -> bool:
    from scripts import option_trades_store as ost

    if not rows:
        return False
    frame = pd.DataFrame(rows).reindex(columns=ost.WRITE_COLS)
    return ost.store(folder, day, frame)


def merge_dark(folder: Path, day: str, rows: list[dict]) -> bool:
    from scripts import dark_trades_store as dst

    if not rows:
        path = folder / "darkpool_trades" / f"{day}.csv"
        return False if path.is_file() else False
    frame = pd.DataFrame(rows).reindex(columns=dst.WRITE_COLS)
    return dst.store(folder, day, frame)


def historical_option_chain(ticker: str, day: str) -> dict[str, dict]:
    """过去交易日的合约清单：合约目录 + 当日期权日线。快照只能看最近一天。"""
    from quant_lab import alpaca_options as ao
    from quant_lab import live_monitor as lm
    from quant_lab import option_flow as of

    start = pd.Timestamp(day)
    end = start + pd.Timedelta(days=900)
    out: dict[str, dict] = {}
    for root in lm.ROOTS.get(ticker, (ticker,)):
        listed = ao.contracts(root, start, end)
        symbols = [s for s in listed.get("symbol", pd.Series(dtype=object)).tolist() if of.parse(str(s))]
        if not symbols:
            continue
        bars = ao.option_bars(symbols, start, start + pd.Timedelta(days=1))
        if bars.empty:
            continue
        day_ts = pd.Timestamp(day)
        for rec in bars.to_dict("records"):
            if pd.Timestamp(rec["date"]).normalize() != day_ts:
                continue
            vol = rec.get("volume") or 0
            if not vol:
                continue
            px = rec.get("vwap") or rec.get("close") or 0
            out[str(rec["symbol"])] = {"volume": vol, "premium": float(vol) * float(px) * 100}
    return out


def fetch_option_rows(ticker: str, day: str, bounds, multi, void, quotes=None) -> list[dict]:
    from scripts import option_trades_store as ost

    quotes = quotes or {}
    today = str(pd.Timestamp.now(tz=ET).date())
    if day == today:
        return ost.rows(ticker, day, bounds, multi, void, quotes)
    contracts = historical_option_chain(ticker, day)
    if ticker == "SPX":
        bounds = (bounds[0], bounds[1] + ost.CURB - ost.of.LATE)
    return ost.lines(contracts, ost.of.BIG, day, bounds, multi, void, quotes, None, ticker)


def fetch_dark_rows(symbol: str, day: str, bounds) -> list[dict]:
    from scripts import dark_trades_store as dst

    if symbol in NO_DARK:
        return []
    return dst.rows(symbol, day, bounds)


def _session_bounds(day: str):
    from quant_lab import alpaca_data as ad
    from quant_lab import sip_sessions as ss

    try:
        sched = ss.session_schedule(day, day)
        if sched:
            return next(iter(sched.values()))
    except Exception:  # noqa: BLE001
        pass
    return (
        pd.Timestamp(f"{day} 09:30", tz=ad.NY),
        pd.Timestamp(f"{day} 16:00", tz=ad.NY),
    )


def backfill_gaps(
    folder: Path,
    reports: list[dict],
    state: dict,
    *,
    budget: RequestBudget,
    fetch_option: Callable | None = None,
    fetch_dark: Callable | None = None,
    option_names: list[str] | None = None,
) -> dict:
    """按缺口逐只补。请求次数用完就停，游标留给下一轮。"""
    from scripts import option_trades_store as ost

    fetch_option = fetch_option or fetch_option_rows
    fetch_dark = fetch_dark or fetch_dark_rows
    option_names = option_names or list(ost.names())
    multi, void = set(), set()
    if fetch_option is fetch_option_rows:
        try:
            from quant_lab import alpaca_data as ad
            from quant_lab import live_monitor as lm
            from quant_lab import option_flow as of

            meta = ad._get(f"{of.BASE}/meta/conditions/trade", {}, lm.session())
            multi, void = of.condition_sets(meta)
        except BudgetExceeded:
            raise
        except Exception:  # noqa: BLE001
            multi, void = set(), set()

    filled = {"option": 0, "dark": 0, "stopped": False}
    cursor = state.get("cursor")
    started = cursor is None

    for report in reports:
        if report["ok"]:
            continue
        day = report["day"]
        bounds = _session_bounds(day)
        if report["option_missing"] or any(r.startswith("期权") for r in report["reasons"]):
            for ticker in option_names:
                key = {"day": day, "kind": "option", "symbol": ticker}
                if not started:
                    if cursor == key:
                        started = True
                    else:
                        continue
                try:
                    rows = fetch_option(ticker, day, bounds, multi, void, {})
                except BudgetExceeded:
                    state["cursor"] = key
                    filled["stopped"] = True
                    return filled
                except Exception:  # noqa: BLE001
                    continue
                if rows:
                    merge_option(folder, day, rows)
                    filled["option"] += len(rows)
                state["cursor"] = None
        missing = list(report.get("missing_dark") or [])
        if report.get("dark_rows") == 0 and not missing:
            missing = dark_watchlist()
        if any(r.startswith("暗池笔数偏低") for r in report["reasons"]):
            missing = list(dict.fromkeys(missing + dark_watchlist()))
        for symbol in missing:
            if symbol in NO_DARK:
                continue
            key = {"day": day, "kind": "dark", "symbol": symbol}
            if not started:
                if cursor == key:
                    started = True
                else:
                    continue
            try:
                rows = fetch_dark(symbol, day, bounds)
            except BudgetExceeded:
                state["cursor"] = key
                filled["stopped"] = True
                return filled
            except Exception:  # noqa: BLE001
                continue
            if rows:
                merge_dark(folder, day, rows)
                filled["dark"] += len(rows)
            else:
                state.setdefault("checked_empty", {}).setdefault(day, {}).setdefault("dark", [])
                if symbol not in state["checked_empty"][day]["dark"]:
                    state["checked_empty"][day]["dark"].append(symbol)
            state["cursor"] = None
    state["cursor"] = None
    return filled


def alert_text(day: str, reasons: list[str], recovered: bool = False) -> str:
    if recovered:
        return f"✅ 大单明细已补齐 {day}。看盘历史可以再读这一天。"
    why = "；".join(reasons) if reasons else "仍不完整"
    return f"⚠️ 大单明细 {day} 连续几轮仍不完整：{why}。已在收盘后自动回补，日志不含逐笔。"


def send_discord(msg: str) -> None:
    hook = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
    print(msg)
    if not hook:
        return
    import requests

    try:
        requests.post(hook, json={"content": msg[:1900]}, timeout=20)
    except Exception as exc:  # noqa: BLE001
        print("Discord 通知失败：", type(exc).__name__)


def update_alerts(state: dict, reports: list[dict], alert_after: int, send: Callable[[str], None] | None = None) -> list[str]:
    send = send or send_discord
    sent: list[str] = []
    days_state = state.setdefault("days", {})
    seen = {r["day"] for r in reports}
    for report in reports:
        day = report["day"]
        info = days_state.setdefault(day, {"incomplete_runs": 0, "alerted": False})
        if report["ok"]:
            if info.get("alerted"):
                msg = alert_text(day, [], recovered=True)
                send(msg)
                sent.append(msg)
            days_state[day] = {"incomplete_runs": 0, "alerted": False}
            continue
        info["incomplete_runs"] = int(info.get("incomplete_runs") or 0) + 1
        if info["incomplete_runs"] >= alert_after and not info.get("alerted"):
            msg = alert_text(day, report["reasons"])
            send(msg)
            sent.append(msg)
            info["alerted"] = True
    for day in list(days_state):
        if day not in seen:
            continue
    return sent


def run_repair(
    folder: Path,
    *,
    now: datetime | None = None,
    audit_days: int | None = None,
    request_cap: int | None = None,
    alert_after: int | None = None,
    fetch_option: Callable | None = None,
    fetch_dark: Callable | None = None,
    send: Callable[[str], None] | None = None,
    allow_backfill: bool | None = None,
) -> dict:
    now = now or datetime.now(ET)
    if now.tzinfo is None:
        now = now.replace(tzinfo=ET)
    n = audit_days if audit_days is not None else env_int("ARCHIVE_AUDIT_DAYS", DEFAULT_AUDIT_DAYS)
    cap = request_cap if request_cap is not None else env_int("ARCHIVE_BACKFILL_CAP", DEFAULT_REQUEST_CAP)
    after = alert_after if alert_after is not None else env_int("ARCHIVE_ALERT_AFTER", DEFAULT_ALERT_AFTER)
    today = str(now.date())
    include_today = is_trading_day(today) and session_complete(today, now)
    days = recent_trading_days(today, n, include_asof=include_today)

    state = load_state(folder)
    summary = audit_window(folder, days, state)
    write_audit(folder, {k: summary[k] for k in ("days", "ok", "incomplete")})

    blackout = in_backfill_blackout(now)
    do_fill = (not blackout) if allow_backfill is None else (allow_backfill and not blackout)
    filled = {"option": 0, "dark": 0, "stopped": False, "skipped": None}
    if do_fill and not summary["ok"]:
        budget = RequestBudget(cap)
        from quant_lab import alpaca_data as ad

        original = ad._get
        ad._get = budget.wrap_get(original)
        try:
            filled.update(backfill_gaps(
                folder, summary["reports"], state, budget=budget,
                fetch_option=fetch_option, fetch_dark=fetch_dark,
            ))
        except BudgetExceeded:
            filled["stopped"] = True
        finally:
            ad._get = original
        filled["requests"] = budget.used
        summary = audit_window(folder, days, state)
        write_audit(folder, {k: summary[k] for k in ("days", "ok", "incomplete")})
    elif blackout:
        filled["skipped"] = "market_hours"
    elif summary["ok"]:
        filled["skipped"] = "complete"

    sent = update_alerts(state, summary["reports"], after, send=send)
    save_state(folder, state)
    print(
        f"审计 {len(days)} 个交易日，不完整 {len(summary['incomplete'])} 天；"
        f"回补期权 {filled.get('option', 0)} 笔、暗池 {filled.get('dark', 0)} 笔"
        + ("；本轮额度用完，下轮继续" if filled.get("stopped") else "")
        + ("；盘中不回补" if filled.get("skipped") == "market_hours" else "")
    )
    return {"audit": summary, "filled": filled, "alerts": sent, "days": days}
