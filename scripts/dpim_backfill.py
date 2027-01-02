"""盘后给已记录的暗池大单补 DPIM 标签。只追加旁路标签，不改原始文件。

主路径是收盘后全量：美东 16:20 起，用 SIP 历史 NBBO 给当天每一笔合格大单打标签。
盘中滚动回补默认关闭，避免和看盘抢免费档每分钟 200 次额度。
可中断后续跑，重复运行不覆盖已有标签。
  python scripts/dpim_backfill.py --after-close --data-root data/live_window --labels data/live_window/dpim_labels

没有密钥或没有报价时标 ?，不用上一笔涨跌硬猜。不构成投资建议。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab.dpim_labels import day_counts, merge_labels, print_key  # noqa: E402
from quant_lab import dpim_store  # noqa: E402
from quant_lab.dpim_resolve import (  # noqa: E402
    QUOTE_FETCH_LOOKBACK_S,
    QuoteIndex,
    acquire_dark_budget,
    classify_row,
    dark_budget_kind,
    fetch_quotes_window,
    fetch_trades_window,
    sip_history_ready,
)
from quant_lab.live_record_io import load_sidecar  # noqa: E402

WATCH = ["QQQ", "SPY", "IWM", "TSLA", "SPCX", "SPX", "MU", "GOOGL", "NVDA", "AVGO", "VST", "SMH"]
NY = ZoneInfo("America/New_York")
AFTER_CLOSE_HOUR = 16
AFTER_CLOSE_MINUTE = 20


def after_close_ready(now: datetime | None = None, *, trading_day: bool | None = None) -> bool:
    """True only on an NYSE session at or after 16:20 America/New_York."""
    now = now or datetime.now(NY)
    if now.tzinfo is None:
        now = now.replace(tzinfo=NY)
    else:
        now = now.astimezone(NY)
    if trading_day is None:
        trading_day = is_trading_day(now.date().isoformat())
    if not trading_day:
        return False
    return (now.hour, now.minute) >= (AFTER_CLOSE_HOUR, AFTER_CLOSE_MINUTE)


def _holiday_fallback_days(start: str, end: str) -> list[str]:
    """Weekdays minus common NYSE holidays. Used only when both calendars are unavailable."""
    import pandas as pd
    from pandas.tseries.holiday import (
        GoodFriday, Holiday, USLaborDay, USMartinLutherKingJr, USMemorialDay,
        USPresidentsDay, USThanksgivingDay, nearest_workday, sunday_to_monday,
    )
    first, last = pd.Timestamp(start), pd.Timestamp(end)
    rules = [
        Holiday("NewYear", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, observance=nearest_workday),
        Holiday("July4", month=7, day=4, observance=nearest_workday),
        USLaborDay, USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]
    closed = {d.normalize() for rule in rules for d in rule.dates(first, last)}
    out = []
    cur = last
    while cur >= first:
        if int(cur.weekday()) < 5 and cur.normalize() not in closed:
            out.append(str(cur.date()))
        cur -= pd.Timedelta(days=1)
    return out


def trading_days(start: str, end: str) -> list[str]:
    """NYSE sessions from start through end, newest first. Holidays are not sessions."""
    from quant_lab import sip_sessions as ss
    try:
        sched = ss.session_schedule(start, end)
        days = sorted({str(pd_day.date()) if hasattr(pd_day, "date") else str(pd_day)[:10] for pd_day in sched}, reverse=True)
        if days:
            return days
    except Exception:  # noqa: BLE001
        pass
    try:
        import pandas_market_calendars as mcal
        idx = mcal.get_calendar("NYSE").schedule(start, end).index
        days = sorted({str(d.date()) for d in idx}, reverse=True)
        if days:
            return days
    except Exception:  # noqa: BLE001
        pass
    return _holiday_fallback_days(start, end)


def is_trading_day(day: str) -> bool:
    day = str(day)[:10]
    return day in set(trading_days(day, day))


def _iter_dark_rows(data_root: Path):
    dark = Path(data_root) / "dark"
    if not dark.is_dir():
        return
    for path in sorted(dark.glob("*.jsonl")):
        day = path.stem[:10]
        if len(day) != 10:
            continue
        for row in load_sidecar(path):
            if isinstance(row, dict):
                yield day, row
    for day_dir in sorted(p for p in dark.iterdir() if p.is_dir()):
        day = day_dir.name[:10]
        if len(day) != 10:
            continue
        for path in sorted(day_dir.glob("*.jsonl")):
            for row in load_sidecar(path):
                if isinstance(row, dict):
                    yield day, row


def _label_row(row: dict, quotes, trades) -> dict:
    got = classify_row(row, quotes=quotes, trades=trades)
    front = got.get("front") or "?"
    if got.get("excluded"):
        front = ""
    # 没有有效报价时不得用 tick 猜方向
    if got.get("position") in ("NO_QUOTE_OR_INVALID", None, "") or "missing_quote" in str(got.get("reason") or ""):
        if front in ("BUY", "SELL"):
            front = "?"
            got["grade"] = "U"
            got["side"] = 0
    return {
        "key": print_key(row),
        "ticker": row.get("ticker"),
        "ns": row.get("ns"),
        "price": row.get("price"),
        "size": row.get("size"),
        "trade_id": row.get("trade_id") or "",
        "exchange": row.get("exchange") or "",
        "money": row.get("money"),
        "front": front or "?",
        "grade": got.get("grade") or "U",
        "side": got.get("side") or 0,
        "position": got.get("position"),
        "position_zh": got.get("position_zh"),
        "reason": got.get("reason"),
        "reason_zh": got.get("reason_zh"),
        "attributes": got.get("attributes") or [],
        "excluded": bool(got.get("excluded")),
    }


def backfill(data_root: Path, labels: Path, *, allow_network: bool, now_ns: int | None = None,
             days: list[str] | None = None) -> dict:
    by_day: dict[str, list[dict]] = {}
    skipped_recent = 0
    for day, row in _iter_dark_rows(data_root):
        money = float(row.get("money") or 0)
        if money < 1_000_000:
            continue
        if days and day not in days:
            continue
        if not sip_history_ready(row.get("ns"), now_ns=now_ns):
            skipped_recent += 1
            continue
        by_day.setdefault(day, []).append(row)

    written = 0
    report = []
    for day, rows in sorted(by_day.items(), reverse=True):
        by_sym: dict[str, list[dict]] = {}
        for row in rows:
            by_sym.setdefault(str(row.get("ticker") or "").upper(), []).append(row)
        for symbol, group in by_sym.items():
            labeled = _label_group(symbol, group, allow_network=allow_network and ad.has_keys())
            written += merge_labels(labels, day, labeled)
        report.append(day_counts(labels, day))
    return {"written": written, "skipped_recent": skipped_recent, "days": report, "network": bool(allow_network and ad.has_keys())}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Merge-only DPIM label backfill")
    p.add_argument("--data-root", default="data/live_window")
    p.add_argument("--labels", default="data/live_window/dpim_labels")
    p.add_argument("--offline", action="store_true", help="do not call Alpaca; missing quotes become ?")
    p.add_argument("--after-close", action="store_true", help="primary path: full pass from 16:20 ET")
    p.add_argument("--intraday", action="store_true", help="optional 15-minute lag pass; off unless asked")
    p.add_argument("--force", action="store_true", help="run after-close pass before 16:20 ET")
    p.add_argument("--day", default="", help="one session YYYY-MM-DD")
    p.add_argument("--from", dest="date_from", default="", help="first session YYYY-MM-DD")
    p.add_argument("--to", dest="date_to", default="", help="last session YYYY-MM-DD")
    args = p.parse_args(argv)
    if args.intraday and not args.after_close:
        print("盘中滚动回补默认关闭。盘后请用 --after-close。")
        return 0
    days_preview = _requested_days(args)
    today = datetime.now(NY).date().isoformat()
    historical = bool(days_preview) and all(day < today for day in days_preview)
    if args.after_close and not args.force and not historical and not after_close_ready():
        print("未到美东 16:20，或今天不是 NYSE 交易日，盘后全量回补先不跑。")
        return 0
    if not args.after_close and not args.force:
        print("主路径是盘后全量。请加 --after-close（16:20 ET 之后），或 --force。")
        return 0
    days = _requested_days(args)
    if not days:
        print("请求的日期里没有 NYSE 交易日。")
        return 0
    got = backfill(Path(args.data_root), Path(args.labels), allow_network=not args.offline, days=days)
    store = Path(args.data_root) / "dpim_store"
    fetched = [fetch_all_dark_day(store, allow_network=not args.offline, day=day) for day in days]
    print(json.dumps({"written": got["written"], "skipped_recent": got["skipped_recent"],
                      "network": got["network"], "days": got["days"],
                      "sessions": days, "prints": fetched, "estimate": dpim_store.estimate_day()}, ensure_ascii=False))
    return 0


def _requested_days(args) -> list[str]:
    import pandas as pd
    if args.day:
        day = args.day[:10]
        return [day] if is_trading_day(day) else []
    end = (args.date_to or str(pd.Timestamp.now(tz=ad.NY).date()))[:10]
    start = (args.date_from or end)[:10]
    return trading_days(start, end)


CHUNK_NS = 10 * 60 * 1_000_000_000
QUOTE_LOOKBACK_NS = int(QUOTE_FETCH_LOOKBACK_S * 1_000_000_000)
TRADE_LOOKBACK_NS = 300 * 1_000_000_000


def _label_group(symbol: str, rows: list[dict], *, allow_network: bool) -> list[dict]:
    rows = sorted(rows, key=lambda r: int(r.get("ns") or 0))
    if not allow_network or not rows:
        return [_label_row(row, None, None) for row in rows]
    out = []
    i = 0
    while i < len(rows):
        start_ns = int(rows[i]["ns"])
        end_ns = start_ns + CHUNK_NS
        chunk = []
        while i < len(rows) and int(rows[i]["ns"]) < end_ns:
            chunk.append(rows[i])
            i += 1
        quotes = fetch_quotes_window(symbol, start_ns - QUOTE_LOOKBACK_NS, end_ns)
        trades = fetch_trades_window(symbol, start_ns - TRADE_LOOKBACK_NS, end_ns + 1)
        index = QuoteIndex(quotes)
        for row in chunk:
            out.append(_label_row(row, index, trades))
        del quotes, trades, index
    return out


def _progress_path(store: Path, day: str) -> Path:
    return Path(store) / f"{day}.progress.json"


def _load_done(store: Path, day: str) -> set[str]:
    path = _progress_path(store, day)
    if not path.is_file():
        return set()
    try:
        return set(json.loads(path.read_text(encoding="utf-8")).get("done") or [])
    except Exception:  # noqa: BLE001
        return set()


def _mark_done(store: Path, day: str, symbol: str) -> None:
    store = Path(store)
    store.mkdir(parents=True, exist_ok=True)
    done = sorted(_load_done(store, day) | {symbol})
    _progress_path(store, day).write_text(json.dumps({"done": done}), encoding="utf-8")


def session_complete(day: str, now=None) -> bool:
    """True only after 20:00 ET plus the 15-minute SIP delay, so late prints are not lost."""
    import pandas as pd
    now = pd.Timestamp.now(tz=ad.NY) if now is None else pd.Timestamp(now)
    if now.tzinfo is None:
        now = now.tz_localize(ad.NY)
    else:
        now = now.tz_convert(ad.NY)
    ready_at = pd.Timestamp(f"{str(day)[:10]} 20:15", tz=ad.NY)
    return now >= ready_at


def fetch_all_dark_day(store: Path, *, allow_network: bool, day: str | None = None, now=None, now_ns: int | None = None) -> dict:
    """After close: scan trades, keep only >= $1M exchange-D prints, label, merge. Resumable per symbol."""
    import pandas as pd

    day = day or str(pd.Timestamp.now(tz=ad.NY).date())
    if not allow_network or not ad.has_keys():
        return {"day": day, "stored": 0, "reason": "no_keys_or_offline", "aggregates": dpim_store.aggregates(store, day)}
    start = pd.Timestamp(f"{day} 04:00", tz=ad.NY)
    end = pd.Timestamp(f"{day} 20:00", tz=ad.NY)
    stored = 0
    done = _load_done(store, day)
    complete = session_complete(day, now=now)
    for symbol in WATCH:
        if symbol in done and complete:
            continue
        cursor = start
        while cursor < end:
            nxt = min(cursor + pd.Timedelta(minutes=10), end)
            params = {"start": ad._iso(cursor), "end": ad._iso(nxt), "limit": 10000, "feed": "sip"}
            chunk_prints = []
            with dark_budget_kind():
                for page in ad._paged(f"{ad.BASE}/{symbol}/trades", params, "trades"):
                    acquire_dark_budget()
                    for tr in page or []:
                        if tr.get("x") != ad.OFF_EXCHANGE:
                            continue
                        # 作废/更正仍入库，页面显示 ? 和原因，不丢 ≥$1M 单
                        ts = pd.Timestamp(tr["t"])
                        ns = int(ts.tz_convert("UTC").value)
                        if not sip_history_ready(ns, now_ns=now_ns):
                            continue
                        price, size = float(tr["p"]), float(tr["s"])
                        if price * size < 1_000_000:
                            continue
                        chunk_prints.append({"symbol": symbol, "ticker": symbol, "ns": ns, "price": price, "size": size,
                                             "notional": price * size, "conditions": tr.get("c") or [],
                                             "trade_id": str(tr.get("i") or ""), "when": "",
                                             "u": tr.get("u"), "void": str(tr.get("u") or "").lower() in ("canceled", "cancelled", "incorrect", "corrected")})
            if chunk_prints:
                labeled = _label_group(symbol, chunk_prints, allow_network=True)
                for row in labeled:
                    row["conditions"] = row.get("conditions") if isinstance(row.get("conditions"), str) else "".join(row.get("conditions") or [])
                stored += dpim_store.merge_prints(store, day, labeled)
            cursor = nxt
        if complete:
            _mark_done(store, day, symbol)
    return {"day": day, "stored": stored, "aggregates": dpim_store.aggregates(store, day)}


if __name__ == "__main__":
    raise SystemExit(main())
