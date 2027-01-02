"""Compute process: direction, large-order index, and page snapshot.

Reads the collector spool from a saved byte offset. Does not receive market
data and does not serve HTTP. Under overload it still writes every large
order, and defers lower-priority aggregates so the collector and UI stay free.
Observation only. PRODUCTION_WEIGHT stays 0.0.
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant_lab.kanpan_direction import classify_dark, classify_option
from quant_lab.kanpan_runtime import (
    COMPUTE_BACKLOG_SHED,
    SNAPSHOT_PAGE,
    append_jsonl,
    atomic_write_json,
    data_root,
    snapshot_path,
    spool_path,
    store_path,
    write_heartbeat,
)
from quant_lab.kanpan_store import (
    all_dark_payloads,
    all_option_payloads,
    connect,
    count_dark,
    count_options,
    page_dark,
    page_options,
    upsert_dark,
    upsert_option,
)
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0
ET = ZoneInfo("America/New_York")


def _offset_path(day: str, root: Path | None) -> Path:
    return data_root(root) / "compute" / f"{day}.offset"


def _read_offset(day: str, root: Path | None) -> int:
    try:
        return int(_offset_path(day, root).read_text(encoding="utf-8").strip() or "0")
    except Exception:
        return 0


def _write_offset(day: str, root: Path | None, offset: int) -> None:
    path = _offset_path(day, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(int(offset)), encoding="utf-8")


def _page_id(row: dict) -> int:
    try:
        value = int(row.get("id"))
    except (TypeError, ValueError):
        value = 0
    if value > 0:
        return value
    # Stable positive id when the row did not come from SQLite rowid.
    text = str(row.get("event_key") or "")
    return (sum((i + 1) * ord(ch) for i, ch in enumerate(text)) % 900_000_000) + 1


def _display_option(row: dict) -> dict:
    ts = int(row.get("ts_ns") or row.get("ns") or 0)
    when = ""
    if ts:
        when = datetime.fromtimestamp(ts / 1_000_000_000, ET).strftime("%H:%M:%S")
    right = row.get("right") or ""
    symbol = str(row.get("symbol") or "")
    leg = {
        "symbol": symbol,
        "right": right,
        "price": row.get("price"),
        "size": row.get("size"),
        "bid": row.get("bid"),
        "ask": row.get("ask"),
        "quote_ts": row.get("quote_ts"),
        "quote_lag_ms": row.get("quote_lag_ms"),
    }
    return {
        "id": _page_id(row),
        "event_key": row.get("event_key"),
        "ns": ts,
        "time": when,
        "ticker": row.get("ticker") or row.get("underlying"),
        "name": row.get("name") or symbol,
        "name_en": symbol,
        "lean": "",
        "side": row.get("side"),
        "multi": bool(row.get("multi")),
        "money": row.get("money") or row.get("premium"),
        "ultra": 1 if float(row.get("money") or row.get("premium") or 0) >= 10_000_000 else 0,
        "legs": [leg],
        "bid": row.get("bid"),
        "ask": row.get("ask"),
        "quote_ts": row.get("quote_ts"),
        "quote_lag_ms": row.get("quote_lag_ms"),
        "quote_source": row.get("quote_source"),
        "direction": row.get("direction"),
        "ocim_direction": row.get("ocim_direction"),
        "flow": row.get("flow") or {"tier": "unk", "badge": "?"},
        "line": symbol,
    }


def _display_dark(row: dict) -> dict:
    ts = int(row.get("ts_ns") or row.get("ns") or 0)
    clock = datetime.fromtimestamp(ts / 1_000_000_000, ET).strftime("%H:%M:%S") if ts else ""
    from quant_lab.dark_quote_label import when_from_ns
    return {
        "id": _page_id(row),
        "event_key": row.get("event_key"),
        "ns": ts,
        "time": clock,
        "when": when_from_ns(ts) if ts else "",
        "ticker": row.get("ticker") or row.get("symbol"),
        "price": row.get("price"),
        "size": row.get("size"),
        "money": row.get("money"),
        "side": row.get("side"),
        "direction": row.get("direction"),
        "dark": row.get("dark") or {"dir": "unk", "badge": "?"},
        "bid": row.get("bid"),
        "ask": row.get("ask"),
        "quote_ts": row.get("quote_ts"),
        "conditions": row.get("conditions") or [],
        "trade_id": row.get("trade_id"),
        "reason": row.get("reason") or "",
        "reason_zh": row.get("reason_zh") or "",
        "dpim": row.get("dpim"),
    }


def migrate_jsonl(day: str, root: Path | None, conn) -> int:
    """Read existing shards. Never delete, truncate, or rewrite them."""
    base = data_root(root)
    added = 0
    folders = [base / "ocim01" / day, base / "dark" / day, base / "nbbo" / day]
    files: list[Path] = []
    for folder in folders:
        if folder.is_dir():
            files.extend(sorted(path for path in folder.iterdir() if path.is_file() and ".jsonl" in path.name))
        elif folder.is_file():
            files.append(folder)
    # Flat dark sidecars are named by day. Do not glob every day into today's DB.
    dark_file = base / "dark" / f"{day}.jsonl"
    if dark_file.is_file():
        files.append(dark_file)
    dark_root = base / "dark"
    if dark_root.is_dir():
        files.extend(sorted(dark_root.glob(f"*{day}*.jsonl")))
    seen_files = set()
    for path in files:
        if path in seen_files or not path.is_file():
            continue
        seen_files.add(path)
        try:
            from quant_lab.live_record_io import load_path
            records = load_path(path)
        except Exception:
            records = []
        for rec in records:
                if not isinstance(rec, dict):
                    continue
                if rec.get("kind") == "dark" or rec.get("ticker") and rec.get("money") and not rec.get("symbol"):
                    row = classify_dark(_normalize_dark(rec, day))
                    upsert_dark(conn, row)
                    added += 1
                    continue
                symbol = rec.get("symbol") or rec.get("contract")
                if not symbol:
                    continue
                premium = rec.get("premium") or rec.get("money")
                try:
                    premium_f = float(premium or 0)
                except (TypeError, ValueError):
                    premium_f = 0.0
                if premium_f <= 0:
                    try:
                        premium_f = float(rec.get("price") or 0) * float(rec.get("size") or 0) * 100.0
                    except (TypeError, ValueError):
                        premium_f = 0.0
                if premium_f < 200_000:
                    continue
                row = classify_option(_normalize_option(rec, premium_f, day))
                upsert_option(conn, row)
                added += 1
    return added


def _option_event_key(symbol, ns, price, size, trade_id) -> str:
    try:
        size_n = int(float(size or 0))
    except (TypeError, ValueError):
        size_n = 0
    try:
        price_n = float(price or 0)
    except (TypeError, ValueError):
        price_n = 0.0
    return "|".join(str(x) for x in (symbol or "", int(ns or 0), price_n, size_n, trade_id or ""))


def _normalize_option(rec: dict, premium: float, day: str = "") -> dict:
    from quant_lab.kanpan_collector import event_ns
    ts = event_ns(rec, str(rec.get("day") or day or ""))
    key = rec.get("event_key") or _option_event_key(rec.get("symbol") or rec.get("contract"), ts, rec.get("price"), rec.get("size"), rec.get("trade_id"))
    return {
        "event_key": str(key),
        "symbol": rec.get("symbol") or rec.get("contract"),
        "underlying": rec.get("underlying") or rec.get("ticker"),
        "ticker": rec.get("ticker") or rec.get("underlying"),
        "ts_ns": ts,
        "ns": ts,
        "price": rec.get("price"),
        "size": rec.get("size"),
        "premium": premium,
        "money": premium,
        "bid": rec.get("bid"),
        "ask": rec.get("ask"),
        "quote_ts": rec.get("quote_ts"),
        "quote_lag_ms": rec.get("quote_lag_ms") or rec.get("quote_age_ms"),
        "quote_source": rec.get("quote_source"),
        "trade_id": rec.get("trade_id"),
        "multi": bool(rec.get("multi")),
        "right": rec.get("right"),
    }


def _normalize_dark(rec: dict, day: str = "") -> dict:
    from quant_lab.kanpan_collector import event_ns
    ts = event_ns(rec, str(rec.get("day") or day or ""))
    symbol = rec.get("symbol") or rec.get("ticker")
    key = rec.get("event_key") or f"dark|{symbol}|{ts}|{rec.get('price')}|{rec.get('size')}"
    return {
        "event_key": str(key),
        "symbol": symbol,
        "ticker": symbol,
        "ts_ns": ts,
        "ns": ts,
        "price": rec.get("price"),
        "size": rec.get("size"),
        "money": rec.get("money"),
        "bid": rec.get("bid"),
        "ask": rec.get("ask"),
        "quote_ts": rec.get("quote_ts"),
        "trade_id": rec.get("trade_id") or rec.get("成交编号") or "",
        "side": rec.get("side"),
        "direction": rec.get("direction"),
    }


def _feed_status_text() -> str:
    """Same free-tier sentence the live page shows. Paid tier stays blank."""
    raw = os.environ.get("SQRC_ALPACA_TIER", "free").strip().lower()
    if raw in {"paid", "plus", "algo", "sip", "opra"}:
        return ""
    return "免费档 / 延迟行情（股票 IEX，期权 indicative，SIP 仅 15 分钟前）"


def _session_closed(day: str) -> bool:
    """Holiday, weekend, or outside the regular session. Intraday does not fall back."""
    from datetime import datetime as dt
    from quant_lab.m01_m02_report import NYSE_HOLIDAYS

    now = dt.now(ET)
    if day in NYSE_HOLIDAYS or dt.strptime(day, "%Y-%m-%d").weekday() >= 5:
        return True
    if now.strftime("%Y-%m-%d") != day:
        return True
    minutes = now.hour * 60 + now.minute
    return minutes < 9 * 60 + 30 or minutes >= 16 * 60


def _prior_data_days(day: str, data: Path | None) -> list[str]:
    found: set[str] = set()
    index = data_root(data) / "index"
    if index.is_dir():
        found.update(path.stem for path in index.glob("20*.sqlite") if path.stem < day)
    repo = Path(__file__).resolve().parents[1]
    for box in ("option_trades", "darkpool_trades"):
        for folder in (repo / "data" / box, data_root(data) / box):
            if folder.is_dir():
                found.update(path.stem for path in folder.glob("20*.csv") if path.stem < day)
    spool = data_root(data) / "spool"
    if spool.is_dir():
        found.update(path.name for path in spool.iterdir() if path.is_dir() and path.name < day)
    for folder_name in ("dark", "nbbo"):
        folder = data_root(data) / folder_name
        if folder.is_dir():
            found.update(path.stem for path in folder.glob("20*.jsonl") if path.stem < day)
            found.update(path.name for path in folder.iterdir() if path.is_dir() and path.name < day)
    return sorted(found, reverse=True)


def _index_sidecars(conn, day: str, data: Path | None) -> None:
    """Index dark/*.jsonl and nbbo/*.jsonl large orders. Do not require ocim01."""
    from quant_lab.live_record_io import load_sidecar
    from quant_lab.live_monitor import dark_pool_large_order_threshold, option_large_order_threshold, option_underlying

    root = data_root(data)
    dark_path = root / "dark" / f"{day}.jsonl"
    try:
        rows = load_sidecar(dark_path) if dark_path.exists() or (root / "dark" / day).exists() else []
    except Exception:
        rows = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        money = float(row.get("money") or float(row.get("price") or 0) * float(row.get("size") or 0))
        if money < dark_pool_large_order_threshold(row.get("ticker")):
            continue
        from quant_lab.kanpan_collector import event_ns
        ns = event_ns(row, day)
        key = str(row.get("event_key") or f"dark|{row.get('ticker')}|{ns}|{row.get('price')}|{row.get('size')}")
        upsert_dark(conn, {
            "event_key": key, "symbol": row.get("ticker"), "ticker": row.get("ticker"),
            "ts_ns": ns, "ns": ns, "price": row.get("price"),
            "size": row.get("size"), "money": money, "direction": row.get("direction") or row.get("side"),
            "side": row.get("side"), "bid": row.get("bid"), "ask": row.get("ask"), "quote_ts": row.get("quote_ts"),
            "trade_id": row.get("trade_id"), "prev": row.get("prev"), "tick_side": row.get("tick_side"),
        })
    nbbo_path = root / "nbbo" / f"{day}.jsonl"
    try:
        quotes = load_sidecar(nbbo_path) if nbbo_path.exists() or (root / "nbbo" / day).exists() else []
    except Exception:
        quotes = []
    for row in quotes:
        if not isinstance(row, dict):
            continue
        symbol = str(row.get("symbol") or "")
        try:
            premium = float(row.get("premium") or float(row.get("price") or 0) * float(row.get("size") or 0) * 100.0)
        except (TypeError, ValueError):
            continue
        ticker = option_underlying(symbol) or symbol
        if not symbol or premium < option_large_order_threshold(ticker):
            continue
        from quant_lab.kanpan_collector import event_ns
        opt_ns = event_ns(row, day)
        key = str(row.get("event_key") or _option_event_key(symbol, opt_ns, row.get("price"), row.get("size"), row.get("trade_id")))
        upsert_option(conn, {
            "event_key": key, "symbol": symbol, "underlying": ticker, "ticker": ticker,
            "ts_ns": opt_ns, "price": row.get("price"), "size": row.get("size"),
            "premium": premium, "bid": row.get("bid"), "ask": row.get("ask"),
            "quote_ts": row.get("quote_ts"), "direction": row.get("direction"),
        })


def _fill_from_private_archive(conn, day: str, data: Path | None) -> None:
    """Fill a partial local day from the same private archive tape.sync() reads."""
    if os.environ.get("SQRC_KANPAN_REPLAY", "").strip() == "1":
        return
    try:
        import live_window as lw
        from quant_lab import live_tape as lt
    except Exception:
        return
    root = data_root(data)
    tape = lt.Tape(lw.dark_names())
    tape.set_watchlist(lw.current_watchlist())
    tape.replay_history = True
    tape._allow_rest_snapshot = False
    tape.nbbo_dir = root / "nbbo"
    tape.dark_dir = root / "dark"
    bounds = lw._history_bounds(day)
    tape.reset_stock(day, bounds)
    tape.reset_option(day, bounds)
    lw.attach_private_archive(tape)
    tape.restore_option_prints_from_nbbo(day)
    try:
        tape.sync()
        tape.combine()
        tape.persist_reconciled()
    except Exception:
        return
    for row in tape.options.all():
        symbol = str(row.get("symbol") or "")
        ns = row.get("ns")
        if not symbol or ns is None:
            continue
        premium = float(row.get("money") or 0)
        key = _option_event_key(symbol, int(ns), row.get("price"), row.get("size"), row.get("trade_id"))
        upsert_option(conn, {
            "event_key": key, "symbol": symbol, "underlying": row.get("ticker"), "ticker": row.get("ticker"),
            "ts_ns": int(ns), "price": row.get("price"), "size": row.get("size"), "premium": premium,
            "bid": (row.get("q") or [None, None])[0], "ask": (row.get("q") or [None, None])[1],
            "quote_ts": row.get("quote_ts"), "direction": row.get("direction"),
        })


def _fallback_snapshot(day: str, data: Path | None, shed: bool) -> dict | None:
    if not _session_closed(day):
        return None
    for prev in _prior_data_days(day, data):
        from datetime import datetime as dt
        from quant_lab.m01_m02_report import _is_trading_day
        try:
            if not _is_trading_day(dt.strptime(prev, "%Y-%m-%d").date()):
                continue
        except Exception:
            continue
        conn = None
        try:
            path = store_path(prev, data)
            if path.is_file():
                conn = connect(prev, data)
            else:
                conn = connect(prev, data)
                migrate_jsonl(prev, data, conn)
            if conn is None:
                continue
            _index_sidecars(conn, prev, data)
            _fill_from_private_archive(conn, prev, data)
            if count_options(conn) <= 0 and count_dark(conn) <= 0:
                continue
            doc = build_snapshot(conn, prev, shed=shed)
            doc["day"] = day
            doc["option_day"] = day
            doc["option_fallback_day"] = prev
            doc["dark_fallback_day"] = prev
            doc["dark_sync"] = f"显示上一交易日 {prev}"
            doc["option_sync"] = f"显示上一交易日 {prev}"
            doc["feed_status"] = _feed_status_text()
            doc["live"] = False
            doc["option_live"] = False
            return doc
        except Exception:
            continue
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
    return None


def build_snapshot(conn, day: str, *, shed: bool) -> dict:
    # /data keeps the same full displayed list the page already expects.
    # The read is an indexed time-ordered query, and the UI process only
    # serves the bytes compute already wrote.
    options = [_display_option(row) for row in page_options(conn, limit=20_000)]
    dark = [_display_dark(row) for row in page_dark(conn, limit=20_000)]
    # Full-day counts come from the index. The page list is a window.
    option_count = count_options(conn)
    dark_count = count_dark(conn)
    totals = []
    dark_totals = []
    if not shed:
        totals = _option_totals(conn)
        dark_totals = _dark_totals(conn)
    now = datetime.now(ET)
    session_live = not _session_closed(day) and not _session_closed(now.strftime("%Y-%m-%d"))
    return {
        "day": day,
        "option_day": day,
        "now": now.strftime("%H:%M:%S"),
        "live": session_live,
        "options": options,
        "dark": dark,
        "option_total": totals,
        "dark_total": dark_totals,
        "option_count": option_count,
        "dark_count": dark_count,
        "option_rows": option_count,
        "option_index_ok": True,
        "option_live": session_live,
        "errors": [],
        "flow": _flow_from_rows(options),
        "dark_flow": _dark_flow_from_rows(dark),
        "watchlist": _watchlist(),
        "aggregates_deferred": bool(shed),
        "version": "",
        "top": options[:8],
        "index": 0,
        "lag": None,
        "option_sync": "split",
        "dark_sync": "split",
        "option_ready": True,
        "dark_ready": True,
        "stale": False,
        "option_fallback_day": "",
        "dark_fallback_day": "",
        "feed_status": _feed_status_text(),
        "market_bar": [],
        "market_sentiment": {},
        "crypto": {},
        "oi_walls": {},
        "gex_walls": {},
    }


def _watchlist() -> list[str]:
    try:
        import live_window as lw
        return list(lw.current_watchlist())
    except Exception:
        return []


def _flow_from_rows(options: list[dict]) -> dict:
    bull = sum(float(row.get("premium") or row.get("money") or 0) for row in options if row.get("direction") == "BULL")
    bear = sum(float(row.get("premium") or row.get("money") or 0) for row in options if row.get("direction") == "BEAR")
    return {"tide": {"bull": bull, "bear": bear}, "history": [], "top_inflow": [], "top_outflow": []}


def _dark_flow_from_rows(dark: list[dict]) -> dict:
    buy = sum(float(row.get("money") or 0) for row in dark if row.get("direction") == "BUY")
    sell = sum(float(row.get("money") or 0) for row in dark if row.get("direction") == "SELL")
    mid = sum(float(row.get("money") or 0) for row in dark if row.get("direction") == "MID")
    unk = sum(float(row.get("money") or 0) for row in dark if row.get("direction") in {None, "", "?"})
    return {"tide": {"buy": buy, "sell": sell}, "history": [], "totals": {"buy": buy, "sell": sell, "mid": mid, "unk": unk}}


def _option_totals(conn) -> list[dict]:
    rows = conn.execute(
        """
        SELECT underlying,
               COUNT(*) AS n,
               SUM(premium) AS money,
               SUM(CASE WHEN direction='BULL' THEN premium ELSE 0 END) AS bull,
               SUM(CASE WHEN direction='BEAR' THEN premium ELSE 0 END) AS bear,
               SUM(CASE WHEN direction='NEUT' THEN premium ELSE 0 END) AS pin,
               SUM(CASE WHEN direction='?' OR direction IS NULL THEN premium ELSE 0 END) AS unk
        FROM option_large
        GROUP BY underlying
        ORDER BY money DESC
        """
    )
    out = []
    for row in rows:
        out.append({
            "ticker": row["underlying"],
            "n": row["n"],
            "money": row["money"] or 0,
            "bull": row["bull"] or 0,
            "bear": row["bear"] or 0,
            "pin": row["pin"] or 0,
            "unk": row["unk"] or 0,
            "mid": 0,
            "combo": 0,
            "ultra": 0,
        })
    return out


def _dark_totals(conn) -> list[dict]:
    rows = conn.execute(
        """
        SELECT symbol,
               COUNT(*) AS n,
               SUM(money) AS money,
               SUM(CASE WHEN direction='BUY' THEN money ELSE 0 END) AS bull,
               SUM(CASE WHEN direction='SELL' THEN money ELSE 0 END) AS bear,
               SUM(CASE WHEN direction='MID' THEN money ELSE 0 END) AS mid,
               SUM(CASE WHEN direction='?' OR direction IS NULL THEN money ELSE 0 END) AS unk
        FROM dark_large
        GROUP BY symbol
        ORDER BY money DESC
        """
    )
    return [{
        "ticker": row["symbol"],
        "n": row["n"],
        "money": row["money"] or 0,
        "bull": row["bull"] or 0,
        "bear": row["bear"] or 0,
        "pin": 0,
        "unk": row["unk"] or 0,
        "mid": row["mid"] or 0,
        "combo": 0,
        "ultra": 0,
    } for row in rows]


def _open_store(day: str, data: Path | None):
    try:
        return connect(day, data)
    except Exception:
        return None


def _snapshot_from_jsonl(day: str, data: Path | None, shed: bool) -> dict:
    """#404 section 5: a locked or corrupt index falls back to the jsonl spool."""
    options, dark = [], []
    path = spool_path(day, data)
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            if rec.get("kind") == "dark":
                dark.append(classify_dark(rec))
            else:
                options.append(classify_option(rec))
    for index, row in enumerate(options, start=1):
        row["id"] = index
    for index, row in enumerate(dark, start=1):
        row["id"] = index
    now = datetime.now(ET)
    return {
        "day": day, "option_day": day, "now": now.strftime("%H:%M:%S"),
        "live": not _session_closed(day),
        "options": options[-SNAPSHOT_PAGE:], "dark": dark[-SNAPSHOT_PAGE:],
        "option_total": [], "dark_total": [],
        "option_count": len(options), "dark_count": len(dark), "option_rows": len(options),
        "option_index_ok": False, "option_live": not _session_closed(day), "errors": ["sqlite fallback to jsonl"],
        "flow": _flow_from_rows(options), "dark_flow": _dark_flow_from_rows(dark),
        "watchlist": _watchlist(), "aggregates_deferred": bool(shed), "version": "",
        "top": options[-8:], "index": 0, "lag": None, "option_sync": "jsonl", "dark_sync": "jsonl",
        "option_ready": True, "dark_ready": True, "stale": False,
        "option_fallback_day": "", "dark_fallback_day": "", "feed_status": _feed_status_text(),
        "market_bar": [], "market_sentiment": {}, "crypto": {}, "oi_walls": {}, "gex_walls": {},
        "store": "jsonl",
    }


_LAST_SNAP = {"key": None}


def _write_snapshot(conn, day: str, data: Path | None, shed: bool) -> None:
    try:
        doc = build_snapshot(conn, day, shed=shed) if conn is not None else _snapshot_from_jsonl(day, data, shed)
    except Exception:
        doc = _snapshot_from_jsonl(day, data, shed)
    if int(doc.get("option_count") or 0) <= 0 and int(doc.get("dark_count") or 0) <= 0:
        fallback = _fallback_snapshot(day, data, shed)
        if fallback is not None:
            doc = fallback
    calendar = datetime.now(ET).strftime("%Y-%m-%d")
    if _session_closed(day) or _session_closed(calendar):
        # A weekend, holiday, or closed session is not live, even when today's
        # index still holds rows carried over from the prior session.
        doc["live"] = False
        doc["option_live"] = False
        if (
            os.environ.get("SQRC_KANPAN_REPLAY", "").strip() != "1"
            and not doc.get("option_fallback_day")
        ):
            from quant_lab.m01_m02_report import last_completed_trading_day
            doc["option_fallback_day"] = last_completed_trading_day(datetime.now(ET)).isoformat()
            doc["dark_fallback_day"] = doc["option_fallback_day"]
    doc["feed_status"] = _feed_status_text()
    # `now` changes every loop. Rewriting the snapshot for the clock alone makes
    # the UI rebuild and reserialize the whole page several times a second.
    key = (doc.get("option_count"), doc.get("dark_count"), doc.get("store"), shed,
           doc.get("option_fallback_day"), doc.get("dark_fallback_day"), doc.get("feed_status"))
    if key == _LAST_SNAP["key"] and snapshot_path(data).is_file():
        return
    _LAST_SNAP["key"] = key
    atomic_write_json(snapshot_path(data), doc)


def run_compute(day: str, root: str = "", stop_file: str = "") -> None:
    data = Path(root) if root else None
    if data is not None:
        os.environ["SQRC_KANPAN_DATA"] = str(data)
    conn = _open_store(day, data)
    if conn is not None:
        try:
            migrate_jsonl(day, data, conn)
        except Exception:
            conn = None
    offset = _read_offset(day, data)
    stop = Path(stop_file) if stop_file else None
    last_beat = 0.0
    last_snap = 0.0
    shed_count = 0
    processed = 0
    spool = spool_path(day, data)
    while True:
        if stop is not None and stop.exists():
            break
        batch = []
        if spool.is_file():
            with spool.open("r", encoding="utf-8") as fh:
                fh.seek(offset)
                while len(batch) < 500:
                    line = fh.readline()
                    if not line:
                        break
                    if not line.endswith("\n"):
                        break
                    offset = fh.tell()
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(rec, dict):
                        batch.append(rec)
        backlog = 0
        if spool.is_file():
            try:
                backlog = max(0, spool.stat().st_size - offset)
            except OSError:
                backlog = 0
        shed = backlog > COMPUTE_BACKLOG_SHED * 200 or len(batch) >= 500
        if shed:
            shed_count += 1
        if conn is None:
            conn = _open_store(day, data)
        if conn is not None and batch:
            try:
                conn.execute("BEGIN")
                for rec in batch:
                    if rec.get("kind") == "dark":
                        upsert_dark(conn, classify_dark(rec))
                    else:
                        upsert_option(conn, classify_option(rec))
                    processed += 1
                conn.execute("COMMIT")
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except Exception:
                    pass
                try:
                    conn.close()
                except Exception:
                    pass
                conn = None
        elif batch:
            processed += len(batch)
        if batch:
            _write_offset(day, data, offset)
        now = time.time()
        if batch or now - last_snap >= 0.25:
            _write_snapshot(conn, day, data, shed=shed and bool(batch))
            last_snap = now
        if now - last_beat >= 0.5:
            write_heartbeat(
                "compute",
                {
                    "day": day,
                    "processed": processed,
                    "option_count": count_options(conn) if conn is not None else 0,
                    "dark_count": count_dark(conn) if conn is not None else 0,
                    "store": "sqlite" if conn is not None else "jsonl",
                    "shed": shed_count,
                    "offset": offset,
                },
                data,
            )
            last_beat = now
        if not batch:
            time.sleep(0.02)
    _write_snapshot(conn, day, data, shed=False)
    write_heartbeat("compute", {"day": day, "processed": processed, "stopped": True}, data)
    if conn is not None:
        conn.close()


def restore_counts(day: str, root: Path | None = None) -> tuple[int, int]:
    conn = connect(day, root)
    try:
        migrate_jsonl(day, root, conn)
        return count_options(conn), count_dark(conn)
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--day", required=True)
    parser.add_argument("--root", default="")
    parser.add_argument("--stop-file", default="")
    parser.add_argument("--kanpan-role", default="compute")
    parser.add_argument("--kanpan-app", default="")
    args = parser.parse_args(argv)
    from quant_lab.kanpan_runtime import watch_parent
    watch_parent()
    run_compute(args.day, args.root, args.stop_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
