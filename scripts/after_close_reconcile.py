"""After the close: merge missing large option and dark-pool prints from Alpaca history.

MERGE ONLY. Never overwrite, shorten, or delete existing day files. Dedupe by
trade id, then by (symbol, timestamp, price, size). Direction follows #401:
BULL / BEAR / NEUT / ?. Quote must be within 1.5s before the trade; otherwise
'?'. '?' is excluded from totals and the unknown share is stated.

Keys come from APCA_API_KEY_ID / APCA_API_SECRET_KEY and are never printed.
Raw ticks stay on the local machine; this script writes derived large-order
rows only. Observation only. Not investment advice. PRODUCTION_WEIGHT = 0.0.

  python scripts/after_close_reconcile.py --day 2026-12-31
"""
from __future__ import annotations

import argparse
import json
import sys
from bisect import bisect_right
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab.live_monitor import (  # noqa: E402
    dark_pool_large_order_threshold,
    dark_pool_unusual_threshold,
    option_large_order_threshold,
    option_unusual_threshold,
)
from quant_lab.live_record_io import append_day_records, iter_day_records, wait_compress  # noqa: E402
from quant_lab.market_data import get_adapter  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402
from quant_lab.option_flow import OCC  # noqa: E402
from quant_lab.option_sides import trade_ns  # noqa: E402

assert PRODUCTION_WEIGHT == 0.0

ET = ZoneInfo("America/New_York")
WATCHLIST = ("QQQ", "SPY", "IWM", "TSLA", "SPCX", "SPX", "MU", "GOOGL", "NVDA", "AVGO", "VST", "SMH")
QUOTE_MAX_AGE_NS = 1_500_000_000
BUY_POS = 0.60
SELL_POS = 0.40
OFF_EXCHANGE = "D"
OPTION_ROOTS = {
    "SPX": ("SPX", "SPXW"),
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Merge missing after-close large orders. Never shrinks files.")
    p.add_argument("--day", required=True, help="Session date YYYY-MM-DD")
    p.add_argument("--data-root", default=str(ROOT / "data" / "live_window"))
    p.add_argument("--symbols", default=" ".join(WATCHLIST))
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def session_bounds(day: str):
    start = datetime.fromisoformat(f"{day}T09:30:00").replace(tzinfo=ET)
    end = datetime.fromisoformat(f"{day}T16:15:00").replace(tzinfo=ET)
    dark_start = datetime.fromisoformat(f"{day}T04:00:00").replace(tzinfo=ET)
    dark_end = datetime.fromisoformat(f"{day}T20:00:00").replace(tzinfo=ET)
    return start, end, dark_start, dark_end


def trade_id_of(row: dict) -> str:
    for key in ("trade_id", "i", "id"):
        value = row.get(key)
        if value not in (None, ""):
            return str(value)
    return ""


def print_key(symbol, ns, price, size, trade_id="") -> tuple:
    tid = str(trade_id or "")
    if tid:
        return ("id", str(symbol), tid)
    return ("ts", str(symbol), int(ns), round(float(price), 8), int(float(size)))


def existing_keys(directory: Path, day: str) -> set[tuple]:
    keys: set[tuple] = set()
    if not directory.exists():
        return keys
    try:
        wait_compress(timeout=2.0)
    except Exception:
        pass
    for rec in iter_day_records(directory, day):
        if not isinstance(rec, dict):
            continue
        symbol = rec.get("symbol") or rec.get("ticker")
        ns = rec.get("execution_ts") or rec.get("ns")
        price = rec.get("price")
        size = rec.get("size")
        if not symbol or ns is None or price is None or size is None:
            continue
        keys.add(print_key(symbol, ns, price, size, trade_id_of(rec)))
        keys.add(print_key(symbol, ns, price, size, ""))
    return keys


def quote_index(quotes: list[dict]) -> dict[str, list[tuple[int, float, float]]]:
    by: dict[str, list[tuple[int, float, float]]] = {}
    for row in quotes:
        symbol = str(row.get("symbol") or "")
        bid = row.get("bp", row.get("bid"))
        ask = row.get("ap", row.get("ask"))
        stamp = row.get("t") or row.get("quote_ts")
        if not symbol or bid is None or ask is None or stamp is None:
            continue
        try:
            ns = int(stamp) if isinstance(stamp, (int, float)) and int(stamp) > 10**12 else trade_ns(stamp)
            bid_f, ask_f = float(bid), float(ask)
        except (TypeError, ValueError):
            continue
        if not (bid_f >= 0 and ask_f > bid_f):
            continue
        by.setdefault(symbol, []).append((int(ns), bid_f, ask_f))
    for symbol, rows in by.items():
        rows.sort()
        by[symbol] = rows
    return by


def quote_before(index: dict[str, list[tuple[int, float, float]]], symbol: str, trade_ns_value: int):
    rows = index.get(symbol) or []
    if not rows:
        return None
    stamps = [r[0] for r in rows]
    i = bisect_right(stamps, int(trade_ns_value)) - 1
    if i < 0:
        return None
    q_ns, bid, ask = rows[i]
    if q_ns > trade_ns_value:
        return None
    if trade_ns_value - q_ns > QUOTE_MAX_AGE_NS:
        return None
    return bid, ask, q_ns


def position(price: float, bid: float, ask: float) -> float | None:
    try:
        width = float(ask) - float(bid)
        if width <= 0:
            return None
        return (float(price) - float(bid)) / width
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def option_direction(right: str, price, bid, ask) -> str:
    pos = position(price, bid, ask)
    if pos is None:
        return "?"
    if pos >= BUY_POS:
        aggressor = "buy"
    elif pos <= SELL_POS:
        aggressor = "sell"
    else:
        return "NEUT"
    right = str(right or "").upper()[:1]
    if aggressor == "buy":
        return "BULL" if right == "C" else "BEAR"
    return "BEAR" if right == "C" else "BULL"


def dark_direction(price, bid, ask) -> str:
    pos = position(price, bid, ask)
    if pos is None:
        return "?"
    if pos >= BUY_POS:
        return "BULL"
    if pos <= SELL_POS:
        return "BEAR"
    return "NEUT"


def option_right(symbol: str) -> str:
    matched = OCC.match(str(symbol or ""))
    return matched[3] if matched else ""


def option_underlying_of(symbol: str) -> str:
    matched = OCC.match(str(symbol or ""))
    if not matched:
        return str(symbol or "").upper()
    root = matched[1]
    return "SPX" if root in {"SPX", "SPXW"} else root


def summarize(rows: list[dict]) -> dict:
    known = [r for r in rows if r.get("direction") in {"BULL", "BEAR", "NEUT"}]
    unknown = [r for r in rows if r.get("direction") not in {"BULL", "BEAR", "NEUT"}]
    totals = {"BULL": 0.0, "BEAR": 0.0, "NEUT": 0.0}
    for row in known:
        totals[row["direction"]] += float(row.get("premium") or row.get("money") or 0.0)
    n = len(rows)
    return {
        "n": n,
        "known_n": len(known),
        "unknown_n": len(unknown),
        "unknown_share": (len(unknown) / n) if n else 0.0,
        "totals_excluding_unknown": totals,
    }


def merge_missing(directory: Path, day: str, rows: list[dict], *, dry_run: bool) -> int:
    have = existing_keys(directory, day)
    fresh = []
    for row in rows:
        symbol = row.get("symbol") or row.get("ticker")
        ns = row.get("execution_ts") or row.get("ns")
        key_id = print_key(symbol, ns, row.get("price"), row.get("size"), trade_id_of(row))
        key_ts = print_key(symbol, ns, row.get("price"), row.get("size"), "")
        if key_id in have or key_ts in have:
            continue
        fresh.append(row)
        have.add(key_id)
        have.add(key_ts)
    if dry_run or not fresh:
        return len(fresh)
    directory.mkdir(parents=True, exist_ok=True)
    append_day_records(directory, day, fresh)
    return len(fresh)


def reconcile_day(day: str, data_root: Path, symbols: list[str], *, adapter=None, dry_run: bool = False) -> dict:
    adapter = adapter or get_adapter()
    start, end, dark_start, dark_end = session_bounds(day)
    underlyings = []
    for raw in symbols:
        ticker = str(raw).strip().upper()
        if ticker:
            underlyings.extend(OPTION_ROOTS.get(ticker, (ticker,)))
    underlyings = list(dict.fromkeys(underlyings))
    contracts = []
    if hasattr(adapter, "option_contracts_for_underlyings"):
        contracts = adapter.option_contracts_for_underlyings(underlyings, day)
    option_trades = adapter.historical_trades(contracts, start, end, kind="option") if contracts else []
    option_quotes = adapter.historical_quotes(contracts, start, end, kind="option") if contracts else []
    stock_names = [s for s in symbols if s != "SPX"]
    stock_trades = adapter.historical_trades(stock_names, dark_start, dark_end, kind="stock")
    stock_quotes = adapter.historical_quotes(stock_names, dark_start, dark_end, kind="stock")
    opt_q = quote_index(option_quotes)
    stk_q = quote_index(stock_quotes)

    option_rows = []
    for trade in option_trades:
        symbol = str(trade.get("symbol") or "")
        price, size = trade.get("p", trade.get("price")), trade.get("s", trade.get("size"))
        stamp = trade.get("t") or trade.get("time")
        if not symbol or price is None or size is None or stamp is None:
            continue
        premium = float(price) * float(size) * 100.0
        floor = option_large_order_threshold(symbol)
        if premium < floor:
            continue
        ns = trade_ns(stamp) if not isinstance(stamp, (int, float)) else int(stamp)
        quoted = quote_before(opt_q, symbol, ns)
        if quoted is None:
            direction = "?"
            bid = ask = q_ns = None
        else:
            bid, ask, q_ns = quoted
            direction = option_direction(option_right(symbol), price, bid, ask)
        option_rows.append({
            "symbol": symbol,
            "underlying": option_underlying_of(symbol),
            "execution_ts": int(ns),
            "price": float(price),
            "size": int(float(size)),
            "premium": premium,
            "trade_id": trade_id_of(trade) or None,
            "exchange": trade.get("x") or trade.get("exchange") or "",
            "bid": bid,
            "ask": ask,
            "quote_ts": q_ns,
            "direction": direction,
            "side": {"BULL": "bull", "BEAR": "bear", "NEUT": "mid"}.get(direction, "unk"),
            "unusual": premium >= option_unusual_threshold(symbol),
            "source": "after_close_reconcile",
            "reconciled": True,
        })

    dark_rows = []
    dark_floor = dark_pool_large_order_threshold()
    dark_unusual = dark_pool_unusual_threshold()
    for trade in stock_trades:
        exchange = str(trade.get("x") or trade.get("exchange") or "")
        if exchange != OFF_EXCHANGE:
            continue
        symbol = str(trade.get("symbol") or trade.get("ticker") or "").upper()
        price, size = trade.get("p", trade.get("price")), trade.get("s", trade.get("size"))
        stamp = trade.get("t") or trade.get("time")
        if not symbol or price is None or size is None or stamp is None:
            continue
        money = float(price) * float(size)
        if money < dark_floor:
            continue
        ns = trade_ns(stamp) if not isinstance(stamp, (int, float)) else int(stamp)
        quoted = quote_before(stk_q, symbol, ns)
        if quoted is None:
            direction = "?"
            bid = ask = q_ns = None
        else:
            bid, ask, q_ns = quoted
            direction = dark_direction(price, bid, ask)
        dark_rows.append({
            "ticker": symbol,
            "symbol": symbol,
            "ns": int(ns),
            "execution_ts": int(ns),
            "price": float(price),
            "size": int(float(size)),
            "money": money,
            "premium": money,
            "trade_id": trade_id_of(trade) or None,
            "exchange": exchange,
            "bid": bid,
            "ask": ask,
            "quote_ts": q_ns,
            "direction": direction,
            "side": {"BULL": "bull", "BEAR": "bear", "NEUT": "mid"}.get(direction, "unk"),
            "unusual": money >= dark_unusual,
            "source": "after_close_reconcile",
            "reconciled": True,
        })

    ocim_dir = Path(data_root) / "ocim01"
    dark_dir = Path(data_root) / "dark"
    added_opt = merge_missing(ocim_dir, day, option_rows, dry_run=dry_run)
    added_dark = merge_missing(dark_dir, day, dark_rows, dry_run=dry_run)
    report = {
        "day": day,
        "production_weight": PRODUCTION_WEIGHT,
        "watchlist": list(symbols),
        "option_candidates": len(option_rows),
        "dark_candidates": len(dark_rows),
        "option_merged": added_opt,
        "dark_merged": added_dark,
        "option_summary": summarize(option_rows),
        "dark_summary": summarize(dark_rows),
        "dry_run": bool(dry_run),
        "note": "?' excluded from totals; unknown_share is stated. MERGE ONLY.",
    }
    out_dir = Path(data_root) / "reconcile"
    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{day}.json"
        # Derived summary only. Never rewrite option/dark jsonl except append.
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    symbols = [s.strip().upper() for s in str(args.symbols).replace(",", " ").split() if s.strip()]
    report = reconcile_day(args.day, Path(args.data_root), symbols or list(WATCHLIST), dry_run=args.dry_run)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
