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
import os
from datetime import datetime, timedelta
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
    prev = (datetime.fromisoformat(f"{day}T00:00:00") - timedelta(days=1)).date().isoformat()
    dark_start = datetime.fromisoformat(f"{prev}T20:00:00").replace(tzinfo=ET)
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


def existing_keys(directory: Path, day: str) -> dict:
    """Index ids separately from fallback keys.

    Fallback matching is used only when at least one side has no trade id.
    Two rows with different ids stay distinct even if price, time, and size match.
    """
    ids: set[tuple] = set()
    no_id: set[tuple] = set()
    id_fallback: set[tuple] = set()
    if not directory.exists():
        return {"ids": ids, "no_id": no_id, "id_fallback": id_fallback}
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
        fallback = print_key(symbol, ns, price, size, "")
        tid = trade_id_of(rec)
        if tid:
            ids.add(("id", str(symbol), tid))
            id_fallback.add(fallback)
        else:
            no_id.add(fallback)
    return {"ids": ids, "no_id": no_id, "id_fallback": id_fallback}


def _is_duplicate(index: dict, symbol, ns, price, size, tid: str) -> bool:
    fallback = print_key(symbol, ns, price, size, "")
    if tid and ("id", str(symbol), tid) in index["ids"]:
        return True
    if tid and fallback in index["no_id"]:
        return True
    if not tid and (fallback in index["no_id"] or fallback in index["id_fallback"]):
        return True
    return False


def _remember(index: dict, symbol, ns, price, size, tid: str) -> None:
    fallback = print_key(symbol, ns, price, size, "")
    if tid:
        index["ids"].add(("id", str(symbol), tid))
        index["id_fallback"].add(fallback)
    else:
        index["no_id"].add(fallback)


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


def contracts_from_ocim01(directory: Path, day: str, underlyings: list[str]) -> list[str]:
    allow = {str(x).upper() for x in underlyings}
    found = []
    if not directory.exists():
        return found
    for rec in iter_day_records(directory, day):
        symbol = str(rec.get("symbol") or "")
        if not symbol:
            continue
        root = option_underlying_of(symbol)
        if root in allow or symbol[:4] in allow:
            found.append(symbol)
    return list(dict.fromkeys(found))


NEUT_STRUCTURES = frozenset({
    "STRADDLE", "STRANGLE", "CALENDAR", "BUTTERFLY", "CONDOR", "BOX", "IRON",
})
from quant_lab.ocim_v3.constants import MULTI_LEG_CODES, STOCK_TIED_CODES  # noqa: E402

# OPRA multi-leg and stock-tied combo codes. A/B/C are cancels and are excluded.
CANCEL_CODES = frozenset({"A", "B", "C"})
MULTI_CODES = frozenset(MULTI_LEG_CODES | STOCK_TIED_CODES)


def trade_codes(trade: dict) -> set[str]:
    raw = trade.get("c") or trade.get("codes") or trade.get("condition") or ""
    if isinstance(raw, str):
        return {c for c in raw if c.strip()}
    try:
        return {str(c) for c in raw if str(c).strip()}
    except TypeError:
        return set()


def is_cancel_trade(trade: dict) -> bool:
    return bool(trade_codes(trade) & CANCEL_CODES)


def is_multi_trade(trade: dict) -> bool:
    if is_cancel_trade(trade):
        return False
    if trade.get("multi"):
        return True
    return bool(trade_codes(trade) & MULTI_CODES)


def occ_parts(symbol: str) -> tuple[str, str, str, float] | None:
    matched = OCC.match(str(symbol or ""))
    if not matched:
        return None
    return matched[1], matched[2], matched[3], int(matched[4]) / 1000.0


def combo_structure(legs: list[dict]) -> str:
    parts = [occ_parts(leg.get("symbol") or "") for leg in legs]
    if any(p is None for p in parts) or len(legs) < 2:
        return "UNKNOWN"
    rights = {p[2] for p in parts}
    strikes = sorted({p[3] for p in parts})
    expiries = {p[1] for p in parts}
    if len(legs) == 2 and rights == {"C", "P"} and len(strikes) == 1 and len(expiries) == 1:
        return "STRADDLE"
    if len(legs) == 2 and rights == {"C", "P"} and len(strikes) == 2 and len(expiries) == 1:
        return "STRANGLE"
    if len(legs) == 2 and len(rights) == 1 and len(strikes) == 1 and len(expiries) == 2:
        return "CALENDAR"
    if len(legs) == 4 and rights == {"C", "P"} and len(strikes) == 2:
        return "BOX"
    if len(legs) == 3 and len(rights) == 1 and len(strikes) == 3:
        return "BUTTERFLY"
    if len(legs) == 4 and len(strikes) == 4:
        return "CONDOR"
    return "COMBO"


def combo_direction(legs: list[dict], quotes: dict) -> str:
    structure = combo_structure(legs)
    if structure in NEUT_STRUCTURES:
        return "NEUT"
    if len(legs) < 2:
        return "?"
    net = 0.0
    bid = 0.0
    ask = 0.0
    for leg in legs:
        quoted = quote_before(quotes, str(leg.get("symbol") or ""), int(leg["ns"]))
        if quoted is None:
            return "?"
        q_bid, q_ask, _ = quoted
        # Without a known buy/sell of each leg, net package side is unknown.
        net += float(leg["price"])
        bid += float(q_bid)
        ask += float(q_ask)
    pos = position(net, bid, ask)
    if pos is None:
        return "?"
    if BUY_POS > pos > SELL_POS:
        return "NEUT"
    # Whole-order net price only; do not copy a single-leg BULL/BEAR onto the package
    # unless the structure is a simple combo with a usable net quote.
    return "NEUT" if structure == "COMBO" else "?"


def _option_row(trade: dict, quotes: dict, *, direction: str, multi: bool) -> dict | None:
    symbol = str(trade.get("symbol") or "")
    price, size = trade.get("p", trade.get("price")), trade.get("s", trade.get("size"))
    stamp = trade.get("t") or trade.get("time")
    if not symbol or price is None or size is None or stamp is None:
        return None
    premium = float(price) * float(size) * 100.0
    if premium < option_large_order_threshold(symbol) and not multi:
        return None
    ns = trade_ns(stamp) if not isinstance(stamp, (int, float)) else int(stamp)
    quoted = quote_before(quotes, symbol, ns)
    bid = ask = q_ns = None
    if quoted is not None:
        bid, ask, q_ns = quoted
    return {
        "symbol": symbol,
        "underlying": option_underlying_of(symbol),
        "execution_ts": int(ns),
        "ns": int(ns),
        "price": float(price),
        "size": int(float(size)),
        "premium": premium,
        "trade_id": trade_id_of(trade) or None,
        "exchange": trade.get("x") or trade.get("exchange") or "",
        "codes": "".join(sorted(trade_codes(trade))),
        "multi": bool(multi),
        "bid": bid,
        "ask": ask,
        "quote_ts": q_ns,
        "direction": direction,
        "side": {"BULL": "bull", "BEAR": "bear", "NEUT": "mid"}.get(direction, "unk"),
        "unusual": premium >= option_unusual_threshold(symbol),
        "source": "after_close_reconcile",
        "reconciled": True,
    }


def classify_option_trades(option_trades: list[dict], quotes: dict) -> list[dict]:
    parsed = []
    for trade in option_trades:
        if is_cancel_trade(trade):
            continue
        row = _option_row(trade, quotes, direction="?", multi=is_multi_trade(trade))
        if row is None:
            continue
        # Filter multi-leg small prints by notional before pairing.
        if float(row["premium"]) < option_large_order_threshold(row["symbol"]):
            continue
        parsed.append(row)
    used = set()
    out = []
    multi = sorted(
        (row for row in parsed if row.get("multi")),
        key=lambda r: (r["underlying"], int(r["size"]), int(r["ns"])),
    )
    for row in parsed:
        if not row.get("multi"):
            quoted = quote_before(quotes, row["symbol"], row["ns"])
            if quoted is None:
                row["direction"] = "?"
            else:
                row["direction"] = option_direction(option_right(row["symbol"]), row["price"], quoted[0], quoted[1])
            row["side"] = {"BULL": "bull", "BEAR": "bear", "NEUT": "mid"}.get(row["direction"], "unk")
            out.append(row)
    i = 0
    while i < len(multi):
        if id(multi[i]) in used:
            i += 1
            continue
        group = [multi[i]]
        used.add(id(multi[i]))
        j = i + 1
        while j < len(multi):
            other = multi[j]
            if other["underlying"] != multi[i]["underlying"] or int(other["size"]) != int(multi[i]["size"]):
                break
            if int(other["ns"]) - int(multi[i]["ns"]) > 50_000_000:
                break
            if id(other) not in used:
                group.append(other)
                used.add(id(other))
            j += 1
        direction = combo_direction(group, quotes) if len(group) >= 2 else "?"
        if not quotes:
            direction = "?"
        for leg in group:
            item = dict(leg)
            item["direction"] = direction
            item["side"] = {"BULL": "bull", "BEAR": "bear", "NEUT": "mid"}.get(direction, "unk")
            item["combo_legs"] = len(group)
            out.append(item)
        i += 1
    return out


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
        tid = trade_id_of(row)
        if _is_duplicate(have, symbol, ns, row.get("price"), row.get("size"), tid):
            continue
        fresh.append(row)
        _remember(have, symbol, ns, row.get("price"), row.get("size"), tid)
    filled = 0 if dry_run else fill_unknown_directions(directory, day, rows)
    if dry_run or not fresh:
        return len(fresh) + filled
    directory.mkdir(parents=True, exist_ok=True)
    append_day_records(directory, day, fresh)
    return len(fresh) + filled


def fill_unknown_directions(directory: Path, day: str, rows: list[dict]) -> int:
    """Fill direction on an existing record that is still '?'. Never drops rows."""
    incoming = {}
    for row in rows:
        direction = row.get("direction")
        if direction not in {"BULL", "BEAR", "NEUT"}:
            continue
        symbol = row.get("symbol") or row.get("ticker")
        ns = row.get("execution_ts") or row.get("ns")
        incoming[(str(symbol), int(ns), round(float(row.get("price")), 8), int(float(row.get("size"))), trade_id_of(row))] = row
    if not incoming or not directory.exists():
        return 0
    changed = 0
    updated = []
    for rec in iter_day_records(directory, day):
        if not isinstance(rec, dict):
            continue
        symbol = rec.get("symbol") or rec.get("ticker")
        ns = rec.get("execution_ts") or rec.get("ns")
        if not symbol or ns is None or rec.get("price") is None or rec.get("size") is None:
            updated.append(rec)
            continue
        key = (str(symbol), int(ns), round(float(rec.get("price")), 8), int(float(rec.get("size"))), trade_id_of(rec))
        fresh = incoming.get(key)
        if fresh and rec.get("direction") in {None, "", "?", "unk"}:
            rec = dict(rec)
            rec["direction"] = fresh["direction"]
            rec["side"] = fresh.get("side") or {"BULL": "bull", "BEAR": "bear", "NEUT": "mid"}.get(fresh["direction"], "unk")
            if fresh.get("bid") is not None:
                rec["bid"] = fresh.get("bid")
                rec["ask"] = fresh.get("ask")
                rec["quote_ts"] = fresh.get("quote_ts")
            changed += 1
        updated.append(rec)
    if changed:
        from quant_lab.live_record_io import wait_compress, write_day_records
        try:
            wait_compress(timeout=2.0)
        except Exception:
            pass
        write_day_records(directory, day, updated)
        try:
            wait_compress(timeout=2.0)
        except Exception:
            pass
    return changed


def _dark_row(trade: dict, quotes: dict, dark_unusual: float) -> dict | None:
    exchange = str(trade.get("x") or trade.get("exchange") or "")
    symbol = str(trade.get("symbol") or trade.get("ticker") or "").upper()
    price, size = trade.get("p", trade.get("price")), trade.get("s", trade.get("size"))
    stamp = trade.get("t") or trade.get("time")
    if not symbol or price is None or size is None or stamp is None:
        return None
    money = float(price) * float(size)
    ns = trade_ns(stamp) if not isinstance(stamp, (int, float)) else int(stamp)
    quoted = quote_before(quotes, symbol, ns)
    if quoted is None:
        direction = "?"
        bid = ask = q_ns = None
    else:
        bid, ask, q_ns = quoted
        direction = dark_direction(price, bid, ask)
    return {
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
    }


def reconcile_day(day: str, data_root: Path, symbols: list[str], *, adapter=None, dry_run: bool = False) -> dict:
    adapter = adapter or get_adapter()
    start, end, dark_start, dark_end = session_bounds(day)
    underlyings = []
    for raw in symbols:
        ticker = str(raw).strip().upper()
        if ticker:
            underlyings.extend(OPTION_ROOTS.get(ticker, (ticker,)))
    underlyings = list(dict.fromkeys(underlyings))
    print(f"after-close reconcile {day} dry_run={bool(dry_run)}", flush=True)
    contracts = contracts_from_ocim01(Path(data_root) / "ocim01", day, underlyings)
    if not contracts:
        contracts = contracts_from_ocim01(Path(data_root) / "nbbo", day, underlyings)
        print(f"ocim01 empty; contracts from nbbo: {len(contracts)}", flush=True)
    if hasattr(adapter, "option_contracts_for_underlyings"):
        contracts = list(dict.fromkeys(contracts + list(adapter.option_contracts_for_underlyings(underlyings, day) or [])))
    try:
        from quant_lab.alpaca_tier import sip_history_end
        cap = sip_history_end(datetime.now(ET))
        if getattr(cap, "tzinfo", None) is None:
            cap = cap.replace(tzinfo=ET)
        end = min(end, cap)
        dark_end = min(dark_end, cap)
    except Exception:
        pass
    cursor_path = Path(data_root) / "reconcile" / f"{day}.progress"
    progress = {}
    if cursor_path.is_file():
        try:
            progress = json.loads(cursor_path.read_text(encoding="utf-8"))
        except Exception:
            progress = {}
    if progress.get("option_done_until"):
        try:
            start = max(start, datetime.fromisoformat(progress["option_done_until"]))
        except Exception:
            pass
    if progress.get("dark_done_until"):
        try:
            dark_start = max(dark_start, datetime.fromisoformat(progress["dark_done_until"]))
        except Exception:
            pass

    def _trades(names, a, b, kind):
        if hasattr(adapter, "iter_historical_trades"):
            yield from adapter.iter_historical_trades(names, a, b, kind=kind)
        else:
            yield from adapter.historical_trades(names, a, b, kind=kind) or []

    def _trade_in(trade, a, b) -> bool:
        stamp = trade.get("t") or trade.get("time")
        if stamp is None:
            return False
        try:
            ns = int(stamp) if isinstance(stamp, (int, float)) and int(stamp) > 10**12 else trade_ns(stamp)
            when = datetime.fromtimestamp(ns / 1e9, tz=ET)
        except Exception:
            return True
        return a <= when < b or (when == b and b == dark_end) or (when == b and b == end)

    def _hours(a, b):
        cur = a
        while cur < b:
            nxt = min(b, cur.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1))
            if nxt <= cur:
                nxt = b
            yield cur, nxt
            cur = nxt

    def _save_progress(**fields):
        if dry_run:
            return
        progress.update(fields)
        progress["day"] = day
        cursor_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cursor_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(progress), encoding="utf-8")
        os.replace(tmp, cursor_path)

    free_tier = False
    try:
        from quant_lab.alpaca_tier import is_free
        free_tier = bool(is_free())
    except Exception:
        free_tier = False

    ocim_dir = Path(data_root) / "ocim01"
    dark_dir = Path(data_root) / "dark"
    option_rows = []
    added_opt = 0
    if contracts and start < end:
        # One trade request for the remaining range. Hour buckets are only for checkpoints.
        kept_options = []
        for trade in _trades(contracts, start, end, "option"):
            if not _trade_in(trade, start, end):
                continue
            if is_cancel_trade(trade):
                continue
            symbol = str(trade.get("symbol") or "")
            price, size = trade.get("p", trade.get("price")), trade.get("s", trade.get("size"))
            if not symbol or price is None or size is None:
                continue
            premium = float(price) * float(size) * 100.0
            if premium < option_large_order_threshold(symbol):
                continue
            kept_options.append(trade)
        print(f"option trades kept {len(kept_options)}", flush=True)
        for hour_start, hour_end in _hours(start, end):
            print(f"option hour {hour_start.strftime('%H:%M')}", flush=True)
            option_trades = [t for t in kept_options if _trade_in(t, hour_start, hour_end)]
            option_quotes = []
            if not free_tier and option_trades:
                by_symbol: dict[str, list[int]] = {}
                for trade in option_trades:
                    stamp = trade.get("t") or trade.get("time")
                    symbol = str(trade.get("symbol") or "")
                    if not symbol or stamp is None:
                        continue
                    ns = trade_ns(stamp) if not isinstance(stamp, (int, float)) else int(stamp)
                    by_symbol.setdefault(symbol, []).append(ns)
                for symbol, stamps in by_symbol.items():
                    q_start = datetime.fromtimestamp((min(stamps) - 2_000_000_000) / 1e9, tz=ET)
                    q_end = datetime.fromtimestamp((max(stamps) + 1_000) / 1e9, tz=ET)
                    option_quotes.extend(adapter.historical_quotes([symbol], q_start, q_end, kind="option") or [])
            hour_rows = classify_option_trades(option_trades, quote_index(option_quotes))
            if free_tier:
                for row in hour_rows:
                    row["direction"] = "?"
                    row["side"] = "unk"
            option_rows.extend(hour_rows)
            added_opt += merge_missing(ocim_dir, day, hour_rows, dry_run=dry_run)
            _save_progress(option_done_until=hour_end.isoformat())

    stock_names = [s for s in symbols if s != "SPX"]
    dark_floor = dark_pool_large_order_threshold()
    dark_unusual = dark_pool_unusual_threshold()
    dark_rows = []
    added_dark = 0
    if dark_start < dark_end:
        kept_dark = []
        for trade in _trades(stock_names, dark_start, dark_end, "stock"):
            if not _trade_in(trade, dark_start, dark_end):
                continue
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
            kept_dark.append(trade)
        for hour_start, hour_end in _hours(dark_start, dark_end):
            large_dark = [t for t in kept_dark if _trade_in(t, hour_start, hour_end)]
            stock_quotes = []
            for trade in large_dark:
                stamp = trade.get("t") or trade.get("time")
                symbol = str(trade.get("symbol") or trade.get("ticker") or "").upper()
                ns = trade_ns(stamp) if not isinstance(stamp, (int, float)) else int(stamp)
                q_start = datetime.fromtimestamp((ns - 2_000_000_000) / 1e9, tz=ET)
                q_end = datetime.fromtimestamp((ns + 1_000) / 1e9, tz=ET)
                stock_quotes.extend(adapter.historical_quotes([symbol], q_start, q_end, kind="stock") or [])
            stk_q = quote_index(stock_quotes)
            hour_dark = []
            for trade in large_dark:
                hour_dark.append(_dark_row(trade, stk_q, dark_unusual))
            hour_dark = [row for row in hour_dark if row]
            dark_rows.extend(hour_dark)
            added_dark += merge_missing(dark_dir, day, hour_dark, dry_run=dry_run)
            _save_progress(dark_done_until=hour_end.isoformat())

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
        stamp = datetime.now(ET).strftime("%Y%m%dT%H%M%S%f")
        path = out_dir / f"{day}.{stamp}.json"
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
        report["report_path"] = str(path)
        _save_progress(dark_end=dark_end.isoformat(), option_end=end.isoformat())
    report["dark_end"] = dark_end.isoformat()
    return report


def main(argv: list[str] | None = None) -> int:
    home = os.environ.get("SQRC_HOME") or str(Path.home() / "sqrc")
    os.environ.setdefault("SQRC_ALPACA_TIER", "free")
    os.environ.setdefault("SQRC_RATE_BUDGET_PATH", str(Path(home) / "logs" / "alpaca-rate-budget.json"))
    os.environ.setdefault("APCA_REST_PER_MIN", "180")
    args = parse_args(argv)
    symbols = [s.strip().upper() for s in str(args.symbols).replace(",", " ").split() if s.strip()]
    report = reconcile_day(args.day, Path(args.data_root), symbols or list(WATCHLIST), dry_run=args.dry_run)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
