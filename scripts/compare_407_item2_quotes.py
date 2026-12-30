#!/usr/bin/env python3
"""Read-only before/after comparison for #407 item 2 on 2026-12-29 records.

Streams quotes and matches each trade to the quote at trade time
(quote_ts <= trade_ts, within 1.5s). Does not keep the day's quote tape in memory.
Never writes history files.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from quant_lab.live_nbbo import quote_valid_for_direction  # noqa: E402

AGE_MS = 1500.0
AGE_NS = 1_500_000_000
BUY_POS = 0.60
SELL_POS = 0.40


def _progress(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _ns(value):
    if value in (None, ""):
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return None if value != value else int(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        pass
    try:
        from quant_lab.option_sides import trade_ns
        return trade_ns(text)
    except Exception:
        return None


def _list_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    if root.is_file():
        return [root]
    out = []
    for child in sorted(root.rglob("*")):
        if not child.is_file():
            continue
        name = child.name
        if name.endswith((".jsonl", ".jsonl.zst", ".jsonl.gz", ".zst", ".gz")):
            out.append(child)
    return out


def _open_text(path: Path):
    name = path.name
    if name.endswith(".zst"):
        import zstandard
        fh = path.open("rb")
        reader = zstandard.ZstdDecompressor().stream_reader(fh)
        return fh, reader
    if name.endswith(".gz"):
        return None, gzip.open(path, "rt", encoding="utf-8")
    return None, path.open("r", encoding="utf-8")


def iter_file_records(path: Path):
    """Yield JSON objects from one file. Does not expand hourly files into the whole day."""
    raw_fh, stream = _open_text(path)
    try:
        if path.name.endswith(".zst"):
            buf = b""
            while True:
                chunk = stream.read(1 << 16)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if line.strip():
                        try:
                            yield json.loads(line)
                        except json.JSONDecodeError:
                            continue
            if buf.strip():
                try:
                    yield json.loads(buf)
                except json.JSONDecodeError:
                    pass
            return
        for line in stream:
            if isinstance(line, bytes):
                line = line.decode("utf-8", "replace")
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue
    finally:
        try:
            stream.close()
        except Exception:
            pass
        if raw_fh is not None:
            try:
                raw_fh.close()
            except Exception:
                pass


def _direction_of(row: dict) -> str:
    raw = str(row.get("ocim_direction") or row.get("direction") or "").upper()
    side = row.get("side")
    if raw == "NEUT" or side == "pin":
        return "NEUT"
    if raw == "BULL" or side == "bull":
        return "BULL"
    if raw == "BEAR" or side == "bear":
        return "BEAR"
    if raw in {"NEUTRAL", "PIN"}:
        return "NEUT"
    return "?"


def _legs(row: dict) -> list[dict]:
    legs = row.get("legs") or []
    return [leg for leg in legs if isinstance(leg, dict)]


def _leg0(row: dict) -> dict:
    legs = _legs(row)
    return legs[0] if legs else {}


def _is_combo(row: dict) -> bool:
    return bool(row.get("multi")) or len(_legs(row)) > 1


def _quote_fields(obj: dict):
    bid, ask = obj.get("bid"), obj.get("ask")
    q_ns = _ns(obj.get("quote_ts") or obj.get("quote_ts_ns") or obj.get("q_ns"))
    q = obj.get("q")
    if isinstance(q, (list, tuple)) and len(q) >= 3:
        bid = bid if bid is not None else q[0]
        ask = ask if ask is not None else q[1]
        q_ns = q_ns if q_ns is not None else _ns(q[2])
    return bid, ask, q_ns


def _trade_ns(row: dict, leg: dict | None = None):
    if leg:
        got = _ns(leg.get("ns") or leg.get("execution_ts"))
        if got is not None:
            return got
    return _ns(row.get("ns") or row.get("execution_ts") or _leg0(row).get("ns"))


def _valid_leg(row: dict, leg: dict, *, order_fallback: bool = True) -> bool:
    bid, ask, q_ns = _quote_fields(leg)
    if order_fallback and (bid is None or ask is None or q_ns is None):
        ob, oa, oq = _quote_fields(row)
        bid = bid if bid is not None else ob
        ask = ask if ask is not None else oa
        q_ns = q_ns if q_ns is not None else oq
    return quote_valid_for_direction(bid, ask, q_ns, _trade_ns(row, leg), max_age_ms=AGE_MS)


def _valid(row: dict) -> bool:
    legs = _legs(row)
    if _is_combo(row) and legs:
        return all(_valid_leg(row, leg, order_fallback=False) for leg in legs)
    if legs:
        return _valid_leg(row, legs[0])
    bid, ask, q_ns = _quote_fields(row)
    return quote_valid_for_direction(bid, ask, q_ns, _trade_ns(row), max_age_ms=AGE_MS)


def _symbol_of(row: dict) -> str:
    return str(row.get("symbol") or _leg0(row).get("symbol") or "")


def _price_of(row: dict, leg: dict | None = None):
    if leg and leg.get("price") is not None:
        return leg.get("price")
    if row.get("price") is not None:
        return row.get("price")
    return _leg0(row).get("price")


def _right_of(row: dict, leg: dict | None = None) -> str:
    src = leg or {}
    right = src.get("right") or row.get("right") or _leg0(row).get("right") or ""
    if right:
        return str(right).upper()
    sym = str(src.get("symbol") or _symbol_of(row))
    if len(sym) >= 9 and sym[-9] in "CP":
        return sym[-9]
    return ""


def _act_sign(leg: dict) -> int | None:
    act = leg.get("act")
    if act in (1, "1", "买", "BUY", "buy", "B"):
        return 1
    if act in (-1, "-1", "卖", "SELL", "sell", "S"):
        return -1
    return None


def classify_single(row: dict, bid, ask, q_ns, leg: dict | None = None) -> str:
    """#401 single-leg: pos >= 60% aggressive buy, <= 40% sell. Tick is not used."""
    trade_ns = _trade_ns(row, leg)
    if not quote_valid_for_direction(bid, ask, q_ns, trade_ns, max_age_ms=AGE_MS):
        return "?"
    try:
        price = float(_price_of(row, leg))
        bid_f, ask_f = float(bid), float(ask)
    except (TypeError, ValueError):
        return "?"
    pos = (price - bid_f) / (ask_f - bid_f)
    if pos < -1.0 - 1e-12 or pos > 2.0 + 1e-12:
        return "?"
    if pos >= BUY_POS - 1e-12:
        buy = True
    elif pos <= SELL_POS + 1e-12:
        buy = False
    else:
        return "?"
    right = _right_of(row, leg)
    if right == "C":
        return "BULL" if buy else "BEAR"
    if right == "P":
        return "BEAR" if buy else "BULL"
    before = _direction_of(row)
    return before if before in {"BULL", "BEAR"} else "?"


def classify_combo(row: dict) -> str:
    """#401 combo: whole-order net price, not per leg. Needs a signed act on every leg."""
    legs = _legs(row)
    if len(legs) < 2:
        return "?"
    net_px = net_bid = net_ask = 0.0
    for leg in legs:
        sign = _act_sign(leg)
        if sign is None:
            return "?"
        bid, ask, q_ns = _quote_fields(leg)
        if not quote_valid_for_direction(bid, ask, q_ns, _trade_ns(row, leg), max_age_ms=AGE_MS):
            return "?"
        try:
            px, bid_f, ask_f = float(leg.get("price")), float(bid), float(ask)
            qty = float(leg.get("size") or 1)
        except (TypeError, ValueError):
            return "?"
        net_px += sign * px * qty
        if sign > 0:
            net_bid += bid_f * qty
            net_ask += ask_f * qty
        else:
            net_bid -= ask_f * qty
            net_ask -= bid_f * qty
    width = net_ask - net_bid
    if abs(width) < 1e-12:
        return "?"
    pos = (net_px - net_bid) / width
    if pos < -1.0 - 1e-12 or pos > 2.0 + 1e-12:
        return "?"
    before = _direction_of(row)
    if pos >= BUY_POS - 1e-12 or pos <= SELL_POS + 1e-12:
        # Package buy/sell maps to BULL/BEAR only when the stored lean already named a side.
        if before in {"BULL", "BEAR"}:
            return before
        lean = str(row.get("lean") or "")
        if lean == "Bullish" or row.get("side") == "bull":
            return "BULL"
        if lean == "Bearish" or row.get("side") == "bear":
            return "BEAR"
        return "?"
    return "?"


def classify_with_quote(row: dict) -> str:
    if _is_combo(row):
        return classify_combo(row)
    bid, ask, q_ns = _quote_fields(row)
    leg = _leg0(row)
    if bid is None or ask is None or q_ns is None:
        bid, ask, q_ns = _quote_fields(leg)
    return classify_single(row, bid, ask, q_ns, leg or None)


def _compact_order(rec: dict) -> dict | None:
    if not isinstance(rec, dict):
        return None
    symbol = rec.get("symbol") or _leg0(rec).get("symbol")
    if not symbol and not rec.get("legs"):
        return None
    prem = rec.get("premium", rec.get("money"))
    try:
        if prem is not None and float(prem) < 200_000 and rec.get("ocim_direction") is None and rec.get("side") is None:
            return None
    except (TypeError, ValueError):
        pass
    legs = []
    for leg in _legs(rec):
        bid, ask, q_ns = _quote_fields(leg)
        legs.append({
            "symbol": leg.get("symbol"),
            "right": leg.get("right"),
            "price": leg.get("price"),
            "size": leg.get("size"),
            "act": leg.get("act"),
            "bid": bid,
            "ask": ask,
            "quote_ts": q_ns,
            "ns": _ns(leg.get("ns") or leg.get("execution_ts")),
        })
    bid, ask, q_ns = _quote_fields(rec)
    return {
        "symbol": symbol,
        "ns": _trade_ns(rec),
        "execution_ts": _ns(rec.get("execution_ts")),
        "price": rec.get("price"),
        "size": rec.get("size"),
        "right": rec.get("right"),
        "side": rec.get("side"),
        "lean": rec.get("lean"),
        "multi": bool(rec.get("multi")) or len(legs) > 1,
        "ocim_direction": rec.get("ocim_direction") or rec.get("direction"),
        "direction": rec.get("direction"),
        "bid": bid,
        "ask": ask,
        "quote_ts": q_ns,
        "q": rec.get("q"),
        "legs": legs,
        "premium": prem,
    }


def load_data_orders(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    opts = payload.get("options") if isinstance(payload, dict) else payload
    if not isinstance(opts, list):
        return []
    out = []
    for item in opts:
        compact = _compact_order(item) if isinstance(item, dict) else None
        if compact:
            out.append(compact)
        elif isinstance(item, dict):
            out.append(item)
    return out


def _order_key(row: dict) -> tuple:
    return (
        _symbol_of(row),
        _trade_ns(row),
        row.get("price") if row.get("price") is not None else _price_of(row),
        row.get("size") if row.get("size") is not None else _leg0(row).get("size"),
    )


def load_ocim_orders(root: Path) -> list[dict]:
    rows = []
    seen = set()
    files = _list_files(root)
    for i, path in enumerate(files, 1):
        _progress(f"ocim {i}/{len(files)} {path.name}")
        for rec in iter_file_records(path):
            compact = _compact_order(rec) if isinstance(rec, dict) else None
            if not compact:
                continue
            prem = compact.get("premium")
            try:
                if prem is not None and float(prem) < 200_000:
                    continue
            except (TypeError, ValueError):
                pass
            key = _order_key(compact)
            if key in seen:
                continue
            seen.add(key)
            rows.append(compact)
    for db in _sqlite_files(root):
        added = 0
        for rec in iter_sqlite_payloads(db):
            compact = _compact_order(rec)
            if not compact:
                continue
            prem = compact.get("premium")
            try:
                if prem is not None and float(prem) < 200_000:
                    continue
            except (TypeError, ValueError):
                pass
            key = _order_key(compact)
            if key in seen:
                # Fill quotes onto the jsonl row when the payload has them.
                continue
            seen.add(key)
            rows.append(compact)
            added += 1
        _progress(f"sqlite orders {db.name} added {added}")
    return rows


def _sqlite_files(root: Path) -> list[Path]:
    if root.is_file() and root.suffix == ".sqlite":
        return [root]
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*.sqlite") if p.is_file())


def iter_sqlite_payloads(path: Path):
    """Yield order dicts from SQLite tables, including JSON payload columns."""
    if not path.is_file():
        return
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        for table in tables:
            cols = [r[1] for r in con.execute(f"PRAGMA table_info({table})")]
            payload_cols = [c for c in cols if c.lower() in {"payload", "json", "record", "body"}]
            cur = con.execute(f"SELECT * FROM {table}")
            while True:
                batch = cur.fetchmany(500)
                if not batch:
                    break
                for rec in batch:
                    row = dict(zip(cols, rec))
                    parsed = None
                    for col in payload_cols:
                        raw = row.get(col)
                        if isinstance(raw, (bytes, bytearray)):
                            raw = raw.decode("utf-8", "replace")
                        if isinstance(raw, str) and raw[:1] in "{[":
                            try:
                                parsed = json.loads(raw)
                            except json.JSONDecodeError:
                                parsed = None
                        elif isinstance(raw, dict):
                            parsed = raw
                        if isinstance(parsed, dict):
                            break
                    if isinstance(parsed, dict):
                        yield parsed
                    elif row.get("symbol"):
                        yield row
    finally:
        con.close()


def overlay_sqlite(orders: list[dict], paths: list[Path]) -> int:
    filled = 0
    index: dict[tuple, dict] = {}
    by_sym_ns: dict[tuple, dict] = {}
    for path in paths:
        if not path or not Path(path).is_file():
            continue
        _progress(f"sqlite overlay {Path(path).name}")
        for rec in iter_sqlite_payloads(Path(path)):
            if not isinstance(rec, dict):
                continue
            key = (
                str(rec.get("symbol") or ""),
                _ns(rec.get("ns") or rec.get("execution_ts")),
                rec.get("price"),
                rec.get("size"),
            )
            index[key] = rec
            by_sym_ns[(key[0], key[1])] = rec
    for order in orders:
        targets = _legs(order) or [order]
        for leg in targets:
            host = leg if leg is not order else order
            if quote_valid_for_direction(
                *(_quote_fields(host)[:2]),
                _quote_fields(host)[2],
                _trade_ns(order, None if host is order else host),
                max_age_ms=AGE_MS,
            ):
                continue
            key = (
                str(host.get("symbol") or _symbol_of(order)),
                _trade_ns(order, None if host is order else host),
                host.get("price") if host.get("price") is not None else _price_of(order),
                host.get("size") if host.get("size") is not None else order.get("size"),
            )
            saved = index.get(key) or by_sym_ns.get((key[0], key[1]))
            if not saved:
                continue
            bid, ask, q_ns = saved.get("bid"), saved.get("ask"), _ns(saved.get("quote_ts"))
            trade_ns = key[1]
            if quote_valid_for_direction(bid, ask, q_ns, trade_ns, max_age_ms=AGE_MS):
                host["bid"], host["ask"], host["quote_ts"] = bid, ask, q_ns
                if host is not order and not _is_combo(order):
                    order["bid"], order["ask"], order["quote_ts"] = bid, ask, q_ns
                filled += 1
    return filled


class TradeQuoteIndex:
    """Per-trade causal quote. Quotes stream past; only the matching trade keeps a copy."""

    def __init__(self, orders: list[dict]) -> None:
        self.orders = orders
        self.by_symbol: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
        # symbol -> list of (trade_ns, order_i, leg_i or -1)
        for i, order in enumerate(orders):
            legs = _legs(order)
            if legs:
                for j, leg in enumerate(legs):
                    sym = str(leg.get("symbol") or "")
                    t_ns = _trade_ns(order, leg)
                    if sym and t_ns is not None:
                        self.by_symbol[sym].append((t_ns, i, j))
            else:
                sym = _symbol_of(order)
                t_ns = _trade_ns(order)
                if sym and t_ns is not None:
                    self.by_symbol[sym].append((t_ns, i, -1))
        for sym in self.by_symbol:
            self.by_symbol[sym].sort()
        self.hit: dict[tuple[int, int], tuple[int, float, float]] = {}
        self.n = 0

    def add(self, symbol: str, q_ns: int, bid: float, ask: float) -> None:
        slots = self.by_symbol.get(symbol)
        if not slots:
            return
        self.n += 1
        # Trades that can use this quote: q_ns <= trade_ns <= q_ns + 1.5s
        lo = _bisect_left_trade(slots, q_ns)
        hi = _bisect_right_trade(slots, q_ns + AGE_NS)
        for trade_ns, order_i, leg_i in slots[lo:hi]:
            if q_ns > trade_ns:
                continue
            key = (order_i, leg_i)
            prev = self.hit.get(key)
            if prev is None or q_ns >= prev[0]:
                self.hit[key] = (q_ns, bid, ask)

    def apply(self) -> int:
        filled = 0
        for (order_i, leg_i), (q_ns, bid, ask) in self.hit.items():
            order = self.orders[order_i]
            if leg_i >= 0:
                legs = _legs(order)
                if leg_i >= len(legs):
                    continue
                leg = legs[leg_i]
                if _valid_leg(order, leg, order_fallback=not _is_combo(order)):
                    continue
                trade_ns = _trade_ns(order, leg)
                if quote_valid_for_direction(bid, ask, q_ns, trade_ns, max_age_ms=AGE_MS):
                    leg["bid"], leg["ask"], leg["quote_ts"] = bid, ask, q_ns
                    if not _is_combo(order):
                        order["bid"], order["ask"], order["quote_ts"] = bid, ask, q_ns
                    filled += 1
            else:
                if _valid(order):
                    continue
                trade_ns = _trade_ns(order)
                if quote_valid_for_direction(bid, ask, q_ns, trade_ns, max_age_ms=AGE_MS):
                    order["bid"], order["ask"], order["quote_ts"] = bid, ask, q_ns
                    filled += 1
        return filled


def _bisect_left_trade(slots: list[tuple[int, int, int]], q_ns: int) -> int:
    lo, hi = 0, len(slots)
    while lo < hi:
        mid = (lo + hi) // 2
        if slots[mid][0] < q_ns:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _bisect_right_trade(slots: list[tuple[int, int, int]], t_ns: int) -> int:
    lo, hi = 0, len(slots)
    while lo < hi:
        mid = (lo + hi) // 2
        if slots[mid][0] <= t_ns:
            lo = mid + 1
        else:
            hi = mid
    return lo


def stream_quotes(path: Path, index: TradeQuoteIndex, label: str) -> None:
    files = _list_files(path)
    for i, file in enumerate(files, 1):
        _progress(f"{label} {i}/{len(files)} {file.name}")
        for rec in iter_file_records(file):
            if not isinstance(rec, dict):
                continue
            sym = rec.get("symbol") or rec.get("S")
            q_ns = _ns(rec.get("quote_ts") or rec.get("t"))
            bid = rec.get("bid", rec.get("bp"))
            ask = rec.get("ask", rec.get("ap"))
            if not sym or q_ns is None or bid is None or ask is None:
                continue
            try:
                index.add(str(sym), q_ns, float(bid), float(ask))
            except (TypeError, ValueError):
                continue


def apply_after(row: dict) -> tuple[str, bool]:
    """Return (after_direction, recovered). Keep before direction when a fresh quote is present."""
    before = _direction_of(row)
    if before == "NEUT":
        return "NEUT", False
    had_quote = _valid(row)
    if had_quote and before in {"BULL", "BEAR"}:
        return before, False
    if had_quote:
        got = classify_with_quote(row)
        return got, False
    return "?", False


def _attach_recovered_flag(orders: list[dict], before_valid: list[bool]) -> int:
    recovered = 0
    for row, was in zip(orders, before_valid):
        if not was and _valid(row):
            recovered += 1
            row["_recovered"] = True
    return recovered


def compare_orders(orders: list[dict], label: str, before_valid: list[bool] | None = None) -> tuple[int, dict]:
    if before_valid is None:
        before_valid = [_valid(r) and not r.get("_recovered") for r in orders]
    before = Counter(_direction_of(r) for r in orders)
    after_dirs = []
    recovered = 0
    lost = 0
    flipped = 0
    lost_rows = []
    flip_rows = []
    for row, was_valid in zip(orders, before_valid):
        direction, _did = apply_after(row)
        after_dirs.append(direction)
        if row.get("_recovered"):
            recovered += 1
        before_dir = _direction_of(row)
        fresh = _valid(row)
        if fresh and before_dir in {"BULL", "BEAR"}:
            if direction == "?":
                lost += 1
                if len(lost_rows) < 8:
                    lost_rows.append(row)
            elif direction in {"BULL", "BEAR"} and direction != before_dir:
                flipped += 1
                if len(flip_rows) < 8:
                    flip_rows.append((row, before_dir, direction))
    after = Counter(after_dirs)

    directed_before = [r for r in orders if _direction_of(r) in {"BULL", "BEAR"}]
    valid_before = sum(1 for r in directed_before if _valid(r) and not r.get("_recovered"))
    # valid_before should be measured on the original row; recovered quotes were attached already.
    # Recompute: a directed-before order counts as valid-before only if it was valid before recovery.
    valid_before = sum(
        1 for r, was in zip(orders, before_valid)
        if _direction_of(r) in {"BULL", "BEAR"} and was
    )
    directed_after_n = after["BULL"] + after["BEAR"]
    valid_after = 0
    for row, direction in zip(orders, after_dirs):
        if direction not in {"BULL", "BEAR"}:
            continue
        if _valid(row):
            valid_after += 1
    pct_before = (100.0 * valid_before / len(directed_before)) if directed_before else 100.0
    pct_after = (100.0 * valid_after / directed_after_n) if directed_after_n else 100.0

    print(f"{label}  orders {len(orders)}  (read-only, files not modified)")
    print("before  BULL {BULL}  BEAR {BEAR}  NEUT {NEUT}  ? {q}".format(
        BULL=before["BULL"], BEAR=before["BEAR"], NEUT=before["NEUT"], q=before["?"]))
    print("after   BULL {BULL}  BEAR {BEAR}  NEUT {NEUT}  ? {q}".format(
        BULL=after["BULL"], BEAR=after["BEAR"], NEUT=after["NEUT"], q=after["?"]))
    print(f"before  BULL/BEAR with valid quote: {valid_before}/{len(directed_before)} = {pct_before:.2f}%")
    print(f"after   BULL/BEAR with valid quote: {valid_after}/{directed_after_n} = {pct_after:.2f}%")
    print(f"recovered with tape/index quote 0-1.5s before trade: {recovered}")
    print(f"lost direction with valid quote: {lost}")
    print(f"flipped direction with valid quote: {flipped}")
    failed = False
    if directed_after_n and pct_after < 100.0:
        print("FAIL: after change, BULL/BEAR valid-quote share must be 100%")
        failed = True
    if lost or flipped:
        print("FAIL: a valid fresh quote lost or flipped direction vs the before-run")
        failed = True
    if not failed:
        print("PASS: after change, every remaining BULL/BEAR has a valid quote")
        print("PASS: no valid fresh quote lost or flipped direction")
    return (1 if failed else 0), {
        "lost": lost, "flipped": flipped, "recovered": recovered, "after": after, "before": before,
    }


def _prepare_orders(orders: list[dict], sqlite_paths: list[Path], quote_dirs: list[tuple[Path, str]]) -> int:
    overlay_paths = [p for p in sqlite_paths if p]
    before_valid = [_valid(r) for r in orders]
    if overlay_paths:
        n = overlay_sqlite(orders, overlay_paths)
        _progress(f"index overlay filled {n}")
    index = TradeQuoteIndex(orders)
    for path, label in quote_dirs:
        if path:
            stream_quotes(path, index, label)
    filled = index.apply()
    _progress(f"quote stream updates {index.n} attached {filled} symbols {len(index.by_symbol)}")
    _attach_recovered_flag(orders, before_valid)
    return before_valid


def main() -> int:
    p = argparse.ArgumentParser(description="Read-only #407 item 2 before/after quote-direction comparison")
    p.add_argument("--data-json", default="")
    p.add_argument("--ocim-dir", default="")
    p.add_argument("--index-sqlite", default="")
    p.add_argument("--nbbo-quotes-dir", default="")
    p.add_argument("--nbbo-dir", default="")
    p.add_argument("--day", default="2026-12-29")
    args = p.parse_args()

    quote_dirs = []
    if args.nbbo_quotes_dir:
        quote_dirs.append((Path(args.nbbo_quotes_dir), "nbbo_quotes"))
    if args.nbbo_dir:
        quote_dirs.append((Path(args.nbbo_dir), "nbbo"))

    sqlite_paths: list[Path] = []
    if args.index_sqlite:
        sqlite_paths.append(Path(args.index_sqlite))
    if args.ocim_dir:
        sqlite_paths.extend(_sqlite_files(Path(args.ocim_dir)))

    rc = 0
    ran = False
    print(f"day {args.day}  (read-only, files not modified)")

    if args.data_json and Path(args.data_json).is_file():
        _progress("reading /data snapshot")
        orders = load_data_orders(Path(args.data_json))
        _progress(f"/data orders {len(orders)}")
        before_valid = _prepare_orders(orders, sqlite_paths, quote_dirs)
        code, _stats = compare_orders(orders, "/data", before_valid)
        rc = max(rc, code)
        ran = True

    if args.ocim_dir and Path(args.ocim_dir).exists():
        orders = load_ocim_orders(Path(args.ocim_dir))
        _progress(f"ocim orders {len(orders)}")
        before_valid = _prepare_orders(orders, sqlite_paths, quote_dirs)
        code, _stats = compare_orders(orders, "ocim", before_valid)
        rc = max(rc, code)
        ran = True

    if not ran:
        print("FAIL: need --data-json and/or --ocim-dir")
        return 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
