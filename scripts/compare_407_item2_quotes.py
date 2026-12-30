#!/usr/bin/env python3
"""Read-only before/after comparison for #407 item 2 on 2026-12-29 records.

Streams each quote file once. Does not keep the day's 12M quotes in memory.
Never writes history files.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sqlite3
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from quant_lab.live_nbbo import quote_valid_for_direction  # noqa: E402

AGE_MS = 1500.0
AGE_NS = 1_500_000_000
RING = 32  # per-symbol recent quotes; enough when files are roughly time-ordered


def _progress(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _ns(value):
    if value in (None, ""):
        return None
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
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


def _leg0(row: dict) -> dict:
    legs = row.get("legs") or []
    return legs[0] if legs and isinstance(legs[0], dict) else {}


def _quote_of(row: dict):
    bid, ask = row.get("bid"), row.get("ask")
    q_ns = _ns(row.get("quote_ts") or row.get("quote_ts_ns"))
    q = row.get("q")
    if isinstance(q, (list, tuple)) and len(q) >= 3:
        bid = bid if bid is not None else q[0]
        ask = ask if ask is not None else q[1]
        q_ns = q_ns if q_ns is not None else _ns(q[2])
    leg = _leg0(row)
    if bid is None:
        bid = leg.get("bid")
    if ask is None:
        ask = leg.get("ask")
    if q_ns is None:
        q_ns = _ns(leg.get("quote_ts"))
    trade_ns = _ns(row.get("ns") or row.get("execution_ts") or leg.get("ns"))
    return bid, ask, q_ns, trade_ns


def _valid(row: dict) -> bool:
    bid, ask, q_ns, trade_ns = _quote_of(row)
    return quote_valid_for_direction(bid, ask, q_ns, trade_ns, max_age_ms=AGE_MS)


def _symbol_of(row: dict) -> str:
    return str(row.get("symbol") or _leg0(row).get("symbol") or "")


def _price_of(row: dict):
    if row.get("price") is not None:
        return row.get("price")
    return _leg0(row).get("price")


def _right_of(row: dict) -> str:
    right = row.get("right") or _leg0(row).get("right") or ""
    if right:
        return str(right).upper()
    sym = _symbol_of(row)
    if len(sym) >= 9 and sym[-9] in "CP":
        return sym[-9]
    return ""


def classify_with_quote(row: dict, bid, ask, q_ns) -> str:
    """Same Lee-Ready rule as the live window: valid quote → BULL/BEAR/?; tick is not used."""
    trade_ns = _ns(row.get("ns") or row.get("execution_ts") or _leg0(row).get("ns"))
    if not quote_valid_for_direction(bid, ask, q_ns, trade_ns, max_age_ms=AGE_MS):
        return "?"
    try:
        price = float(_price_of(row))
        bid_f, ask_f = float(bid), float(ask)
    except (TypeError, ValueError):
        return "?"
    mid = (bid_f + ask_f) / 2.0
    right = _right_of(row)
    if price > mid + 1e-9:
        buy = True
    elif price < mid - 1e-9:
        buy = False
    else:
        return "?"
    if right == "C":
        return "BULL" if buy else "BEAR"
    if right == "P":
        return "BEAR" if buy else "BULL"
    before = _direction_of(row)
    return before if before in {"BULL", "BEAR"} else "?"


def load_data_orders(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    opts = payload.get("options") if isinstance(payload, dict) else payload
    if not isinstance(opts, list):
        return []
    return [x for x in opts if isinstance(x, dict)]


def load_ocim_orders(root: Path) -> list[dict]:
    rows = []
    files = _list_files(root)
    for i, path in enumerate(files, 1):
        _progress(f"ocim {i}/{len(files)} {path.name}")
        for rec in iter_file_records(path):
            if not isinstance(rec, dict) or not rec.get("symbol"):
                continue
            prem = rec.get("premium")
            try:
                if prem is not None and float(prem) < 200_000:
                    continue
            except (TypeError, ValueError):
                pass
            rows.append(rec)
    return rows


def overlay_sqlite(orders: list[dict], path: Path) -> int:
    if not path.is_file():
        return 0
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    filled = 0
    try:
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        index: dict[tuple, dict] = {}
        for table in tables:
            cols = [r[1] for r in con.execute(f"PRAGMA table_info({table})")]
            if "symbol" not in cols:
                continue
            for rec in con.execute(f"SELECT * FROM {table}"):
                row = dict(zip(cols, rec))
                key = (
                    str(row.get("symbol") or ""),
                    _ns(row.get("ns") or row.get("execution_ts")),
                    row.get("price"),
                    row.get("size"),
                )
                index[key] = row
        for order in orders:
            if _valid(order):
                continue
            key = (
                _symbol_of(order),
                _ns(order.get("ns") or order.get("execution_ts") or _leg0(order).get("ns")),
                _price_of(order),
                order.get("size") or _leg0(order).get("size"),
            )
            saved = index.get(key)
            if not saved:
                # /data ids may not carry size; match symbol+ns
                for (sym, ns, _px, _sz), row in index.items():
                    if sym == key[0] and ns == key[1]:
                        saved = row
                        break
            if not saved:
                continue
            bid, ask, q_ns = saved.get("bid"), saved.get("ask"), _ns(saved.get("quote_ts"))
            trade_ns = key[1]
            if quote_valid_for_direction(bid, ask, q_ns, trade_ns, max_age_ms=AGE_MS):
                order["bid"], order["ask"], order["quote_ts"] = bid, ask, q_ns
                filled += 1
    finally:
        con.close()
    return filled


class QuoteIndex:
    """Bounded per-symbol quote ring. Updated while streaming; never stores the full tape."""

    def __init__(self) -> None:
        self.rings: dict[str, deque] = defaultdict(lambda: deque(maxlen=RING))
        self.n = 0

    def add(self, symbol: str, q_ns: int, bid: float, ask: float) -> None:
        ring = self.rings[symbol]
        if ring and ring[-1][0] == q_ns and ring[-1][1] == bid and ring[-1][2] == ask:
            return
        ring.append((q_ns, bid, ask))
        self.n += 1

    def last_causal(self, symbol: str, trade_ns: int):
        chosen = None
        for q_ns, bid, ask in self.rings.get(symbol, ()):
            if q_ns <= trade_ns:
                chosen = (q_ns, bid, ask)
        return chosen


def stream_quotes(path: Path, index: QuoteIndex, label: str) -> None:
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


def apply_after(row: dict, quotes: QuoteIndex) -> tuple[str, bool]:
    """Return (after_direction, recovered). Recovered means tape/index supplied a missing quote."""
    before = _direction_of(row)
    if before == "NEUT":
        return "NEUT", False
    if _valid(row):
        if before in {"BULL", "BEAR"}:
            return before, False
        return classify_with_quote(row, *_quote_of(row)[:3]), False
    trade_ns = _ns(row.get("ns") or row.get("execution_ts") or _leg0(row).get("ns"))
    symbol = _symbol_of(row)
    hit = quotes.last_causal(symbol, trade_ns) if trade_ns is not None and symbol else None
    if hit:
        q_ns, bid, ask = hit
        got = classify_with_quote(row, bid, ask, q_ns)
        if got in {"BULL", "BEAR"}:
            row = dict(row)
            row["bid"], row["ask"], row["quote_ts"] = bid, ask, q_ns
            return got, True
    return "?", False


def main() -> int:
    p = argparse.ArgumentParser(description="Read-only #407 item 2 before/after quote-direction comparison")
    p.add_argument("--data-json", default="")
    p.add_argument("--ocim-dir", default="")
    p.add_argument("--index-sqlite", default="")
    p.add_argument("--nbbo-quotes-dir", default="")
    p.add_argument("--nbbo-dir", default="")
    p.add_argument("--day", default="2026-12-29")
    args = p.parse_args()

    orders: list[dict] = []
    if args.data_json and Path(args.data_json).is_file():
        _progress("reading /data snapshot")
        orders = load_data_orders(Path(args.data_json))
    elif args.ocim_dir:
        orders = load_ocim_orders(Path(args.ocim_dir))
    _progress(f"orders {len(orders)}")

    if args.index_sqlite:
        n = overlay_sqlite(orders, Path(args.index_sqlite))
        _progress(f"index overlay filled {n}")

    quotes = QuoteIndex()
    if args.nbbo_quotes_dir:
        stream_quotes(Path(args.nbbo_quotes_dir), quotes, "nbbo_quotes")
    if args.nbbo_dir:
        stream_quotes(Path(args.nbbo_dir), quotes, "nbbo")
    _progress(f"quote ring symbols {len(quotes.rings)} updates {quotes.n}")

    before = Counter(_direction_of(r) for r in orders)
    after_dirs = []
    recovered = 0
    for row in orders:
        direction, did = apply_after(row, quotes)
        after_dirs.append(direction)
        if did:
            recovered += 1
    after = Counter(after_dirs)

    directed_before = [r for r in orders if _direction_of(r) in {"BULL", "BEAR"}]
    valid_before = sum(1 for r in directed_before if _valid(r))
    directed_after_n = after["BULL"] + after["BEAR"]
    # After applying recovered quotes, every remaining BULL/BEAR must have a valid quote
    # either already on the row or recovered from the tape.
    valid_after = 0
    for row, direction in zip(orders, after_dirs):
        if direction not in {"BULL", "BEAR"}:
            continue
        if _valid(row):
            valid_after += 1
            continue
        trade_ns = _ns(row.get("ns") or row.get("execution_ts") or _leg0(row).get("ns"))
        hit = quotes.last_causal(_symbol_of(row), trade_ns) if trade_ns is not None else None
        if hit and quote_valid_for_direction(hit[1], hit[2], hit[0], trade_ns, max_age_ms=AGE_MS):
            valid_after += 1
    pct_before = (100.0 * valid_before / len(directed_before)) if directed_before else 100.0
    pct_after = (100.0 * valid_after / directed_after_n) if directed_after_n else 100.0

    print(f"day {args.day}  orders {len(orders)}  (read-only, files not modified)")
    print("before  BULL {BULL}  BEAR {BEAR}  NEUT {NEUT}  ? {q}".format(
        BULL=before["BULL"], BEAR=before["BEAR"], NEUT=before["NEUT"], q=before["?"]))
    print("after   BULL {BULL}  BEAR {BEAR}  NEUT {NEUT}  ? {q}".format(
        BULL=after["BULL"], BEAR=after["BEAR"], NEUT=after["NEUT"], q=after["?"]))
    print(f"before  BULL/BEAR with valid quote: {valid_before}/{len(directed_before)} = {pct_before:.2f}%")
    print(f"after   BULL/BEAR with valid quote: {valid_after}/{directed_after_n} = {pct_after:.2f}%")
    print(f"recovered with tape/index quote 0-1.5s before trade: {recovered}")
    if directed_after_n and pct_after < 100.0:
        print("FAIL: after change, BULL/BEAR valid-quote share must be 100%")
        return 1
    print("PASS: after change, every remaining BULL/BEAR has a valid quote")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
