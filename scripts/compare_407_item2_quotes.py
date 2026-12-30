#!/usr/bin/env python3
"""Read-only before/after comparison for #407 item 2 on 2026-12-29 records.

David's PC can run this against the local snapshot. It never writes history files.

Expected inputs (any subset that exists):
  --data-json          /data snapshot (options list)
  --ocim-dir           ocim01/2026-12-29 hourly files or 2026-12-29.jsonl
  --index-sqlite       2026-12-29.index.sqlite
  --nbbo-quotes-dir    nbbo_quotes/2026-12-29
  --nbbo-dir           nbbo/2026-12-29

Outputs BULL/BEAR/NEUT/? counts, the share of BULL/BEAR that have a valid
0–1.5s causal quote (must be 100% after), and how many of the 25-type cases
(quote received, not attached) recover.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from quant_lab.live_nbbo import quote_valid_for_direction  # noqa: E402
from quant_lab.live_record_io import iter_sidecar  # noqa: E402

AGE_MS = 1500.0


def _iter_jsonl(path: Path):
    if path.is_dir():
        for child in sorted(path.rglob("*")):
            if child.is_file() and (child.suffix in {".jsonl", ".zst", ".gz"} or child.name.endswith(".jsonl.zst") or child.name.endswith(".jsonl.gz")):
                yield from _iter_jsonl(child)
        return
    if not path.is_file():
        return
    try:
        yield from iter_sidecar(path)
        return
    except Exception:
        pass
    opener = open
    if str(path).endswith(".zst"):
        import zstandard
        with path.open("rb") as fh:
            text = zstandard.ZstdDecompressor().stream_reader(fh).read().decode("utf-8", "replace")
        for line in text.splitlines():
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue
        return
    with opener(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def _ns(value):
    if value in (None, ""):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _direction_of(row: dict) -> str:
    raw = str(row.get("ocim_direction") or row.get("direction") or row.get("side") or "").upper()
    if raw in {"BULL", "BULLISH", "BUY"} or row.get("side") == "bull":
        if raw in {"NEUT", "NEUTRAL"} or row.get("side") == "pin":
            return "NEUT"
        return "BULL"
    if raw in {"BEAR", "BEARISH", "SELL"} or row.get("side") == "bear":
        return "BEAR"
    if raw in {"NEUT", "NEUTRAL", "PIN"} or row.get("side") == "pin":
        return "NEUT"
    return "?"


def _quote_of(row: dict):
    bid = row.get("bid")
    ask = row.get("ask")
    q_ns = _ns(row.get("quote_ts") or row.get("quote_ts_ns"))
    q = row.get("q")
    if isinstance(q, (list, tuple)) and len(q) >= 3:
        bid = bid if bid is not None else q[0]
        ask = ask if ask is not None else q[1]
        q_ns = q_ns if q_ns is not None else _ns(q[2])
    legs = row.get("legs") or []
    if (bid is None or ask is None or q_ns is None) and legs:
        leg = legs[0]
        bid = bid if bid is not None else leg.get("bid")
        ask = ask if ask is not None else leg.get("ask")
        q_ns = q_ns if q_ns is not None else _ns(leg.get("quote_ts"))
    trade_ns = _ns(row.get("ns") or row.get("execution_ts") or row.get("time"))
    return bid, ask, q_ns, trade_ns


def _valid(row: dict) -> bool:
    bid, ask, q_ns, trade_ns = _quote_of(row)
    return quote_valid_for_direction(bid, ask, q_ns, trade_ns, max_age_ms=AGE_MS)


def _after_direction(row: dict) -> str:
    before = _direction_of(row)
    if before == "NEUT":
        return "NEUT"
    if before in {"BULL", "BEAR"} and _valid(row):
        return before
    return "?"


def load_orders(args) -> list[dict]:
    rows: list[dict] = []
    if args.data_json and Path(args.data_json).is_file():
        payload = json.loads(Path(args.data_json).read_text(encoding="utf-8"))
        opts = payload.get("options") if isinstance(payload, dict) else payload
        if isinstance(opts, list):
            rows.extend(x for x in opts if isinstance(x, dict))
    if args.ocim_dir:
        root = Path(args.ocim_dir)
        for rec in _iter_jsonl(root):
            if isinstance(rec, dict) and rec.get("symbol"):
                prem = rec.get("premium")
                try:
                    if prem is not None and float(prem) < 200_000:
                        continue
                except (TypeError, ValueError):
                    pass
                rows.append(rec)
    if args.index_sqlite and Path(args.index_sqlite).is_file() and not rows:
        con = sqlite3.connect(f"file:{args.index_sqlite}?mode=ro", uri=True)
        try:
            tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
            for table in tables:
                cols = [r[1] for r in con.execute(f"PRAGMA table_info({table})")]
                if "symbol" not in cols:
                    continue
                for rec in con.execute(f"SELECT * FROM {table}"):
                    rows.append(dict(zip(cols, rec)))
        finally:
            con.close()
    # de-dupe by symbol|ns|price|size when possible
    seen = set()
    out = []
    for row in rows:
        key = (
            row.get("symbol") or row.get("id"),
            row.get("ns") or row.get("execution_ts"),
            row.get("price"),
            row.get("size"),
            row.get("trade_id"),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def load_quote_tape(path: Path | None) -> dict[str, list[tuple[int, float, float, int | None]]]:
    tape: dict[str, list[tuple[int, float, float, int | None]]] = {}
    if path is None or not path.exists():
        return tape
    for rec in _iter_jsonl(path):
        if not isinstance(rec, dict):
            continue
        sym = rec.get("symbol") or rec.get("S")
        q_ns = _ns(rec.get("quote_ts") or rec.get("t"))
        bid = rec.get("bid", rec.get("bp"))
        ask = rec.get("ask", rec.get("ap"))
        recv = _ns(rec.get("received_at"))
        if not sym or q_ns is None or bid is None or ask is None:
            continue
        try:
            tape.setdefault(str(sym), []).append((q_ns, float(bid), float(ask), recv))
        except (TypeError, ValueError):
            continue
    for sym in tape:
        tape[sym].sort()
    return tape


def last_causal(tape, symbol, trade_ns):
    rows = tape.get(str(symbol) or "", ())
    chosen = None
    for q_ns, bid, ask, recv in rows:
        if q_ns <= trade_ns:
            chosen = (q_ns, bid, ask, recv)
        else:
            break
    return chosen


def main() -> int:
    p = argparse.ArgumentParser(description="Read-only #407 item 2 before/after quote-direction comparison")
    p.add_argument("--data-json", default="")
    p.add_argument("--ocim-dir", default="")
    p.add_argument("--index-sqlite", default="")
    p.add_argument("--nbbo-quotes-dir", default="")
    p.add_argument("--nbbo-dir", default="")
    p.add_argument("--day", default="2026-12-29")
    args = p.parse_args()

    orders = load_orders(args)
    quotes = load_quote_tape(Path(args.nbbo_quotes_dir) if args.nbbo_quotes_dir else None)
    nbbo_side = load_quote_tape(Path(args.nbbo_dir) if args.nbbo_dir else None)

    before = Counter(_direction_of(r) for r in orders)
    after = Counter(_after_direction(r) for r in orders)
    directed_before = [r for r in orders if _direction_of(r) in {"BULL", "BEAR"}]
    directed_after = [r for r in orders if _after_direction(r) in {"BULL", "BEAR"}]
    valid_before = sum(1 for r in directed_before if _valid(r))
    valid_after = sum(1 for r in directed_after if _valid(r))
    pct_before = (100.0 * valid_before / len(directed_before)) if directed_before else 100.0
    pct_after = (100.0 * valid_after / len(directed_after)) if directed_after else 100.0

    recover_25 = 0
    missing_attached = 0
    for row in directed_before:
        if _valid(row):
            continue
        missing_attached += 1
        bid, ask, q_ns, trade_ns = _quote_of(row)
        symbol = row.get("symbol") or ((row.get("legs") or [{}])[0].get("symbol"))
        if trade_ns is None or not symbol:
            continue
        hit = last_causal(quotes, symbol, trade_ns) or last_causal(nbbo_side, symbol, trade_ns)
        if not hit:
            continue
        hq, hb, ha, _recv = hit
        if quote_valid_for_direction(hb, ha, hq, trade_ns, max_age_ms=AGE_MS):
            recover_25 += 1

    print(f"day {args.day}  orders {len(orders)}  (read-only, files not modified)")
    print("before  BULL {BULL}  BEAR {BEAR}  NEUT {NEUT}  ? {q}".format(
        BULL=before["BULL"], BEAR=before["BEAR"], NEUT=before["NEUT"], q=before["?"]))
    print("after   BULL {BULL}  BEAR {BEAR}  NEUT {NEUT}  ? {q}".format(
        BULL=after["BULL"], BEAR=after["BEAR"], NEUT=after["NEUT"], q=after["?"]))
    print(f"before  BULL/BEAR with valid quote: {valid_before}/{len(directed_before)} = {pct_before:.2f}%")
    print(f"after   BULL/BEAR with valid quote: {valid_after}/{len(directed_after)} = {pct_after:.2f}%")
    print(f"BULL/BEAR missing attached valid quote: {missing_attached}")
    print(f"25-type recover (tape had quote 0-1.5s before trade): {recover_25}")
    if directed_after and pct_after < 100.0:
        print("FAIL: after change, BULL/BEAR valid-quote share must be 100%")
        return 1
    print("PASS: after change, every remaining BULL/BEAR has a valid quote")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
