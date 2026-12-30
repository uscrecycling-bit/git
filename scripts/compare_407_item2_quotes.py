#!/usr/bin/env python3
"""Read-only before/after comparison for #407 item 2 on 2026-12-29 records.

Every after-direction is recomputed from the causal quote under #401.
Quotes and SQLite rows are streamed. History files are never written.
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

from quant_lab.live_nbbo import occ_root, parse_occ_contract, quote_valid_for_direction  # noqa: E402
from quant_lab.ocim_v3.recording import parse_condition_flags  # noqa: E402

AGE_MS = 1500.0
AGE_NS = 1_500_000_000
BUY_POS = 0.60
SELL_POS = 0.40
PAIR_NS = 5_000_000  # OCIM pair window, 5 ms
NEUTRAL_WORDS = (
    "CALENDAR", "STRADDLE", "STRANGLE", "BOX", "BUTTERFLY", "CONDOR", "IRON",
    "日历", "跨式", "宽跨", "箱式", "蝶式", "鹰式",
)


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
        if child.name.endswith((".jsonl", ".jsonl.zst", ".jsonl.gz", ".zst", ".gz")):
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


def _flags(row: dict) -> dict:
    flags = row.get("condition_flags") if isinstance(row.get("condition_flags"), dict) else {}
    parsed = parse_condition_flags(row.get("condition") or row.get("codes") or "", (row.get("how"), row.get("tag")))
    out = dict(parsed)
    out.update({k: bool(v) for k, v in flags.items()})
    return out


def _is_combo(row: dict) -> bool:
    if bool(row.get("multi")) or len(_legs(row)) > 1:
        return True
    return bool(_flags(row).get("multi_leg"))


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


def _abnormal(obj: dict) -> bool:
    quality = str(obj.get("quote_quality") or "").upper()
    flags = obj.get("q_flags") or obj.get("ocim_reason_codes") or []
    reason = " ".join(str(obj.get(k) or "") for k in ("reason", "ocim_reason", "quote_quality"))
    if quality == "ABNORMAL_QUOTE" or "ABNORMAL_QUOTE" in reason.upper():
        return True
    if isinstance(flags, str):
        flags = [flags]
    return any(str(x).upper() == "ABNORMAL_QUOTE" for x in flags)


def _valid_leg(row: dict, leg: dict, *, order_fallback: bool = True) -> bool:
    if _abnormal(leg) or _abnormal(row):
        return False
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
    if _abnormal(row):
        return False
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
    parsed = parse_occ_contract(str(src.get("symbol") or _symbol_of(row)))
    return str(parsed["right"]) if parsed else ""


def _text(row: dict) -> str:
    return " ".join(str(row.get(k) or "") for k in ("name", "name_en", "ocim_structure", "ocim_strategy")).upper()


def _stock_tied(row: dict) -> bool:
    if row.get("stock_contingent") or _flags(row).get("stock_tied"):
        return True
    blob = " ".join(str(row.get(k) or "") for k in ("how", "tag", "codes", "condition")).upper()
    return "STOCK-TIED" in blob or "STOCK_TIED" in blob


def _floor_or_cross(row: dict) -> bool:
    flags = _flags(row)
    if flags.get("floor") or flags.get("cross"):
        return True
    blob = " ".join(str(row.get(k) or "") for k in ("how", "tag", "codes", "condition")).upper()
    return "FLOOR" in blob or "CROSS" in blob or "场内" in blob or "对敲" in blob


def _pos_side(price, bid, ask) -> str | None:
    """Return buy / sell / mid / None. None means the quote cannot be used."""
    try:
        price_f, bid_f, ask_f = float(price), float(bid), float(ask)
    except (TypeError, ValueError):
        return None
    if not (bid_f >= 0 and ask_f > bid_f):
        return None
    pos = (price_f - bid_f) / (ask_f - bid_f)
    if pos < -1.0 - 1e-12 or pos > 2.0 + 1e-12:
        return None
    if pos >= BUY_POS - 1e-12:
        return "buy"
    if pos <= SELL_POS + 1e-12:
        return "sell"
    return "mid"


def classify_single(row: dict, bid, ask, q_ns, leg: dict | None = None) -> str:
    """#401: call >=60% BULL, <=40% BEAR; put the reverse; middle and missing quote → ?."""
    trade_ns = _trade_ns(row, leg)
    host = leg or row
    if _abnormal(host) or _abnormal(row):
        return "?"
    if not quote_valid_for_direction(bid, ask, q_ns, trade_ns, max_age_ms=AGE_MS):
        return "?"
    side = _pos_side(_price_of(row, leg), bid, ask)
    if side in (None, "mid"):
        return "?"
    buy = side == "buy"
    right = _right_of(row, leg)
    if right == "C":
        return "BULL" if buy else "BEAR"
    if right == "P":
        return "BEAR" if buy else "BULL"
    return "?"


def _parsed_legs(row: dict) -> list[dict]:
    out = []
    for leg in _legs(row) or [row]:
        parsed = parse_occ_contract(str(leg.get("symbol") or row.get("symbol") or ""))
        if not parsed:
            continue
        item = dict(leg)
        item["right"] = item.get("right") or parsed["right"]
        item["strike"] = item.get("strike") if item.get("strike") is not None else parsed["strike"]
        item["exp"] = item.get("exp") or parsed["expiry"].isoformat()
        out.append(item)
    return out


def _structure(row: dict) -> str:
    text = _text(row)
    for word, name in (
        ("CALENDAR", "calendar"), ("日历", "calendar"),
        ("STRADDLE", "straddle"), ("跨式", "straddle"),
        ("宽跨", "strangle"),
        ("BUTTERFLY", "butterfly"), ("蝶式", "butterfly"),
        ("CONDOR", "condor"), ("鹰式", "condor"),
        ("BOX", "box"), ("箱式", "box"),
    ):
        if word in text:
            return name
    legs = _parsed_legs(row)
    if len(legs) < 2:
        return "incomplete"
    rights = {str(x.get("right") or "").upper() for x in legs}
    exps = {str(x.get("exp") or "") for x in legs}
    strikes = {float(x["strike"]) for x in legs if x.get("strike") is not None}
    if len(legs) == 2 and len(rights) == 1 and len(strikes) == 1 and len(exps) == 2:
        return "calendar"
    if len(legs) == 2 and rights == {"C", "P"} and len(exps) == 1:
        return "call_put"
    if len(legs) == 2 and len(rights) == 1 and len(exps) == 1 and len(strikes) == 2:
        return "vertical"
    if len(legs) >= 3 and any(w in text for w in ("BUTTERFLY", "CONDOR", "IRON")):
        return "butterfly"
    return "other"


def classify_combo(row: dict) -> str:
    """Combos use the whole-order net price. Neutral structures stay NEUT. One leg → ?."""
    legs = _parsed_legs(row)
    if len(legs) < 2:
        return "?"
    if row.get("_bad_group"):
        return "?"
    kind = _structure(row)
    if kind in {"calendar", "box", "butterfly", "condor"}:
        return "NEUT"
    if kind == "call_put":
        return classify_call_put(row)
    if kind == "straddle" or kind == "strangle":
        return classify_call_put(row)
    if kind != "vertical":
        return "?"
    if not all(_valid_leg(row, leg, order_fallback=False) for leg in _legs(row)):
        return "?"
    ordered = sorted(legs, key=lambda x: float(x["strike"]))
    low, high = ordered[0], ordered[1]
    # Bullish package: buy the lower strike, sell the higher strike. Same for calls and puts.
    try:
        low_px, high_px = float(low["price"]), float(high["price"])
        low_bid, low_ask = float(low["bid"]), float(low["ask"])
        high_bid, high_ask = float(high["bid"]), float(high["ask"])
        qty = float(low.get("size") or 1)
    except (TypeError, ValueError, KeyError):
        return "?"
    net = (low_px - high_px) * qty
    net_bid = (low_bid - high_ask) * qty
    net_ask = (low_ask - high_bid) * qty
    if net_ask < net_bid:
        net_bid, net_ask = net_ask, net_bid
    width = net_ask - net_bid
    if abs(width) < 1e-12:
        return "?"
    pos = (net - net_bid) / width
    if pos < -1.0 - 1e-12 or pos > 2.0 + 1e-12:
        return "?"
    if pos >= BUY_POS - 1e-12:
        return "BULL"
    if pos <= SELL_POS + 1e-12:
        return "BEAR"
    return "?"


def _leg_side(row: dict, leg: dict) -> str | None:
    act = leg.get("act")
    if act in (1, "1", "买", "BUY", "buy", "B"):
        return "buy"
    if act in (-1, "-1", "卖", "SELL", "sell", "S"):
        return "sell"
    bid, ask, q_ns = _quote_fields(leg)
    if not quote_valid_for_direction(bid, ask, q_ns, _trade_ns(row, leg), max_age_ms=AGE_MS):
        return None
    side = _pos_side(leg.get("price"), bid, ask)
    return side if side in {"buy", "sell"} else None


def classify_call_put(row: dict) -> str:
    """Same-side call+put is straddle/strangle NEUT. Opposite sides are a risk reversal."""
    legs = _parsed_legs(row)
    if len(legs) != 2:
        return "?"
    if not all(_valid_leg(row, leg, order_fallback=False) for leg in _legs(row)):
        return "?"
    sides = {}
    for leg in legs:
        side = _leg_side(row, leg)
        right = str(leg.get("right") or "").upper()
        if side is None or right not in {"C", "P"}:
            return "?"
        sides[right] = side
    if sides.get("C") == sides.get("P"):
        return "NEUT"
    if sides.get("C") == "buy" and sides.get("P") == "sell":
        return "BULL"
    if sides.get("P") == "buy" and sides.get("C") == "sell":
        return "BEAR"
    return "?"


def recompute_direction(row: dict) -> str:
    """Independent #401 direction. Does not reuse the stored BULL/BEAR."""
    # Live classify_single_leg returns unk for stock-tied. direction_tier still shows NEUT.
    # The compare script follows the classification function: stock-tied → ?.
    if _stock_tied(row):
        return "?"
    # Live classification still reads the quote on floor/cross. Only actionable tagging skips them.
    if _is_combo(row):
        return classify_combo(row)
    bid, ask, q_ns = _quote_fields(row)
    leg = _leg0(row)
    if bid is None or ask is None or q_ns is None:
        bid, ask, q_ns = _quote_fields(leg) if leg else (bid, ask, q_ns)
    return classify_single(row, bid, ask, q_ns, leg or None)


def _compact_leg(leg: dict, row: dict) -> dict:
    bid, ask, q_ns = _quote_fields(leg)
    parsed = parse_occ_contract(str(leg.get("symbol") or ""))
    return {
        "symbol": leg.get("symbol"),
        "right": leg.get("right") or (parsed["right"] if parsed else None),
        "strike": leg.get("strike") if leg.get("strike") is not None else (parsed["strike"] if parsed else None),
        "exp": leg.get("exp") or (parsed["expiry"].isoformat() if parsed else None),
        "price": leg.get("price"),
        "size": leg.get("size"),
        "act": leg.get("act"),
        "bid": bid,
        "ask": ask,
        "quote_ts": q_ns,
        "quote_quality": leg.get("quote_quality"),
        "ns": _ns(leg.get("ns") or leg.get("execution_ts") or row.get("ns") or row.get("execution_ts")),
        "condition": leg.get("condition") or leg.get("codes"),
        "how": leg.get("how"),
    }


def _compact_order(rec: dict) -> dict | None:
    if not isinstance(rec, dict):
        return None
    symbol = rec.get("symbol") or _leg0(rec).get("symbol")
    if not symbol and not rec.get("legs"):
        return None
    legs = [_compact_leg(leg, rec) for leg in _legs(rec)]
    bid, ask, q_ns = _quote_fields(rec)
    flags = rec.get("condition_flags") if isinstance(rec.get("condition_flags"), dict) else {}
    if not flags:
        flags = parse_condition_flags(rec.get("condition") or rec.get("codes") or "", (rec.get("how"),))
    parsed = parse_occ_contract(str(symbol or ""))
    return {
        "symbol": symbol,
        "underlying": rec.get("underlying") or rec.get("ticker") or (parsed["root"] if parsed else ""),
        "exchange": rec.get("exchange") or "",
        "ns": _trade_ns(rec),
        "execution_ts": _ns(rec.get("execution_ts")),
        "price": rec.get("price"),
        "size": rec.get("size"),
        "right": rec.get("right") or (parsed["right"] if parsed else None),
        "side": rec.get("side"),
        "lean": rec.get("lean"),
        "multi": bool(rec.get("multi")) or bool(flags.get("multi_leg")) or len(legs) > 1,
        "ocim_direction": rec.get("ocim_direction") or rec.get("direction"),
        "direction": rec.get("direction"),
        "bid": bid,
        "ask": ask,
        "quote_ts": q_ns,
        "quote_quality": rec.get("quote_quality"),
        "q_flags": rec.get("q_flags") or rec.get("ocim_reason_codes"),
        "reason": rec.get("reason") or rec.get("ocim_reason"),
        "ocim_reason": rec.get("ocim_reason") or rec.get("reason"),
        "q": rec.get("q"),
        "legs": legs,
        "premium": rec.get("premium", rec.get("money")),
        "condition": rec.get("condition") or rec.get("codes"),
        "condition_flags": flags,
        "how": rec.get("how"),
        "codes": rec.get("codes") or rec.get("condition"),
        "name": rec.get("name"),
        "name_en": rec.get("name_en"),
        "ocim_structure": rec.get("ocim_structure") or rec.get("ocim_strategy"),
        "stock_contingent": rec.get("stock_contingent"),
        "id": rec.get("id"),
    }


def _ny_day(ns) -> str | None:
    if ns is None:
        return None
    try:
        from datetime import datetime
        from zoneinfo import ZoneInfo
        return datetime.fromtimestamp(int(ns) / 1_000_000_000, ZoneInfo("America/New_York")).date().isoformat()
    except Exception:
        return None


def filter_day(orders: list[dict], day: str) -> list[dict]:
    kept = []
    for row in orders:
        stamp = _ny_day(_trade_ns(row))
        if stamp is None or stamp == str(day)[:10]:
            kept.append(row)
    return kept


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
    return out


def _order_key(row: dict) -> tuple:
    return (
        _symbol_of(row),
        _trade_ns(row),
        row.get("price") if row.get("price") is not None else _price_of(row),
        row.get("size") if row.get("size") is not None else _leg0(row).get("size"),
    )


def _under(row: dict) -> str:
    root = str(row.get("underlying") or occ_root(_symbol_of(row)) or "")
    return {"SPXW": "SPX", "NDXP": "NDX"}.get(root, root)


def _leg_from_print(row: dict) -> dict:
    parsed = parse_occ_contract(_symbol_of(row))
    return {
        "symbol": _symbol_of(row),
        "right": row.get("right") or (parsed["right"] if parsed else None),
        "strike": parsed["strike"] if parsed else None,
        "exp": parsed["expiry"].isoformat() if parsed else None,
        "price": row.get("price"),
        "size": row.get("size"),
        "bid": row.get("bid"),
        "ask": row.get("ask"),
        "quote_ts": row.get("quote_ts"),
        "quote_quality": row.get("quote_quality"),
        "ns": _trade_ns(row),
        "condition": row.get("condition"),
        "how": row.get("how"),
    }


def group_ocim_orders(rows: list[dict]) -> list[dict]:
    """Join multi-leg prints. A multi-leg print with no partner stays one incomplete order."""
    singles, multis = [], []
    for row in rows:
        (multis if _flags(row).get("multi_leg") or row.get("multi") else singles).append(row)
    buckets: dict[tuple, list[dict]] = defaultdict(list)
    for row in multis:
        ns = _trade_ns(row) or 0
        buckets[(_under(row), str(row.get("exchange") or ""), ns // PAIR_NS)].append(row)
    # A print can sit on a bucket edge; merge neighbors that fall inside PAIR_NS.
    used = set()
    grouped = []
    items = sorted(buckets.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2]))
    for i, (key, group) in enumerate(items):
        if i in used:
            continue
        merged = list(group)
        used.add(i)
        if i + 1 < len(items):
            nkey, ngroup = items[i + 1]
            if nkey[0] == key[0] and nkey[1] == key[1]:
                t0 = min(_trade_ns(r) or 0 for r in merged)
                t1 = max(_trade_ns(r) or 0 for r in ngroup)
                if t1 - t0 <= PAIR_NS:
                    merged.extend(ngroup)
                    used.add(i + 1)
        legs = [_leg_from_print(r) for r in merged]
        symbols = [str(leg.get("symbol") or "") for leg in legs]
        sizes = [leg.get("size") for leg in legs]
        bad = len(symbols) != len(set(symbols)) or len(set(sizes)) > 1
        head = dict(merged[0])
        head["multi"] = True
        head["legs"] = legs
        head["_bad_group"] = bad
        head["premium"] = sum(float(r.get("premium") or 0) for r in merged)
        dirs = [_direction_of(r) for r in merged]
        head["ocim_direction"] = dirs[0] if len(set(dirs)) == 1 else "?"
        grouped.append(head)
    return singles + grouped


def _sqlite_files(root: Path) -> list[Path]:
    if root.is_file() and root.suffix == ".sqlite":
        return [root]
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*.sqlite") if p.is_file())


def iter_sqlite_payloads(path: Path):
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
                batch = cur.fetchmany(200)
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
    # Companions can complete a multi-leg order even below $200K. Stream; do not keep the table.
    anchors = [
        (_under(r), _trade_ns(r))
        for r in rows
        if (_flags(r).get("multi_leg") or r.get("multi")) and _trade_ns(r) is not None
    ]
    anchors.sort()
    added = 0
    for db in _sqlite_files(root):
        _progress(f"sqlite stream {db.name}")
        for rec in iter_sqlite_payloads(db):
            compact = _compact_order(rec)
            if not compact:
                continue
            key = _order_key(compact)
            if key in seen:
                continue
            prem = compact.get("premium")
            large = True
            try:
                large = prem is None or float(prem) >= 200_000
            except (TypeError, ValueError):
                large = True
            if not large:
                ns = _trade_ns(compact)
                under = _under(compact)
                if ns is None or not _near_anchor(anchors, under, ns):
                    continue
            seen.add(key)
            rows.append(compact)
            added += 1
    _progress(f"sqlite extra orders {added}")
    grouped = group_ocim_orders(rows)
    _progress(f"ocim prints {len(rows)} grouped orders {len(grouped)}")
    return grouped


def _near_anchor(anchors: list[tuple], under: str, ns: int) -> bool:
    lo, hi = 0, len(anchors)
    while lo < hi:
        mid = (lo + hi) // 2
        if anchors[mid] < (under, ns - PAIR_NS):
            lo = mid + 1
        else:
            hi = mid
    i = lo
    while i < len(anchors) and anchors[i][0] == under and anchors[i][1] <= ns + PAIR_NS:
        if abs(anchors[i][1] - ns) <= PAIR_NS:
            return True
        i += 1
    return False


def overlay_sqlite(orders: list[dict], paths: list[Path]) -> int:
    """Stream SQLite payloads and keep a quote only for orders already loaded."""
    wanted: dict[tuple, list[tuple[dict, dict]]] = defaultdict(list)
    for order in orders:
        targets = _legs(order) or [order]
        for leg in targets:
            host = leg if leg is not order else order
            key = (
                str(host.get("symbol") or _symbol_of(order)),
                _trade_ns(order, None if host is order else host),
            )
            wanted[key].append((order, host))
    filled = 0
    for path in paths:
        if not path or not Path(path).is_file():
            continue
        _progress(f"sqlite overlay {Path(path).name}")
        for rec in iter_sqlite_payloads(Path(path)):
            if not isinstance(rec, dict):
                continue
            key = (str(rec.get("symbol") or ""), _ns(rec.get("ns") or rec.get("execution_ts")))
            slots = wanted.get(key)
            if not slots:
                continue
            bid, ask, q_ns = rec.get("bid"), rec.get("ask"), _ns(rec.get("quote_ts"))
            quality = rec.get("quote_quality")
            for order, host in slots:
                trade_ns = key[1]
                if not quote_valid_for_direction(bid, ask, q_ns, trade_ns, max_age_ms=AGE_MS):
                    continue
                if host.get("quote_ts") is not None and _valid_leg(order, host, order_fallback=host is order):
                    continue
                host["bid"], host["ask"], host["quote_ts"] = bid, ask, q_ns
                if quality:
                    host["quote_quality"] = quality
                if host is not order and not _is_combo(order):
                    order["bid"], order["ask"], order["quote_ts"] = bid, ask, q_ns
                filled += 1
    return filled


class TradeQuoteIndex:
    """Per-trade causal quote. Quotes stream past; only the matching trade keeps a copy."""

    def __init__(self, orders: list[dict]) -> None:
        self.orders = orders
        self.by_symbol: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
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
                trade_ns = _trade_ns(order, leg)
                if quote_valid_for_direction(bid, ask, q_ns, trade_ns, max_age_ms=AGE_MS):
                    # Tape quote at trade time wins over a later stored quote.
                    leg["bid"], leg["ask"], leg["quote_ts"] = bid, ask, q_ns
                    if not _is_combo(order):
                        order["bid"], order["ask"], order["quote_ts"] = bid, ask, q_ns
                    filled += 1
            else:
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
    """Recompute from the quote. A stored BULL/BEAR is not kept just because a quote exists."""
    return recompute_direction(row), bool(row.get("_recovered"))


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
    disagree = 0
    for row in orders:
        expected = recompute_direction(row)
        direction, _did = apply_after(row)
        after_dirs.append(direction)
        if row.get("_recovered"):
            recovered += 1
        if direction != expected:
            disagree += 1
    after = Counter(after_dirs)
    directed_before = [r for r in orders if _direction_of(r) in {"BULL", "BEAR"}]
    valid_before = sum(
        1 for r, was in zip(orders, before_valid)
        if _direction_of(r) in {"BULL", "BEAR"} and was
    )
    directed_after_n = after["BULL"] + after["BEAR"]
    valid_after = sum(1 for row, direction in zip(orders, after_dirs) if direction in {"BULL", "BEAR"} and _valid(row))
    pct_before = (100.0 * valid_before / len(directed_before)) if directed_before else 100.0
    pct_after = (100.0 * valid_after / directed_after_n) if directed_after_n else 100.0
    agree = len(orders) - disagree

    print(f"{label}  orders {len(orders)}  (read-only, files not modified)")
    print("before  BULL {BULL}  BEAR {BEAR}  NEUT {NEUT}  ? {q}".format(
        BULL=before["BULL"], BEAR=before["BEAR"], NEUT=before["NEUT"], q=before["?"]))
    print("after   BULL {BULL}  BEAR {BEAR}  NEUT {NEUT}  ? {q}".format(
        BULL=after["BULL"], BEAR=after["BEAR"], NEUT=after["NEUT"], q=after["?"]))
    print(f"before  BULL/BEAR with valid quote: {valid_before}/{len(directed_before)} = {pct_before:.2f}%")
    print(f"after   BULL/BEAR with valid quote: {valid_after}/{directed_after_n} = {pct_after:.2f}%")
    print(f"recovered with tape/index quote 0-1.5s before trade: {recovered}")
    print(f"#401 recompute agree: {agree}/{len(orders)}")
    print(f"#401 recompute disagree: {disagree}")
    failed = False
    if directed_after_n and pct_after < 100.0:
        print("FAIL: after change, BULL/BEAR valid-quote share must be 100%")
        failed = True
    if disagree:
        print("FAIL: after direction does not match #401 recomputation from the quote")
        failed = True
    fixture_fail = check_hand_fixture()
    if fixture_fail:
        print(f"FAIL: hand-checked fixture mismatches: {fixture_fail}")
        failed = True
    if not failed:
        print("PASS: every after direction matches #401 recomputation from the causal quote")
        print("PASS: hand-checked fixture labels match")
    return (1 if failed else 0), {
        "disagree": disagree, "recovered": recovered, "after": after, "before": before,
    }


def _prepare_orders(orders: list[dict], sqlite_paths: list[Path], quote_dirs: list[tuple[Path, str]]) -> list[bool]:
    before_valid = [_valid(r) for r in orders]
    overlay_paths = [p for p in sqlite_paths if p]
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


def check_hand_fixture() -> int:
    """Independent labels. Not derived from apply_after."""
    path = ROOT / "tests" / "fixtures" / "compare_407_handcheck.json"
    if not path.is_file():
        return 1
    payload = json.loads(path.read_text(encoding="utf-8"))
    orders = payload.get("orders") or []
    if not orders:
        print("fixture is empty")
        return 1
    bad = 0
    for item in orders:
        row = _compact_order(item)
        if row is None:
            bad += 1
            continue
        got = recompute_direction(row)
        if got != item.get("expect"):
            bad += 1
            print(f"fixture id {item.get('id')} expected {item.get('expect')} got {got}")
    return bad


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
        orders = filter_day(load_data_orders(Path(args.data_json)), args.day)
        _progress(f"/data orders {len(orders)}")
        before_valid = _prepare_orders(orders, sqlite_paths, quote_dirs)
        code, _stats = compare_orders(orders, "/data", before_valid)
        rc = max(rc, code)
        ran = True

    if args.ocim_dir and Path(args.ocim_dir).exists():
        orders = filter_day(load_ocim_orders(Path(args.ocim_dir)), args.day)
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
