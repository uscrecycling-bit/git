"""Offline DuckDB ASOF match + single-leg direction recompute for OCIM-01.

Observation only. PRODUCTION_WEIGHT stays 0.0. Never calls Alpaca.
Reads local OCIM-01 / NBBO sidecars (plain jsonl and zstd) and the private
sqrc-data archive tables. Matching is DuckDB ASOF JOIN with quote_ts <= trade_ts.
Direction reuses the live classifier; this module does not copy Lee-Ready rules.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from quant_lab.live_flow_view import option_aggressor
from quant_lab.live_record_io import list_day_files, load_day_records
from quant_lab.live_tape import PRIOR_QUOTE_MAX_MS, Tape
from quant_lab.ocim_v3.archive import list_day_table_paths, read_day_table
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT, QUOTE_AGE_MS
from quant_lab.ocim_v3.recording import parse_condition_flags, parse_contract, quote_age_ms

assert PRODUCTION_WEIGHT == 0.0

SCHEMA = "sqrc-duckdb-recompute-v1"
MAX_FILE_BYTES = 100 * 1024 * 1024
PARQUET_COMPRESSION = "zstd"
PARQUET_COMPRESSION_LEVEL = 9
PARQUET_ROW_CHUNK = 75_000
MEMORY_LIMIT = os.environ.get("SQRC_DUCKDB_MEMORY_LIMIT", "2GB")
THREADS = int(os.environ.get("SQRC_DUCKDB_THREADS", "2") or 2)

SIDE_TO_BADGE = {
    "bull": "BULL",
    "bear": "BEAR",
    "mid": "NEUT",
    "neut": "NEUT",
    "pin": "NEUT",
    "unk": "?",
    "": "?",
}

MATCH_COLUMNS = (
    "schema",
    "day",
    "event_key",
    "symbol",
    "ticker",
    "right",
    "opt_right",
    "price",
    "size",
    "premium",
    "execution_ts",
    "trade_ts",
    "ts",
    "contract",
    "quote_ts",
    "quote_age_ms",
    "bid",
    "ask",
    "bid_size",
    "ask_size",
    "quote_source",
    "matched",
    "single_leg",
    "before_side",
    "before_direction",
    "before_dir_source",
    "after_side",
    "after_direction",
    "after_dir_source",
    "aggressor_label",
    "prev",
    "production_weight",
)


def duckdb_available() -> bool:
    try:
        import duckdb  # noqa: F401
        return True
    except Exception:
        return False


def require_duckdb():
    try:
        import duckdb
    except ImportError as exc:
        raise RuntimeError(
            "duckdb is required for offline option recompute; "
            "pip install -r requirements-duckdb.txt"
        ) from exc
    return duckdb


def require_pyarrow():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "pyarrow is required to write Parquet; pip install -r requirements-duckdb.txt"
        ) from exc
    return pa, pq


def _connect():
    duckdb = require_duckdb()
    con = duckdb.connect(database=":memory:")
    con.execute(f"SET memory_limit='{MEMORY_LIMIT}'")
    con.execute(f"SET threads={max(1, THREADS)}")
    try:
        con.execute("SET preserve_insertion_order=false")
    except Exception:
        pass
    return con


def _finite(value) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out and out not in (float("inf"), float("-inf")) else None


def _int(value) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _day_of(day: str) -> str:
    return str(day)[:10]


def badge_of(side: str | None) -> str:
    text = str(side or "").strip()
    upper = text.upper()
    if upper in {"BULL", "BEAR", "NEUT", "?"}:
        return upper
    return SIDE_TO_BADGE.get(text.lower(), "?")


def call_put(right: str | None) -> str:
    text = str(right or "").strip().upper()
    if text in {"C", "CALL"}:
        return "Call"
    if text in {"P", "PUT"}:
        return "Put"
    return ""


def ticker_of(row: dict) -> str:
    for key in ("underlying", "root", "ticker"):
        raw = str(row.get(key) or "").strip().upper()
        if raw:
            return raw
    spec = parse_contract(str(row.get("symbol") or ""))
    return str(spec.get("root") or "").upper()


def recorded_side(row: dict) -> str:
    for key in ("side", "ocim_tier", "direction"):
        raw = str(row.get(key) or "").strip().lower()
        if raw in {"bull", "bear", "mid", "neut", "unk"}:
            return "unk" if raw == "neut" and key != "side" else raw
        if raw in {"bullish"}:
            return "bull"
        if raw in {"bearish"}:
            return "bear"
    ocim = str(row.get("ocim_direction") or "").strip().upper()
    if ocim == "BULL":
        return "bull"
    if ocim == "BEAR":
        return "bear"
    if ocim == "NEUT":
        return "mid"
    return "unk"


def is_single_leg_trade(row: dict) -> bool:
    """True when the print is not a multi-leg / combo leg. CSP helper was removed in #376."""
    if row.get("multi"):
        return False
    flags = row.get("condition_flags")
    if isinstance(flags, dict) and flags.get("multi_leg"):
        return False
    codes = row.get("condition") or row.get("codes") or ""
    parsed = parse_condition_flags(codes)
    if parsed.get("multi_leg"):
        return False
    legs = row.get("legs")
    if isinstance(legs, list) and len(legs) > 1:
        return False
    return True


def recorded_dir_source(row: dict) -> str:
    raw = str(row.get("dir_source") or "").strip()
    if raw:
        return raw
    quality = str(row.get("quote_quality") or "").strip()
    if quality:
        return quality
    return "RECORDED"


def _how_of(row: dict) -> str:
    how = str(row.get("how") or "")
    flags = row.get("condition_flags")
    if not isinstance(flags, dict):
        flags = parse_condition_flags(row.get("condition") or row.get("codes") or "")
    if flags.get("stock_tied") and "STOCK-TIED" not in how.upper() and "STOCK_TIED" not in how.upper():
        how = (how + " STOCK-TIED").strip()
    return how


def resolve_roots(data_root: str | Path) -> dict[str, Path]:
    """Accept a git checkout, a live_window folder, or a sqrc-data archive root."""
    root = Path(data_root)
    candidates = {
        "ocim01": [
            root / "data" / "live_window" / "ocim01",
            root / "live_window" / "ocim01",
            root / "ocim01",
        ],
        "nbbo": [
            root / "data" / "live_window" / "nbbo",
            root / "live_window" / "nbbo",
            root / "nbbo",
        ],
        "trades": [
            root / "option_ocim_trades",
            root / "data" / "option_ocim_trades",
        ],
        "quotes": [
            root / "option_ocim_quotes",
            root / "data" / "option_ocim_quotes",
        ],
    }
    out: dict[str, Path] = {}
    for key, paths in candidates.items():
        for path in paths:
            if path.is_dir():
                out[key] = path
                break
    return out


def default_out_dir(data_root: str | Path, day: str) -> Path:
    root = Path(data_root)
    live = root / "data" / "live_window"
    if live.is_dir() or (root / "data").is_dir():
        return live / "duckdb_recompute" / _day_of(day)
    return root / "duckdb_recompute" / _day_of(day)


def _load_live_day(directory: Path | None, day: str) -> list[dict]:
    if directory is None or not directory.is_dir():
        return []
    return load_day_records(directory, day)


def _load_archive_day(directory: Path | None, day: str) -> list[dict]:
    if directory is None or not directory.is_dir():
        return []
    return read_day_table(directory, day)


def load_inputs(day: str, data_root: str | Path) -> tuple[list[dict], list[dict], dict]:
    """Load trades and quote events. Missing sources stay empty; nothing is invented."""
    day = _day_of(day)
    roots = resolve_roots(data_root)
    ocim_rows = _load_live_day(roots.get("ocim01"), day)
    nbbo_rows = _load_live_day(roots.get("nbbo"), day)
    archive_trades = _load_archive_day(roots.get("trades"), day)
    archive_quotes = _load_archive_day(roots.get("quotes"), day)

    trades: list[dict] = []
    by_key: dict[str, dict] = {}
    for row in [*ocim_rows, *archive_trades]:
        trade = normalize_trade(row, day)
        if trade is None:
            continue
        key = _trade_join_key(trade)
        kept = by_key.get(key)
        if kept is None:
            by_key[key] = trade
            trades.append(trade)
            continue
        merge_trade_quote(kept, trade)

    nbbo_by_key = {}
    for row in nbbo_rows:
        key = _nbbo_trade_key(row)
        if key:
            nbbo_by_key[key] = row
    for trade in trades:
        saved = nbbo_by_key.get(_trade_join_key(trade))
        if not saved:
            continue
        if trade.get("before_side") in (None, "", "unk"):
            trade["before_side"] = recorded_side(saved)
            trade["before_direction"] = badge_of(trade["before_side"])
        if saved.get("dir_source"):
            trade["before_dir_source"] = str(saved.get("dir_source"))
        elif saved.get("ocim_direction") and trade.get("before_dir_source") in (None, "", "RECORDED"):
            trade["before_dir_source"] = recorded_dir_source(saved)

    quotes: list[dict] = []
    quotes.extend(quotes_from_rows(nbbo_rows, source="nbbo"))
    quotes.extend(quotes_from_ocim_trades(ocim_rows, source="ocim01"))
    quotes.extend(quotes_from_ocim_trades(archive_trades, source="archive_trades"))
    quotes.extend(quotes_from_rows(archive_quotes, source="archive_quotes"))
    quotes = dedupe_quotes(quotes)

    meta = {
        "roots": {k: str(v) for k, v in roots.items()},
        "ocim01_rows": len(ocim_rows),
        "nbbo_rows": len(nbbo_rows),
        "archive_trades": len(archive_trades),
        "archive_quotes": len(archive_quotes),
        "trades": len(trades),
        "quotes": len(quotes),
        "live_files": {
            "ocim01": [str(p) for p in list_day_files(roots["ocim01"], day)] if "ocim01" in roots else [],
            "nbbo": [str(p) for p in list_day_files(roots["nbbo"], day)] if "nbbo" in roots else [],
        },
        "archive_files": {
            "trades": [str(p) for p in list_day_table_paths(roots["trades"], day)] if "trades" in roots else [],
            "quotes": [str(p) for p in list_day_table_paths(roots["quotes"], day)] if "quotes" in roots else [],
        },
    }
    return trades, quotes, meta


def _nbbo_trade_key(row: dict) -> str | None:
    symbol, ns, price, size = row.get("symbol"), row.get("ns"), row.get("price"), row.get("size")
    if not symbol or ns is None or price is None or size is None:
        return None
    try:
        return f"{symbol}|{int(ns)}|{float(price):.8f}|{int(float(size))}"
    except (TypeError, ValueError):
        return None


def _trade_join_key(trade: dict) -> str:
    return f"{trade['symbol']}|{int(trade['execution_ts'])}|{float(trade['price']):.8f}|{int(float(trade['size']))}"


def _row_quote_rank(trade: dict) -> tuple:
    bid, ask, q_ts = trade.get("row_bid"), trade.get("row_ask"), trade.get("row_quote_ts")
    causal = (
        bid is not None and ask is not None and q_ts is not None
        and int(q_ts) <= int(trade["execution_ts"])
    )
    return (1 if causal else 0, 1 if bid is not None and ask is not None else 0)


def merge_trade_quote(kept: dict, later: dict) -> dict:
    """Keep the first trade identity, but copy a causal quote from any later copy."""
    if _row_quote_rank(later) > _row_quote_rank(kept):
        kept["row_bid"] = later.get("row_bid")
        kept["row_ask"] = later.get("row_ask")
        kept["row_quote_ts"] = later.get("row_quote_ts")
    for key in ("condition", "how", "quote_quality"):
        if kept.get(key) in (None, "") and later.get(key) not in (None, ""):
            kept[key] = later[key]
    if kept.get("before_side") in (None, "", "unk") and later.get("before_side") not in (None, "", "unk"):
        kept["before_side"] = later["before_side"]
        kept["before_direction"] = later.get("before_direction")
    return kept


def normalize_trade(row: dict, day: str) -> dict | None:
    if not isinstance(row, dict):
        return None
    symbol = row.get("symbol")
    ns = _int(row.get("execution_ts") if row.get("execution_ts") is not None else row.get("ns"))
    price = _finite(row.get("price"))
    size = _finite(row.get("size"))
    if not symbol or ns is None or price is None or size is None:
        return None
    spec = parse_contract(str(symbol))
    right = row.get("right") or spec.get("right")
    premium = _finite(row.get("premium"))
    if premium is None:
        shares = spec.get("multiplier") or 100.0
        premium = abs(price * size * float(shares))
    event_key = row.get("event_key") or _trade_join_key(
        {"symbol": symbol, "execution_ts": ns, "price": price, "size": size}
    )
    before_side = recorded_side(row)
    return {
        "day": day,
        "event_key": str(event_key),
        "symbol": str(symbol),
        "ticker": ticker_of(row) or ticker_of({"symbol": symbol}),
        "right": None if right in (None, "") else str(right).upper()[:1],
        "opt_right": call_put(right),
        "price": float(price),
        "size": float(size),
        "premium": float(premium),
        "execution_ts": int(ns),
        "trade_ts": int(ns),
        "condition": row.get("condition"),
        "condition_flags": row.get("condition_flags"),
        "how": _how_of(row),
        "single_leg": is_single_leg_trade(row),
        "before_side": before_side,
        "before_direction": badge_of(before_side),
        "before_dir_source": recorded_dir_source(row),
        "quote_quality": row.get("quote_quality"),
        "row_bid": _finite(row.get("bid")),
        "row_ask": _finite(row.get("ask")),
        "row_quote_ts": _int(row.get("quote_ts")),
    }


def _quote_event(symbol, bid, ask, quote_ts, *, source: str, bid_size=None, ask_size=None) -> dict | None:
    bid_f, ask_f, q_ns = _finite(bid), _finite(ask), _int(quote_ts)
    if not symbol or bid_f is None or ask_f is None or q_ns is None:
        return None
    if bid_f <= 0 or ask_f <= 0:
        return None
    return {
        "symbol": str(symbol),
        "bid": bid_f,
        "ask": ask_f,
        "quote_ts": int(q_ns),
        "bid_size": _int(bid_size),
        "ask_size": _int(ask_size),
        "quote_source": source,
    }


def quotes_from_rows(rows: list[dict], *, source: str) -> list[dict]:
    out = []
    for row in rows or ():
        if not isinstance(row, dict):
            continue
        symbol = row.get("symbol")
        bid = row.get("bid") if row.get("bid") is not None else row.get("bp")
        ask = row.get("ask") if row.get("ask") is not None else row.get("ap")
        quote_ts = row.get("quote_ts") if row.get("quote_ts") is not None else row.get("t")
        event = _quote_event(
            symbol, bid, ask, quote_ts,
            source=source,
            bid_size=row.get("bid_size", row.get("bs")),
            ask_size=row.get("ask_size", row.get("as")),
        )
        if event:
            out.append(event)
        nested = row.get("post_trade_quote")
        if isinstance(nested, dict):
            post = _quote_event(
                symbol,
                nested.get("bid"),
                nested.get("ask"),
                nested.get("quote_ts"),
                source=f"{source}_post",
                bid_size=nested.get("bid_size"),
                ask_size=nested.get("ask_size"),
            )
            if post:
                out.append(post)
    return out


def quotes_from_ocim_trades(rows: list[dict], *, source: str) -> list[dict]:
    return quotes_from_rows(rows, source=source)


def dedupe_quotes(quotes: list[dict]) -> list[dict]:
    seen: dict[tuple, dict] = {}
    for row in quotes:
        key = (row["symbol"], int(row["quote_ts"]), float(row["bid"]), float(row["ask"]))
        seen[key] = row
    out = list(seen.values())
    out.sort(key=lambda r: (r["symbol"], int(r["quote_ts"]), r["quote_source"]))
    return out


ASOF_SQL = """
SELECT
    t.event_key,
    t.symbol,
    t.ticker,
    t.right,
    t.opt_right,
    t.price,
    t.size,
    t.premium,
    t.execution_ts,
    t.trade_ts,
    t.single_leg,
    t.before_side,
    t.before_direction,
    t.before_dir_source,
    t.how,
    t.condition,
    q.quote_ts AS matched_quote_ts,
    q.bid AS matched_bid,
    q.ask AS matched_ask,
    q.bid_size AS matched_bid_size,
    q.ask_size AS matched_ask_size,
    q.quote_source AS matched_quote_source,
    CASE
        WHEN q.quote_ts IS NULL THEN NULL
        ELSE (t.execution_ts - q.quote_ts) / 1000000.0
    END AS quote_age_ms
FROM trades t
ASOF LEFT JOIN quotes q
    ON t.symbol = q.symbol
   AND t.execution_ts >= q.quote_ts
ORDER BY t.execution_ts, t.event_key
"""


def asof_match(trades: list[dict], quotes: list[dict]) -> list[dict]:
    """Latest prior quote per contract. Strictly quote_ts <= trade_ts."""
    if not trades:
        return []
    pa, pq = require_pyarrow()
    con = _connect()
    tmp = Path(tempfile.mkdtemp(prefix="sqrc-duckdb-asof-"))
    try:
        trade_path = tmp / "trades.parquet"
        quote_path = tmp / "quotes.parquet"
        _write_table(trade_path, [_trade_asof_row(t) for t in trades], pa, pq)
        quote_rows = quotes or [{
            "symbol": "",
            "bid": None,
            "ask": None,
            "quote_ts": None,
            "bid_size": None,
            "ask_size": None,
            "quote_source": None,
        }]
        _write_table(quote_path, quote_rows, pa, pq)
        con.execute(f"CREATE TABLE trades AS SELECT * FROM read_parquet('{trade_path.as_posix()}')")
        con.execute(f"CREATE TABLE quotes AS SELECT * FROM read_parquet('{quote_path.as_posix()}') WHERE symbol <> ''")
        rel = con.execute(ASOF_SQL)
        cols = [d[0] for d in rel.description]
        matched = []
        by_key = {t["event_key"]: t for t in trades}
        while True:
            batch = rel.fetchmany(5000)
            if not batch:
                break
            for rec in batch:
                row = {cols[i]: rec[i] for i in range(len(cols))}
                base = dict(by_key[row["event_key"]])
                q_ts = _int(row.get("matched_quote_ts"))
                t_ts = int(base["execution_ts"])
                if q_ts is not None and q_ts > t_ts:
                    raise RuntimeError("ASOF JOIN returned a future quote; causal gate failed")
                age = None if q_ts is None else quote_age_ms(t_ts, q_ts)
                if age is not None and age < 0:
                    raise RuntimeError("negative quote_age_ms; causal gate failed")
                base.update({
                    "quote_ts": q_ts,
                    "quote_age_ms": None if age is None else round(float(age), 3),
                    "bid": _finite(row.get("matched_bid")),
                    "ask": _finite(row.get("matched_ask")),
                    "bid_size": _int(row.get("matched_bid_size")),
                    "ask_size": _int(row.get("matched_ask_size")),
                    "quote_source": row.get("matched_quote_source"),
                    "matched": q_ts is not None,
                })
                matched.append(base)
        return matched
    finally:
        con.close()
        for path in tmp.glob("*"):
            try:
                path.unlink()
            except OSError:
                pass
        try:
            tmp.rmdir()
        except OSError:
            pass


def _trade_asof_row(trade: dict) -> dict:
    return {
        "event_key": trade["event_key"],
        "symbol": trade["symbol"],
        "ticker": trade["ticker"],
        "right": trade.get("right"),
        "opt_right": trade.get("opt_right"),
        "price": trade["price"],
        "size": trade["size"],
        "premium": trade["premium"],
        "execution_ts": int(trade["execution_ts"]),
        "trade_ts": int(trade["trade_ts"]),
        "single_leg": bool(trade.get("single_leg")),
        "before_side": trade.get("before_side"),
        "before_direction": trade.get("before_direction"),
        "before_dir_source": trade.get("before_dir_source"),
        "how": trade.get("how") or "",
        "condition": None if trade.get("condition") is None else str(trade.get("condition")),
    }


def _dir_source_after(side: str, aggressor: dict, quote_used: bool) -> str:
    label = str(aggressor.get("label") or "")
    if label in {"Ask", "Near Ask", "Bid", "Near Bid"}:
        return "NBBO"
    if label in {"Tick+", "Tick-"}:
        return "TICK"
    if label == "Mid" or side == "mid":
        return "MID"
    if quote_used and side in {"bull", "bear"}:
        return "NBBO"
    return "UNKNOWN"


def classify_matched(rows: list[dict]) -> list[dict]:
    """Recompute single-leg direction with the live Tape classifier."""
    tape = Tape([])
    ordered = sorted(rows, key=lambda r: (int(r["execution_ts"]), str(r["event_key"])))
    out = []
    for row in ordered:
        tape._note_opt_print(row["symbol"], int(row["execution_ts"]), float(row["price"]))
        prev = tape.prev_opt_price(row["symbol"], int(row["execution_ts"]), float(row["price"]))
        after_side = row.get("before_side") or "unk"
        after_source = "MULTI_LEG"
        aggressor_label = ""
        quote_used = False
        if row.get("single_leg"):
            q_ts = row.get("quote_ts")
            bid, ask = row.get("bid"), row.get("ask")
            classify_row = {
                "symbol": row["symbol"],
                "right": row.get("right"),
                "price": row["price"],
                "ns": int(row["execution_ts"]),
                "size": row.get("size"),
                "q": [bid, ask, q_ts] if bid is not None and ask is not None and q_ts is not None else [None, None, None],
                "prev": prev,
                "multi": False,
                "side": "unk",
                "how": row.get("how") or "",
                "condition": row.get("condition"),
                "codes": row.get("condition"),
            }
            after_side = tape.classify_single_leg(classify_row)
            gated_bid, gated_ask = bid, ask
            if q_ts is not None and int(q_ts) > int(row["execution_ts"]):
                gated_bid = gated_ask = None
            elif q_ts is not None and (int(row["execution_ts"]) - int(q_ts)) / 1_000_000.0 > PRIOR_QUOTE_MAX_MS:
                gated_bid = gated_ask = None
            quote_used = gated_bid is not None and gated_ask is not None
            aggressor = option_aggressor({
                "price": row["price"],
                "bid": gated_bid,
                "ask": gated_ask,
                "prev": prev,
            })
            aggressor_label = aggressor.get("label") or ""
            after_source = classify_row.get("dir_source") or _dir_source_after(after_side, aggressor, quote_used)
            if "STOCK-TIED" in str(row.get("how") or "").upper() or str(row.get("condition") or "").strip().lower() == "n":
                after_source = "STOCK_TIED"
        packed = dict(row)
        packed.update({
            "schema": SCHEMA,
            "ts": str(row["execution_ts"]),
            "contract": row["symbol"],
            "after_side": after_side,
            "after_direction": badge_of(after_side),
            "after_dir_source": after_source,
            "aggressor_label": aggressor_label,
            "prev": prev,
            "production_weight": PRODUCTION_WEIGHT,
        })
        out.append(packed)
    return out


def count_by(rows: list[dict], *, when: str) -> dict:
    """Counts by ticker, Call/Put, dir_source. when is 'before' or 'after'."""
    side_key = f"{when}_direction"
    src_key = f"{when}_dir_source"
    buckets: dict[tuple, dict] = {}
    totals = {"BULL": 0, "BEAR": 0, "NEUT": 0, "?": 0, "prints": 0}
    for row in rows:
        if not row.get("single_leg"):
            continue
        ticker = row.get("ticker") or "?"
        right = row.get("opt_right") or ""
        source = str(row.get(src_key) or "UNKNOWN")
        direction = row.get(side_key) if row.get(side_key) in {"BULL", "BEAR", "NEUT", "?"} else "?"
        key = (ticker, right, source)
        bucket = buckets.setdefault(key, {"BULL": 0, "BEAR": 0, "NEUT": 0, "?": 0, "prints": 0})
        bucket[direction] += 1
        bucket["prints"] += 1
        totals[direction] += 1
        totals["prints"] += 1
    grouped = [
        {"ticker": ticker, "right": right, "dir_source": source, **counts}
        for (ticker, right, source), counts in sorted(buckets.items())
    ]
    return {"totals": totals, "groups": grouped}


def summarize(rows: list[dict], meta: dict, day: str) -> dict:
    matched = sum(1 for r in rows if r.get("matched"))
    ages = [r["quote_age_ms"] for r in rows if r.get("quote_age_ms") is not None]
    ages_sorted = sorted(ages)
    def pct(p):
        if not ages_sorted:
            return None
        idx = min(len(ages_sorted) - 1, max(0, int(round((p / 100.0) * (len(ages_sorted) - 1)))))
        return ages_sorted[idx]
    before = count_by(rows, when="before")
    after = count_by(rows, when="after")
    return {
        "schema": SCHEMA,
        "day": day,
        "production_weight": PRODUCTION_WEIGHT,
        "classifier": "quant_lab.live_tape.Tape.classify_single_leg",
        "match": "duckdb_asof_quote_ts_le_trade_ts",
        "quote_age_limit_ms": QUOTE_AGE_MS,
        "trades": len(rows),
        "single_leg": sum(1 for r in rows if r.get("single_leg")),
        "matched": matched,
        "unmatched": len(rows) - matched,
        "quote_age_ms_p50": pct(50),
        "quote_age_ms_p90": pct(90),
        "before": before,
        "after": after,
        "inputs": meta,
        "note": "Observation only. Not investment advice.",
    }


def _write_table(path: Path, rows: list[dict], pa, pq) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        table = pa.Table.from_pylist([{"_empty": True}])
        pq.write_table(table, path, compression=PARQUET_COMPRESSION, compression_level=PARQUET_COMPRESSION_LEVEL)
        return
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, path, compression=PARQUET_COMPRESSION, compression_level=PARQUET_COMPRESSION_LEVEL)


def _public_row(row: dict) -> dict:
    out = {}
    for key in MATCH_COLUMNS:
        value = row.get(key)
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        out[key] = value
    return out


def write_parquet_capped(directory: Path, stem: str, rows: list[dict], *, max_bytes: int = MAX_FILE_BYTES) -> list[Path]:
    """Write zstd Parquet. Split so no single file exceeds max_bytes (hard cap 100 MB)."""
    pa, pq = require_pyarrow()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    cap = min(int(max_bytes), MAX_FILE_BYTES)
    if cap <= 0:
        raise ValueError("max_bytes must be positive")
    public = [_public_row(r) if "event_key" in r else r for r in rows]
    written: list[Path] = []

    def dump(chunk: list[dict], part: int) -> Path:
        name = f"{stem}.parquet" if part == 0 else f"{stem}.part{part:03d}.parquet"
        path = directory / name
        tmp = path.with_name(path.name + ".tmp")
        table = pa.Table.from_pylist(chunk) if chunk else pa.Table.from_pylist([{"_empty": True}])
        pq.write_table(
            table,
            tmp,
            compression=PARQUET_COMPRESSION,
            compression_level=PARQUET_COMPRESSION_LEVEL,
            row_group_size=min(PARQUET_ROW_CHUNK, max(1, len(chunk) or 1)),
        )
        os.replace(tmp, path)
        return path

    if not public:
        written.append(dump([], 0))
        return written

    start = 0
    part = 0
    n = len(public)
    while start < n:
        lo, hi = start + 1, n
        best = start + 1
        # Grow until the measured file would exceed the cap.
        probe = min(n, start + PARQUET_ROW_CHUNK)
        path = dump(public[start:probe], part if start else 0)
        size = path.stat().st_size
        if size <= cap:
            # Try to fit more rows if this was not the tail.
            end = probe
            while end < n:
                nxt = min(n, end + PARQUET_ROW_CHUNK)
                path.unlink()
                trial = dump(public[start:nxt], part if start else 0)
                if trial.stat().st_size <= cap:
                    end = nxt
                    path = trial
                else:
                    trial.unlink()
                    path = dump(public[start:end], part if start else 0)
                    break
            written.append(path)
            if path.stat().st_size > cap:
                raise RuntimeError(f"{path} exceeds {cap} bytes")
            start = end
            part = 1 if part == 0 else part + 1
            continue
        path.unlink()
        # Binary search the largest prefix that fits.
        best = start + 1
        lo, hi = start + 1, probe
        while lo <= hi:
            mid = (lo + hi) // 2
            trial = dump(public[start:mid], 99)
            ok = trial.stat().st_size <= cap
            trial.unlink()
            if ok:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        path = dump(public[start:best], part if start else 0)
        if path.stat().st_size > cap:
            raise RuntimeError(f"single row exceeds {cap} bytes")
        written.append(path)
        start = best
        part = 1 if part == 0 else part + 1
    # If we split, the first file was written as stem.parquet; later parts use partNNN.
    # When the first chunk already split, keep names consistent: first stays stem.parquet.
    for path in written:
        if path.stat().st_size > MAX_FILE_BYTES:
            raise RuntimeError(f"{path} exceeds 100 MB")
    return written


def write_outputs(out_dir: Path, rows: list[dict], summary: dict) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    match_files = write_parquet_capped(out_dir, "matches", rows)
    summary_rows = []
    for when in ("before", "after"):
        block = summary[when]
        for group in block["groups"]:
            summary_rows.append({"when": when, **group, "production_weight": PRODUCTION_WEIGHT})
    count_files = write_parquet_capped(out_dir, "counts", summary_rows)
    summary_path = out_dir / "summary.json"
    payload = dict(summary)
    payload["files"] = {
        "matches": [p.name for p in match_files],
        "counts": [p.name for p in count_files],
        "summary": summary_path.name,
    }
    tmp = summary_path.with_name(summary_path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, summary_path)
    return payload


def run_recompute(
    day: str,
    data_root: str | Path,
    *,
    out_dir: str | Path | None = None,
) -> dict:
    day = _day_of(day)
    trades, quotes, meta = load_inputs(day, data_root)
    matched = asof_match(trades, quotes)
    classified = classify_matched(matched)
    summary = summarize(classified, meta, day)
    dest = Path(out_dir) if out_dir else default_out_dir(data_root, day)
    return write_outputs(dest, classified, summary)


def format_summary_text(summary: dict) -> str:
    before = (summary.get("before") or {}).get("totals") or {}
    after = (summary.get("after") or {}).get("totals") or {}
    lines = [
        f"DuckDB 离线重算 {summary.get('day')}",
        f"成交 {summary.get('trades')} · 单腿 {summary.get('single_leg')} · 匹配到前序报价 {summary.get('matched')}",
        (
            "重算前 "
            f"BULL {before.get('BULL', 0)} / BEAR {before.get('BEAR', 0)} / "
            f"NEUT {before.get('NEUT', 0)} / ? {before.get('?', 0)}"
        ),
        (
            "重算后 "
            f"BULL {after.get('BULL', 0)} / BEAR {after.get('BEAR', 0)} / "
            f"NEUT {after.get('NEUT', 0)} / ? {after.get('?', 0)}"
        ),
        "观察用，不构成投资建议。",
    ]
    groups = (summary.get("after") or {}).get("groups") or []
    for row in groups[:12]:
        lines.append(
            f"- {row.get('ticker')} {row.get('right')} {row.get('dir_source')}: "
            f"BULL {row.get('BULL')} BEAR {row.get('BEAR')} NEUT {row.get('NEUT')} ? {row.get('?')}"
        )
    return "\n".join(lines)
