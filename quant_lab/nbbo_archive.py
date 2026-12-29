"""Compact private archive of recorded OPRA NBBO quotes.

Writes zstd Parquet shards under option_nbbo_quotes/<day>/part-NNN.parquet.
Each shard stays strictly below 50 MB. Change-only quotes for contracts that
traded are kept, and the causal quote attached to every recorded trade is never
dropped. Observation only. PRODUCTION_WEIGHT stays 0.0.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from quant_lab.ocim_v3.archive import (
    DEFAULT_MAX_SHARD_BYTES,
    HARD_MAX_SHARD_BYTES,
    normalize_max_shard_bytes,
    read_parquet_file,
    sha256_file,
    write_parquet_rows,
)
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0

SCHEMA_VERSION = "sqrc-nbbo-quotes-archive-v1"
TABLE = "option_nbbo_quotes"


def quote_event_key(symbol: str, quote_ts: int) -> str:
    return f"{symbol}|{int(quote_ts)}"


def trade_event_key(symbol: str, ns: int, price: float, size: float) -> str:
    return f"{symbol}|{int(ns)}|{float(price):.8f}|{int(size)}"


def _changed(prev: dict | None, row: dict) -> bool:
    if not prev:
        return True
    return (
        prev.get("bid") != row.get("bid")
        or prev.get("ask") != row.get("ask")
        or prev.get("bid_size") != row.get("bid_size")
        or prev.get("ask_size") != row.get("ask_size")
    )


def compact_quotes(quotes: list[dict], trades: list[dict] | None = None) -> list[dict]:
    """Keep change-only quotes for traded contracts, plus every trade's causal quote."""
    trades = list(trades or ())
    traded = {str(t.get("symbol")) for t in trades if t.get("symbol")}
    pinned: set[tuple[str, int]] = set()
    for trade in trades:
        symbol = trade.get("symbol")
        quote_ts = trade.get("quote_ts", trade.get("quote_ns"))
        trade_ns = trade.get("execution_ts", trade.get("ns", trade.get("trade_ns")))
        if not symbol or quote_ts is None or trade_ns is None:
            continue
        try:
            if int(quote_ts) <= int(trade_ns) and trade.get("bid") is not None and trade.get("ask") is not None:
                pinned.add((str(symbol), int(quote_ts)))
        except (TypeError, ValueError):
            continue

    by_symbol: dict[str, list[dict]] = {}
    for raw in quotes or ():
        if not isinstance(raw, dict):
            continue
        symbol = raw.get("symbol")
        quote_ts = raw.get("quote_ts", raw.get("quote_ns"))
        bid, ask = raw.get("bid"), raw.get("ask")
        if not symbol or quote_ts is None or bid is None or ask is None:
            continue
        if traded and str(symbol) not in traded and (str(symbol), int(quote_ts)) not in pinned:
            continue
        row = {
            "schema": SCHEMA_VERSION,
            "event_key": quote_event_key(str(symbol), int(quote_ts)),
            "symbol": str(symbol),
            "quote_ts": int(quote_ts),
            "bid": float(bid),
            "ask": float(ask),
            "bid_size": raw.get("bid_size"),
            "ask_size": raw.get("ask_size"),
            "received_at": raw.get("received_at", raw.get("quote_received_at")),
            "quote_source": raw.get("quote_source") or raw.get("source") or "live",
            "kind": "quote",
        }
        by_symbol.setdefault(str(symbol), []).append(row)

    out: list[dict] = []
    for symbol, rows in by_symbol.items():
        rows.sort(key=lambda r: (int(r["quote_ts"]), str(r["event_key"])))
        prev = None
        kept_ts = set()
        for row in rows:
            pin = (symbol, int(row["quote_ts"])) in pinned
            if pin or _changed(prev, row):
                if int(row["quote_ts"]) in kept_ts and not pin:
                    continue
                out.append(row)
                kept_ts.add(int(row["quote_ts"]))
                prev = row
        for trade in trades:
            if str(trade.get("symbol") or "") != symbol:
                continue
            quote_ts = trade.get("quote_ts", trade.get("quote_ns"))
            trade_ns = trade.get("execution_ts", trade.get("ns", trade.get("trade_ns")))
            if quote_ts is None or trade_ns is None:
                continue
            try:
                q_ns, t_ns = int(quote_ts), int(trade_ns)
            except (TypeError, ValueError):
                continue
            if q_ns > t_ns or trade.get("bid") is None or trade.get("ask") is None:
                continue
            if q_ns in kept_ts:
                continue
            pinned_row = {
                "schema": SCHEMA_VERSION,
                "event_key": quote_event_key(symbol, q_ns),
                "symbol": symbol,
                "quote_ts": q_ns,
                "bid": float(trade["bid"]),
                "ask": float(trade["ask"]),
                "bid_size": trade.get("bid_size"),
                "ask_size": trade.get("ask_size"),
                "received_at": trade.get("quote_received_at"),
                "quote_source": trade.get("quote_source") or "trade_causal",
                "kind": "causal_pin",
                "trade_event_key": trade.get("event_key") or trade_event_key(
                    symbol, t_ns, float(trade.get("price") or 0), float(trade.get("size") or 0)
                ),
            }
            out.append(pinned_row)
            kept_ts.add(q_ns)
    kept_keys = {(r["symbol"], int(r["quote_ts"])) for r in out}
    for trade in trades:
        symbol = str(trade.get("symbol") or "")
        quote_ts = trade.get("quote_ts", trade.get("quote_ns"))
        trade_ns = trade.get("execution_ts", trade.get("ns", trade.get("trade_ns")))
        if not symbol or quote_ts is None or trade_ns is None:
            continue
        try:
            q_ns, t_ns = int(quote_ts), int(trade_ns)
        except (TypeError, ValueError):
            continue
        if q_ns > t_ns or trade.get("bid") is None or trade.get("ask") is None:
            continue
        if (symbol, q_ns) in kept_keys:
            continue
        out.append({
            "schema": SCHEMA_VERSION,
            "event_key": quote_event_key(symbol, q_ns),
            "symbol": symbol,
            "quote_ts": q_ns,
            "bid": float(trade["bid"]),
            "ask": float(trade["ask"]),
            "bid_size": trade.get("bid_size"),
            "ask_size": trade.get("ask_size"),
            "received_at": trade.get("quote_received_at"),
            "quote_source": trade.get("quote_source") or "trade_causal",
            "kind": "causal_pin",
            "trade_event_key": trade.get("event_key") or trade_event_key(
                symbol, t_ns, float(trade.get("price") or 0), float(trade.get("size") or 0)
            ),
        })
        kept_keys.add((symbol, q_ns))
    out.sort(key=lambda r: (r["symbol"], int(r["quote_ts"]), r["event_key"]))
    return out


def _shard_rows(rows: list[dict], folder: Path, cap: int) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    if not rows:
        path = folder / "part-000.parquet"
        write_parquet_rows(path, [])
        return [path]
    pending = [rows]
    shards: list[Path] = []
    part = 0
    while pending:
        chunk = pending.pop(0)
        path = folder / f"part-{part:03d}.parquet"
        write_parquet_rows(path, chunk)
        size = path.stat().st_size
        if size < cap:
            shards.append(path)
            part += 1
            continue
        path.unlink()
        if len(chunk) <= 1:
            raise RuntimeError(f"single quote row exceeds shard cap {cap}")
        mid = max(1, len(chunk) // 2)
        pending.insert(0, chunk[mid:])
        pending.insert(0, chunk[:mid])
    for path in shards:
        if path.stat().st_size >= HARD_MAX_SHARD_BYTES:
            raise RuntimeError(f"{path} is >= 50 MB")
    return shards


def write_quote_archive(
    out_root: str | Path,
    day: str,
    quotes: list[dict],
    trades: list[dict] | None = None,
    *,
    max_shard_bytes: int | None = None,
) -> dict:
    """Write option_nbbo_quotes/<day>/part-NNN.parquet plus a manifest."""
    day = str(day)[:10]
    cap = normalize_max_shard_bytes(max_shard_bytes if max_shard_bytes is not None else DEFAULT_MAX_SHARD_BYTES)
    rows = compact_quotes(quotes, trades)
    folder = Path(out_root) / TABLE / day
    folder.mkdir(parents=True, exist_ok=True)
    for stale in list(folder.glob("part-*.parquet")) + list(folder.glob(".probe-*.parquet")):
        stale.unlink()
    shards = _shard_rows(rows, folder, cap)
    event_keys = [r["event_key"] for r in rows]
    manifest = {
        "schema": SCHEMA_VERSION,
        "day": day,
        "table": TABLE,
        "rows": len(rows),
        "event_keys": len(event_keys),
        "first_event_key": event_keys[0] if event_keys else None,
        "last_event_key": event_keys[-1] if event_keys else None,
        "files": [
            {
                "path": f"{TABLE}/{day}/{p.name}",
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
            for p in shards
        ],
        "production_weight": PRODUCTION_WEIGHT,
    }
    man_path = folder / "manifest.json"
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(man_path.read_bytes()).hexdigest()
    return manifest


def list_quote_archive_paths(out_root: str | Path, day: str) -> list[Path]:
    folder = Path(out_root) / TABLE / str(day)[:10]
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.glob("part-*.parquet") if p.is_file())


def read_quote_archive(out_root: str | Path, day: str) -> list[dict]:
    rows: list[dict] = []
    for path in list_quote_archive_paths(out_root, day):
        rows.extend(read_parquet_file(path))
    return rows


def quotes_from_trade_rows(rows: list[dict]) -> list[dict]:
    """Turn per-trade NBBO sidecar rows into quote events. Missing quotes stay missing."""
    out = []
    for row in rows or ():
        if not isinstance(row, dict):
            continue
        symbol = row.get("symbol")
        quote_ts = row.get("quote_ts", row.get("quote_ns"))
        bid, ask = row.get("bid"), row.get("ask")
        if not symbol or quote_ts is None or bid is None or ask is None:
            continue
        out.append({
            "symbol": symbol,
            "quote_ts": int(quote_ts),
            "bid": bid,
            "ask": ask,
            "bid_size": row.get("bid_size"),
            "ask_size": row.get("ask_size"),
            "received_at": row.get("quote_received_at") or row.get("received_at"),
            "quote_source": row.get("quote_source") or "nbbo_sidecar",
        })
    return out
