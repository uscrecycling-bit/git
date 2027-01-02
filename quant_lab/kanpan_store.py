"""SQLite WAL index for today's displayed large orders and dark-pool prints.

JSONL shards stay the source of truth and are only read. This index can be
rebuilt from those files. Lookups use symbol/time indexes, never a full-day
Python scan on the hot path. Quotes are not stored here.
Observation only. PRODUCTION_WEIGHT stays 0.0.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from quant_lab.kanpan_runtime import SNAPSHOT_PAGE, store_path
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA temp_store=MEMORY;
CREATE TABLE IF NOT EXISTS option_large (
    event_key TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    underlying TEXT NOT NULL,
    ts_ns INTEGER NOT NULL,
    price REAL,
    size REAL,
    premium REAL,
    bid REAL,
    ask REAL,
    quote_ts INTEGER,
    quote_lag_ms REAL,
    quote_source TEXT,
    direction TEXT,
    right TEXT,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS option_large_symbol_ts ON option_large(symbol, ts_ns);
CREATE INDEX IF NOT EXISTS option_large_underlying_ts ON option_large(underlying, ts_ns);
CREATE INDEX IF NOT EXISTS option_large_ts ON option_large(ts_ns);
CREATE TABLE IF NOT EXISTS dark_large (
    event_key TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    ts_ns INTEGER NOT NULL,
    price REAL,
    size REAL,
    money REAL,
    direction TEXT,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS dark_large_symbol_ts ON dark_large(symbol, ts_ns);
CREATE INDEX IF NOT EXISTS dark_large_ts ON dark_large(ts_ns);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT
);
"""


def connect(day: str, root: Path | None = None) -> sqlite3.Connection:
    path = store_path(day, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=5.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def upsert_option(conn: sqlite3.Connection, row: dict) -> None:
    conn.execute(
        """
        INSERT INTO option_large(
            event_key, symbol, underlying, ts_ns, price, size, premium,
            bid, ask, quote_ts, quote_lag_ms, quote_source, direction, right, payload
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(event_key) DO UPDATE SET
            bid=excluded.bid, ask=excluded.ask, quote_ts=excluded.quote_ts,
            quote_lag_ms=excluded.quote_lag_ms, quote_source=excluded.quote_source,
            direction=excluded.direction, payload=excluded.payload
        """,
        (
            row["event_key"],
            row.get("symbol") or "",
            row.get("underlying") or row.get("ticker") or "",
            int(row.get("ts_ns") or row.get("ns") or 0),
            row.get("price"),
            row.get("size"),
            row.get("premium") or row.get("money"),
            row.get("bid"),
            row.get("ask"),
            row.get("quote_ts"),
            row.get("quote_lag_ms"),
            row.get("quote_source"),
            row.get("direction"),
            row.get("right"),
            json.dumps(row, ensure_ascii=False, separators=(",", ":")),
        ),
    )


def upsert_dark(conn: sqlite3.Connection, row: dict) -> None:
    conn.execute(
        """
        INSERT INTO dark_large(
            event_key, symbol, ts_ns, price, size, money, direction, payload
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(event_key) DO UPDATE SET
            direction=excluded.direction, payload=excluded.payload
        """,
        (
            row["event_key"],
            row.get("symbol") or row.get("ticker") or "",
            int(row.get("ts_ns") or row.get("ns") or 0),
            row.get("price"),
            row.get("size"),
            row.get("money"),
            row.get("direction") or row.get("side"),
            json.dumps(row, ensure_ascii=False, separators=(",", ":")),
        ),
    )


def count_options(conn: sqlite3.Connection) -> int:
    return int(conn.execute("SELECT COUNT(*) FROM option_large").fetchone()[0])


def count_dark(conn: sqlite3.Connection) -> int:
    return int(conn.execute("SELECT COUNT(*) FROM dark_large").fetchone()[0])


def option_keys(conn: sqlite3.Connection) -> set[str]:
    return {str(row[0]) for row in conn.execute("SELECT event_key FROM option_large")}


def page_options(conn: sqlite3.Connection, *, limit: int = SNAPSHOT_PAGE, before_ns: int | None = None, symbol: str = "") -> list[dict]:
    limit = max(1, min(int(limit), 2000))
    if symbol and before_ns is not None:
        rows = conn.execute(
            "SELECT payload, rowid FROM option_large WHERE underlying=? AND ts_ns<? ORDER BY ts_ns DESC LIMIT ?",
            (symbol, int(before_ns), limit),
        )
    elif symbol:
        rows = conn.execute(
            "SELECT payload, rowid FROM option_large WHERE underlying=? ORDER BY ts_ns DESC LIMIT ?",
            (symbol, limit),
        )
    elif before_ns is not None:
        rows = conn.execute(
            "SELECT payload, rowid FROM option_large WHERE ts_ns<? ORDER BY ts_ns DESC LIMIT ?",
            (int(before_ns), limit),
        )
    else:
        rows = conn.execute(
            "SELECT payload, rowid FROM option_large ORDER BY ts_ns DESC LIMIT ?",
            (limit,),
        )
    return [_payload_with_id(row) for row in rows]


def _payload_with_id(row) -> dict:
    payload = json.loads(row[0] if not isinstance(row, sqlite3.Row) else row["payload"])
    if isinstance(row, sqlite3.Row) and "rowid" in row.keys():
        payload["id"] = int(row["rowid"])
    elif not isinstance(row, sqlite3.Row):
        payload["id"] = int(row[1])
    return payload


def page_dark(conn: sqlite3.Connection, *, limit: int = SNAPSHOT_PAGE, symbol: str = "") -> list[dict]:
    limit = max(1, min(int(limit), 5000))
    if symbol:
        rows = conn.execute(
                "SELECT payload, rowid FROM dark_large WHERE symbol=? ORDER BY ts_ns DESC LIMIT ?",
            (symbol, limit),
        )
    else:
        rows = conn.execute(
            "SELECT payload, rowid FROM dark_large ORDER BY ts_ns DESC LIMIT ?",
            (limit,),
        )
    return [_payload_with_id(row) for row in rows]


def all_option_payloads(conn: sqlite3.Connection) -> list[dict]:
    """Restart restore. Uses the time index; not called on the ingest hot path."""
    rows = conn.execute("SELECT payload FROM option_large ORDER BY ts_ns ASC")
    return [json.loads(row[0]) for row in rows]


def all_dark_payloads(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute("SELECT payload FROM dark_large ORDER BY ts_ns ASC")
    return [json.loads(row[0]) for row in rows]
