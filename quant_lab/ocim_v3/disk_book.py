"""Disk-backed OCIM-01 book for SQRC看盘.

Raw day files stay on disk (jsonl / zstd). Memory keeps only:
- a short pending write buffer
- compact quotes for display-threshold large orders
- whatever the caller materializes for one lookup

A SQLite index on disk supports companion pairing and large-order restore
without holding the day's raw records. Observation only; PRODUCTION_WEIGHT = 0.0.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from quant_lab.kanpan_store import connect_sqlite, ram_window

from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT
from quant_lab.ocim_v3.recording import (
    OccurrenceIndex,
    _keep_causal_quote,
    make_event_key,
    record_key,
)

assert PRODUCTION_WEIGHT == 0.0

DISPLAY_MIN = 200_000.0
INDEX_SUFFIX = ".index.sqlite"
# Rows handed to sqlite per statement. Every sqlite step releases the GIL, and with busy
# threads each re-acquire can wait milliseconds, so one step per row turned a sub-second
# index build into minutes at the open. One JSON array per statement is one step.
INDEX_CHUNK = 5_000
REST_SOURCES = frozenset({
    "rest_snapshot_fallback", "snapshot", "massive_rest", "alpaca_latest", "rest_backfill",
})

LARGE_FIELDS = (
    "event_key",
    "symbol",
    "underlying",
    "execution_ts",
    "price",
    "size",
    "premium",
    "condition",
    "condition_flags",
    "is_cancel",
    "multi",
    "trade_id",
    "bid",
    "ask",
    "bid_size",
    "ask_size",
    "quote_ts",
    "quote_quality",
    "quote_age_ms",
    "quote_source",
    "iv",
    "implied_volatility",
    "delta",
    "gamma",
    "vega",
    "theta",
    "rho",
    "greeks",
    "underlying_price",
    "ocim_direction",
    "ocim_tier",
    "ocim_strategy",
    "ocim_reason_codes",
    "ocim_group_id",
)

COMPANION_FIELDS = (
    "event_key",
    "symbol",
    "underlying",
    "execution_ts",
    "price",
    "size",
    "premium",
    "condition",
    "condition_flags",
    "below_display_threshold",
    "bid",
    "ask",
    "quote_ts",
    "multi",
)


class CompactQuote:
    """Causal bid/ask + restore fields for one large order. No full OCIM dict."""

    __slots__ = LARGE_FIELDS

    def __init__(self, rec: dict):
        for name in LARGE_FIELDS:
            setattr(self, name, rec.get(name))

    def as_dict(self) -> dict:
        return {name: getattr(self, name) for name in LARGE_FIELDS}


def trade_match_key(symbol, ns, price, size) -> tuple | None:
    try:
        if not symbol or ns is None or price is None or size is None:
            return None
        return (str(symbol), int(ns), round(float(price), 8), int(float(size)))
    except (TypeError, ValueError):
        return None


def is_large_record(rec: dict, display_min: float = DISPLAY_MIN) -> bool:
    try:
        return float(rec.get("premium") or 0.0) >= float(display_min)
    except (TypeError, ValueError):
        return False


def is_companion_record(rec: dict) -> bool:
    flags = rec.get("condition_flags") or {}
    return bool(flags.get("multi_leg") or flags.get("stock_tied") or rec.get("below_display_threshold"))


def compact_payload(rec: dict, fields: tuple[str, ...]) -> dict:
    return {name: rec.get(name) for name in fields}


def index_path(directory: str | Path, day: str) -> Path:
    return Path(directory) / f"{str(day)[:10]}{INDEX_SUFFIX}"


class DiskOcimBook:
    """OCIM-01 facade: pending writes in RAM, raw history on disk."""

    def __init__(self, tape=None):
        self.tape = tape
        self.lock = threading.Lock()
        self.rows: dict[str, dict] = {}  # pending, not yet flushed
        self.occurrences = OccurrenceIndex()
        self.large_quotes: dict[tuple, CompactQuote] = {}
        self._index_ready_day: str | None = None
        self._index_ready_path: str | None = None
        # Guards the sqlite file only. Order: index_lock, then self.lock; never the reverse.
        self.index_lock = threading.RLock()
        self.version = 0
        self._causal_quotes: dict[tuple, dict] = {}
        self._need_rest: dict[tuple, dict] = {}
        self._pending_by_trade: dict[tuple, str] = {}
        self._large_cache: list[dict] | None = None
        self._large_cache_version = -1
        self.large_records_calls = 0

    def directory(self) -> Path | None:
        tape = self.tape
        if tape is None or not getattr(tape, "ocim01_dir", None):
            return None
        return Path(tape.ocim01_dir)

    def day(self) -> str:
        tape = self.tape
        return str(getattr(tape, "opt_day", None) or "")[:10]

    def upsert(self, rec: dict) -> dict:
        rec = dict(rec)
        if rec.get("trade_id") in (None, "") and rec.get("occurrence_index") in (None, 0, "0"):
            occ = self.occurrences.next(
                rec.get("symbol"), rec.get("execution_ts") or 0, rec.get("price") or 0, rec.get("size") or 0, rec.get("exchange")
            )
            rec["occurrence_index"] = occ
            rec["event_key"] = make_event_key(
                rec.get("symbol") or "",
                rec.get("execution_ts"),
                rec.get("price"),
                rec.get("size"),
                exchange=rec.get("exchange"),
                source=rec.get("source"),
                sequence=rec.get("sequence"),
                occurrence=occ,
                trade_id=rec.get("trade_id"),
            )
            if occ > 0:
                rec["is_duplicate"] = True
                rec["indistinguishable_duplicate"] = True
                rec["block_reason"] = rec.get("block_reason") or "INDISTINGUISHABLE_DUPLICATE"
                flags = list(rec.get("data_quality") or [])
                flags.append("INDISTINGUISHABLE_DUPLICATE")
                rec["data_quality"] = list(dict.fromkeys(flags))
        key = record_key(rec)
        with self.lock:
            old = self.rows.get(key)
            if old is None:
                old = self._disk_lookup_unlocked(key)
            if old is not None and rec.get("trade_id"):
                rec["is_duplicate"] = True
                rec["block_reason"] = rec.get("block_reason") or "DUPLICATE"
            rec = _keep_causal_quote(old, rec)
            self.rows[key] = rec
            self._remember_large_unlocked(rec)
            self._after_large_unlocked(rec)
            match = trade_match_key(rec.get("symbol"), rec.get("execution_ts"), rec.get("price"), rec.get("size"))
            if match is not None:
                self._pending_by_trade[match] = key
            return rec

    def pending(self) -> list[dict]:
        with self.lock:
            return list(self.rows.values())

    def take_pending(self) -> list[dict]:
        with self.lock:
            rows = sorted(self.rows.values(), key=lambda r: (r.get("execution_ts") or 0, r.get("symbol") or ""))
            self.rows = {}
            self._pending_by_trade = {}
            return rows

    def restore_pending(self, rows: list[dict]) -> None:
        with self.lock:
            for rec in rows:
                key = record_key(rec)
                self.rows[key] = rec
                match = trade_match_key(rec.get("symbol"), rec.get("execution_ts"), rec.get("price"), rec.get("size"))
                if match is not None:
                    self._pending_by_trade[match] = key
                self._after_large_unlocked(rec)

    def values(self) -> list[dict]:
        """Materialize pending + disk. Tests only; live restore must stream."""
        merged: dict[str, dict] = {}
        for rec in self.iter_disk():
            key = record_key(rec)
            old = merged.get(key)
            if old is not None and _causal_ok(old) and not _causal_ok(rec):
                continue
            merged[key] = rec
        with self.lock:
            merged.update(self.rows)
        return sorted(merged.values(), key=lambda r: (r.get("execution_ts") or 0, r.get("symbol") or ""))

    def iter_disk(self, ticker: str | None = None, symbol: str | None = None):
        directory, day = self.directory(), self.day()
        if directory is None or not day:
            return
        from quant_lab.live_record_io import iter_day_records

        want_ticker = str(ticker).upper() if ticker else None
        want_symbol = str(symbol) if symbol else None
        for rec in iter_day_records(directory, day):
            if want_symbol and rec.get("symbol") != want_symbol:
                continue
            if want_ticker:
                und = str(rec.get("underlying") or "").upper()
                sym = str(rec.get("symbol") or "")
                if und != want_ticker and not sym.startswith(want_ticker):
                    continue
            yield rec

    def mark_final(self, available_at: int | None = None) -> None:
        with self.lock:
            for rec in self.rows.values():
                rec["record_status"] = "final"
                if available_at is not None:
                    rec["available_at"] = int(available_at)

    def remember_large(self, rec: dict) -> None:
        with self.lock:
            self._remember_large_unlocked(rec)
            self._after_large_unlocked(rec)

    def _remember_large_unlocked(self, rec: dict) -> None:
        if not is_large_record(rec):
            return
        quote = CompactQuote(rec)
        key = trade_match_key(rec.get("symbol"), rec.get("execution_ts"), rec.get("price"), rec.get("size"))
        if key is not None:
            prev = self.large_quotes.get(key)
            if prev is None or (prev.quote_quality != "CAUSAL_OK" and rec.get("quote_quality") == "CAUSAL_OK"):
                self.large_quotes[key] = quote
        event_key = rec.get("event_key")
        if event_key:
            self.large_quotes[("event_key", str(event_key))] = quote
        self._trim_large_quotes_unlocked()

    def lookup_large(self, symbol, ns, price, size, event_key: str | None = None) -> dict | None:
        with self.lock:
            rec = None
            if event_key:
                got = self.large_quotes.get(("event_key", str(event_key)))
                rec = got.as_dict() if got is not None else None
            if rec is None:
                key = trade_match_key(symbol, ns, price, size)
                got = self.large_quotes.get(key) if key else None
                rec = got.as_dict() if got is not None else None
            if rec is None:
                pending_key = None
                if event_key and str(event_key) in self.rows:
                    pending_key = str(event_key)
                if pending_key is None:
                    match = trade_match_key(symbol, ns, price, size)
                    pending_key = self._pending_by_trade.get(match) if match is not None else None
                if pending_key and pending_key in self.rows:
                    rec = dict(self.rows[pending_key])
        if rec is None:
            rec = self._sqlite_large_lookup(symbol, ns, price, size, event_key)
        return rec

    def _sqlite_all_large(self) -> list[dict]:
        directory, day = self.directory(), self.day()
        if directory is None or not day:
            return []
        path = index_path(directory, day)
        if not path.is_file():
            return []
        try:
            with self.index_lock:
                con = connect_sqlite(path)
                try:
                    return _payloads(con, "SELECT payload FROM large_orders ORDER BY rowid")
                finally:
                    con.close()
        except Exception:
            return []

    def _sqlite_large_lookup(self, symbol, ns, price, size, event_key: str | None = None) -> dict | None:
        directory, day = self.directory(), self.day()
        if directory is None or not day:
            return None
        path = index_path(directory, day)
        if not path.is_file():
            return None
        match = trade_match_key(symbol, ns, price, size)
        trade_key = "|".join(str(x) for x in match) if match else ""
        try:
            with self.index_lock:
                con = connect_sqlite(path)
                try:
                    row = None
                    if event_key:
                        row = con.execute("SELECT payload FROM large_orders WHERE event_key = ?", (str(event_key),)).fetchone()
                    if row is None and trade_key:
                        row = con.execute("SELECT payload FROM large_orders WHERE trade_key = ?", (trade_key,)).fetchone()
                finally:
                    con.close()
        except Exception:
            return None
        if not row:
            return None
        try:
            got = json.loads(row[0])
        except Exception:
            return None
        return got if isinstance(got, dict) else None

    def lookup_causal_quote(self, symbol, ns, price, size, event_key: str | None = None) -> dict | None:
        """O(1) causal bid/ask lookup. Never scans large_records."""
        with self.lock:
            rec = None
            if event_key:
                rec = self._causal_quotes.get(("event_key", str(event_key)))
            if rec is None:
                key = trade_match_key(symbol, ns, price, size)
                rec = self._causal_quotes.get(key) if key else None
            return dict(rec) if rec is not None else None

    def get_live_record(self, symbol, ns, price, size, event_key: str | None = None) -> dict | None:
        """Pending row, else the compact large quote, for one trade. O(1).

        The pending row comes first: it still has every recorded field, and writing the
        compact copy back over it would drop exchange, OI and receive time from the file.
        """
        with self.lock:
            key = str(event_key) if event_key else None
            if key is None or key not in self.rows:
                match = trade_match_key(symbol, ns, price, size)
                key = self._pending_by_trade.get(match) if match is not None else None
            if key and key in self.rows:
                return dict(self.rows[key])
        return self.lookup_large(symbol, ns, price, size, event_key)

    def need_rest_records(self, since_ns: int | None = None) -> list[dict]:
        """Prints still missing bid/ask or IV/delta: large ones, plus combo legs not saved yet.

        ``since_ns`` drops older large prints for good; a live snapshot may not fill them.
        """
        with self.lock:
            if since_ns is not None:
                for match in [k for k, rec in self._need_rest.items() if int(rec.get("execution_ts") or 0) < since_ns]:
                    del self._need_rest[match]
            out = [dict(rec) for rec in self._need_rest.values()]
            for rec in self.rows.values():
                if is_large_record(rec) or not _needs_rest(rec):
                    continue
                if since_ns is None or int(rec.get("execution_ts") or 0) >= since_ns:
                    out.append(dict(rec))
            return out

    def large_records(self) -> list[dict]:
        self.large_records_calls += 1
        with self.lock:
            if self._large_cache is not None and self._large_cache_version == self.version:
                return [dict(rec) for rec in self._large_cache]
            quotes = [
                (key, quote)
                for key, quote in self.large_quotes.items()
                if not (isinstance(key, tuple) and key and key[0] == "event_key")
            ]
            pending = [dict(rec) for rec in self.rows.values() if is_large_record(rec)]
            version = self.version
        disk_rows = self._sqlite_all_large()
        seen = set()
        out = []
        for rec in disk_rows:
            mark = trade_match_key(rec.get("symbol"), rec.get("execution_ts"), rec.get("price"), rec.get("size"))
            if mark in seen:
                continue
            if mark is not None:
                seen.add(mark)
            out.append(rec)
        for key, quote in quotes:
            mark = key if isinstance(key, tuple) and len(key) == 4 else trade_match_key(
                quote.symbol, quote.execution_ts, quote.price, quote.size
            )
            if mark in seen:
                continue
            seen.add(mark)
            out.append(quote.as_dict())
        for rec in pending:
            mark = trade_match_key(rec.get("symbol"), rec.get("execution_ts"), rec.get("price"), rec.get("size"))
            if mark not in seen:
                seen.add(mark)
                out.append(rec)
        with self.lock:
            if self.version == version:
                self._large_cache = [dict(rec) for rec in out]
                self._large_cache_version = version
        return out

    def _after_large_unlocked(self, rec: dict) -> None:
        """Keep causal quote index and REST-need set in sync with one upsert."""
        if not is_large_record(rec):
            match = trade_match_key(rec.get("symbol"), rec.get("execution_ts"), rec.get("price"), rec.get("size"))
            if match is not None:
                self._need_rest.pop(match, None)
            return
        self.version += 1
        self._large_cache = None
        stored = rec
        match = trade_match_key(rec.get("symbol"), rec.get("execution_ts"), rec.get("price"), rec.get("size"))
        if match is not None:
            quote = self.large_quotes.get(match)
            if quote is not None:
                stored = quote.as_dict()
        self._index_causal_unlocked(stored)
        self._index_need_rest_unlocked(stored)

    def _index_causal_unlocked(self, rec: dict) -> None:
        match = trade_match_key(rec.get("symbol"), rec.get("execution_ts"), rec.get("price"), rec.get("size"))
        if match is None:
            return
        bid, ask, q_ns, exec_ns = rec.get("bid"), rec.get("ask"), rec.get("quote_ts"), rec.get("execution_ts")
        causal = False
        try:
            causal = (
                bid is not None
                and ask is not None
                and q_ns is not None
                and exec_ns is not None
                and int(q_ns) <= int(exec_ns)
                and float(bid) > 0
                and float(ask) > 0
            )
        except (TypeError, ValueError):
            causal = False
        if not causal:
            return
        payload = dict(rec)
        prev = self._causal_quotes.get(match)
        if prev is None or (prev.get("quote_quality") != "CAUSAL_OK" and payload.get("quote_quality") == "CAUSAL_OK"):
            self._causal_quotes[match] = payload
        event_key = payload.get("event_key")
        if event_key:
            self._causal_quotes[("event_key", str(event_key))] = payload

    def _index_need_rest_unlocked(self, rec: dict) -> None:
        match = trade_match_key(rec.get("symbol"), rec.get("execution_ts"), rec.get("price"), rec.get("size"))
        if match is None:
            return
        if _needs_rest(rec):
            self._need_rest[match] = compact_payload(rec, LARGE_FIELDS)
        else:
            self._need_rest.pop(match, None)

    def companion_records(self, windows: dict[str, list[int]], window_ns: int) -> list[dict]:
        """Read companion legs from the on-disk index, plus any still-pending rows."""
        out = []
        seen = set()
        directory, day = self.directory(), self.day()
        if directory is not None and day:
            path = index_path(directory, day)
            with self.index_lock:
                self.ensure_index()
                con = connect_sqlite(path) if path.is_file() else None
                try:
                    for ticker, stamps in windows.items() if con is not None else ():
                        if not stamps:
                            continue
                        lo, hi = min(stamps) - window_ns, max(stamps) + window_ns
                        for rec in _payloads(
                            con,
                            "SELECT payload FROM companions WHERE ticker = ? AND ns BETWEEN ? AND ?",
                            (ticker, int(lo), int(hi)),
                        ):
                            ns = rec.get("execution_ts")
                            if ns is None or not any(abs(int(ns) - t) <= window_ns for t in stamps):
                                continue
                            key = trade_match_key(rec.get("symbol"), rec.get("execution_ts"), rec.get("price"), rec.get("size"))
                            if key in seen:
                                continue
                            seen.add(key)
                            out.append(rec)
                finally:
                    if con is not None:
                        con.close()
        with self.lock:
            pending = list(self.rows.values())
        for rec in pending:
            if not is_companion_record(rec):
                continue
            ticker = rec.get("underlying")
            ns = rec.get("execution_ts")
            if not ticker or ns is None or ticker not in windows:
                continue
            if not any(abs(int(ns) - t) <= window_ns for t in windows[ticker]):
                continue
            key = trade_match_key(rec.get("symbol"), rec.get("execution_ts"), rec.get("price"), rec.get("size"))
            if key in seen:
                continue
            seen.add(key)
            out.append(compact_payload(rec, COMPANION_FIELDS))
        return out

    def rest_fallback_records(self) -> list[dict]:
        directory, day = self.directory(), self.day()
        out = []
        if directory is not None and day:
            path = index_path(directory, day)
            with self.index_lock:
                self.ensure_index()
                if path.is_file():
                    con = connect_sqlite(path)
                    try:
                        out.extend(_payloads(con, "SELECT payload FROM rest_fallback"))
                    finally:
                        con.close()
        with self.lock:
            for rec in self.rows.values():
                if rec.get("quote_source") in {"rest_snapshot_fallback", "snapshot", "massive_rest", "alpaca_latest", "rest_backfill"}:
                    out.append(dict(rec))
        return out

    def ensure_index(self) -> None:
        """Check the day file once per process and day; later appends arrive through index_pending."""
        with self.index_lock:
            self._ensure_index_locked()

    def _mark_index_ready(self, path: Path, day: str) -> None:
        self._index_ready_day = day
        self._index_ready_path = str(path)

    def _ensure_index_locked(self) -> None:
        directory, day = self.directory(), self.day()
        if directory is None or not day:
            return
        from quant_lab.live_record_io import day_fingerprint, day_has_files

        if not day_has_files(directory, day):
            return
        path = index_path(directory, day)
        if self._index_ready_day == day and self._index_ready_path == str(path) and path.is_file():
            # Appending or compressing a shard changes the fingerprint, not the indexed rows.
            # Rebuilding here re-read the whole day on every save.
            return
        fingerprint = day_fingerprint(directory, day)
        if path.is_file():
            try:
                con = connect_sqlite(path)
                try:
                    row = con.execute("SELECT v FROM meta WHERE k = 'fingerprint'").fetchone()
                finally:
                    con.close()
                if row and row[0] == fingerprint:
                    self._mark_index_ready(path, day)
                    return
            except Exception:
                pass
        self.rebuild_index()

    def rebuild_index(self) -> int:
        with self.index_lock:
            return self._rebuild_index_locked()

    def _rebuild_index_locked(self) -> int:
        directory, day = self.directory(), self.day()
        if directory is None or not day:
            return 0
        from quant_lab.live_record_io import day_fingerprint, iter_day_records

        directory.mkdir(parents=True, exist_ok=True)
        path = index_path(directory, day)
        tmp = path.with_name(path.name + ".tmp")
        if tmp.exists():
            tmp.unlink()
        con = connect_sqlite(tmp, wal=False)
        n = 0
        try:
            con.execute("PRAGMA journal_mode = OFF")
            con.execute("PRAGMA synchronous = OFF")
            con.execute("CREATE TABLE meta (k TEXT PRIMARY KEY, v TEXT)")
            con.execute(
                "CREATE TABLE large_orders (event_key TEXT PRIMARY KEY, trade_key TEXT, payload TEXT)"
            )
            con.execute(
                "CREATE TABLE companions (event_key TEXT PRIMARY KEY, ticker TEXT, ns INTEGER, payload TEXT)"
            )
            con.execute("CREATE INDEX companions_ticker_ns ON companions(ticker, ns)")
            con.execute("CREATE TABLE rest_fallback (trade_key TEXT PRIMARY KEY, payload TEXT)")
            chunk: list[dict] = []
            for rec in iter_day_records(directory, day):
                chunk.append(rec)
                n += 1
                if len(chunk) >= INDEX_CHUNK:
                    self._index_records(con, chunk)
                    chunk = []
            self._index_records(con, chunk)
            con.execute(
                "INSERT INTO meta(k, v) VALUES ('fingerprint', ?)",
                (day_fingerprint(directory, day),),
            )
            con.commit()
        finally:
            con.close()
        tmp.replace(path)
        self._remember_indexed_large(path)
        self._mark_index_ready(path, day)
        return n

    def index_pending(self, records: list[dict]) -> None:
        """Index rows just appended to the day file. Cost follows the new rows, not the day."""
        directory, day = self.directory(), self.day()
        if directory is None or not day or not records:
            return
        from quant_lab.live_record_io import day_fingerprint

        with self.index_lock:
            self._ensure_index_locked()
            path = index_path(directory, day)
            try:
                con = connect_sqlite(path)
                try:
                    self._ensure_schema(con)
                    self._index_records(con, records)
                    con.execute(
                        "INSERT OR REPLACE INTO meta(k, v) VALUES ('fingerprint', ?)",
                        (day_fingerprint(directory, day),),
                    )
                    con.commit()
                finally:
                    con.close()
            except Exception:
                # The rows are on disk but not indexed: force one rebuild next time.
                self._index_ready_day = None
                raise

    def load_large_from_index(self) -> int:
        directory, day = self.directory(), self.day()
        if directory is None or not day:
            return 0
        path = index_path(directory, day)
        n = 0
        with self.index_lock:
            self.ensure_index()
            if not path.is_file():
                return 0
            n = self._remember_indexed_large(path)
        return n

    def _remember_indexed_large(self, path: Path) -> int:
        con = connect_sqlite(path)
        try:
            rows = _payloads(con, "SELECT payload FROM large_orders ORDER BY rowid")
        finally:
            con.close()
        keep = ram_window()
        recent = rows[-keep:] if len(rows) > keep else rows
        with self.lock:
            for rec in recent:
                self._remember_large_unlocked(rec)
                self._after_large_unlocked(rec)
            self._trim_large_quotes_unlocked()
        return len(rows)

    def _trim_large_quotes_unlocked(self) -> None:
        keep = ram_window() * 3
        if len(self.large_quotes) <= keep:
            return
        # Drop oldest compact quotes; disk index remains the source of truth.
        extra = len(self.large_quotes) - keep
        for key in list(self.large_quotes)[:extra]:
            self.large_quotes.pop(key, None)
        if len(self._causal_quotes) > keep:
            for key in list(self._causal_quotes)[: len(self._causal_quotes) - keep]:
                self._causal_quotes.pop(key, None)
        if len(self._need_rest) > keep:
            for key in list(self._need_rest)[: len(self._need_rest) - keep]:
                self._need_rest.pop(key, None)

    def _disk_lookup_unlocked(self, key: str) -> dict | None:
        # Pending miss: do not scan the whole day file on the hot upsert path.
        quote = self.large_quotes.get(("event_key", str(key)))
        return quote.as_dict() if quote is not None else None

    def _ensure_schema(self, con: sqlite3.Connection) -> None:
        con.execute("CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT)")
        con.execute("CREATE TABLE IF NOT EXISTS large_orders (event_key TEXT PRIMARY KEY, trade_key TEXT, payload TEXT)")
        con.execute("CREATE TABLE IF NOT EXISTS companions (event_key TEXT PRIMARY KEY, ticker TEXT, ns INTEGER, payload TEXT)")
        con.execute("CREATE INDEX IF NOT EXISTS companions_ticker_ns ON companions(ticker, ns)")
        con.execute("CREATE TABLE IF NOT EXISTS rest_fallback (trade_key TEXT PRIMARY KEY, payload TEXT)")

    def _index_records(self, con: sqlite3.Connection, records: list[dict]) -> None:
        """Index many rows in a fixed number of sqlite steps. A causal quote is never replaced by none."""
        if not records:
            return
        large: dict[str, tuple[str, dict]] = {}
        companions: dict[str, list] = {}
        rest: dict[str, str] = {}
        for rec in records:
            key = record_key(rec)
            match = trade_match_key(rec.get("symbol"), rec.get("execution_ts"), rec.get("price"), rec.get("size"))
            trade_key = "|".join(str(x) for x in match) if match else ""
            if is_large_record(rec):
                prev = large.get(key)
                if prev is not None and _causal_ok(prev[1]) and not _causal_ok(rec):
                    continue
                large[key] = (trade_key, rec)
            if is_companion_record(rec):
                ticker = str(rec.get("underlying") or rec.get("root") or "")
                ns = rec.get("execution_ts")
                if ticker and ns is not None:
                    companions[key] = [key, ticker, int(ns), _dumps(compact_payload(rec, COMPANION_FIELDS))]
            if rec.get("quote_source") in REST_SOURCES and trade_key:
                rest[trade_key] = _dumps(compact_payload(rec, LARGE_FIELDS))
        weak = [key for key, (_, rec) in large.items() if not _causal_ok(rec)]
        if weak:
            kept = _payloads(
                con,
                "SELECT payload FROM large_orders WHERE event_key IN (SELECT value FROM json_each(?))",
                (json.dumps(weak),),
            )
            for old in kept:
                if _causal_ok(old):
                    key = record_key(old)
                    _, rec = large.pop(key)
                    companions.pop(key, None)
                    match = trade_match_key(rec.get("symbol"), rec.get("execution_ts"), rec.get("price"), rec.get("size"))
                    rest.pop("|".join(str(x) for x in match) if match else "", None)
        if large:
            con.execute(
                "INSERT OR REPLACE INTO large_orders(event_key, trade_key, payload) "
                "SELECT json_extract(value, '$[0]'), json_extract(value, '$[1]'), json_extract(value, '$[2]') FROM json_each(?)",
                (_dumps([[k, t, _dumps(compact_payload(r, LARGE_FIELDS))] for k, (t, r) in large.items()]),),
            )
        if companions:
            con.execute(
                "INSERT OR REPLACE INTO companions(event_key, ticker, ns, payload) "
                "SELECT json_extract(value, '$[0]'), json_extract(value, '$[1]'), json_extract(value, '$[2]'), "
                "json_extract(value, '$[3]') FROM json_each(?)",
                (_dumps(list(companions.values())),),
            )
        if rest:
            con.execute(
                "INSERT OR REPLACE INTO rest_fallback(trade_key, payload) "
                "SELECT json_extract(value, '$[0]'), json_extract(value, '$[1]') FROM json_each(?)",
                (_dumps([[k, v] for k, v in rest.items()]),),
            )


def _dumps(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _payloads(con: sqlite3.Connection, sql: str, args: tuple = ()) -> list[dict]:
    """Payload column as dicts, fetched in one sqlite step."""
    # Payloads stay strings inside the array: sqlite rejects NaN, Python's reader does not.
    row = con.execute(f"SELECT json_group_array(payload) FROM ({sql})", args).fetchone()
    return [json.loads(text) for text in json.loads(row[0])] if row and row[0] else []


def _needs_rest(rec: dict) -> bool:
    return any(rec.get(name) is None for name in ("bid", "ask", "iv", "delta"))


def _causal_ok(rec: dict | None) -> bool:
    if not isinstance(rec, dict):
        return False
    bid, ask, q_ns, exec_ns = rec.get("bid"), rec.get("ask"), rec.get("quote_ts"), rec.get("execution_ts")
    if bid is None or ask is None or q_ns is None or exec_ns is None:
        return False
    try:
        return int(q_ns) <= int(exec_ns) and float(bid) > 0 and float(ask) > 0
    except (TypeError, ValueError):
        return False
