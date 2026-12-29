"""SQLite WAL store for SQRC看盘 displayed large orders.

The day's option prints, combined orders, and dark-pool large prints live on
disk. RAM keeps only a short recent window. Writes merge; existing rows are
never deleted or shortened. Observation only; PRODUCTION_WEIGHT stays 0.0.

Quotes are not stored here. Recording of raw quotes/trades stays cancelled.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from pathlib import Path

PRODUCTION_WEIGHT = 0.0

RAM_WINDOW = int(os.environ.get("KANPAN_RAM_WINDOW", "500") or 500)
PAGE_CACHE_KIB = int(os.environ.get("KANPAN_SQLITE_CACHE_KIB", "512") or 512)
QUOTE_IDLE_S = float(os.environ.get("KANPAN_QUOTE_IDLE_S", "900") or 900)
QUOTE_MAP_MAX = int(os.environ.get("KANPAN_QUOTE_MAP_MAX", "2500") or 2500)
# 5s covers the 1.5s causal window plus typical late trade arrival.
QUOTE_RING_S = float(os.environ.get("KANPAN_QUOTE_RING_S", "5") or 5)
QUOTE_RING_MAX = int(os.environ.get("KANPAN_QUOTE_RING_MAX", "128") or 128)
QUOTE_ROWS_MAX = int(os.environ.get("KANPAN_QUOTE_ROWS_MAX", "40000") or 40000)
DARK_PRINT_KEEP = int(os.environ.get("KANPAN_DARK_PRINT_KEEP", "4000") or 4000)
OPT_PRINT_KEEP = int(os.environ.get("KANPAN_OPT_PRINT_KEEP", "800") or 800)
RSS_WARN_BYTES = 2 * 1024 * 1024 * 1024

_SKIP_JSON = {"at"}


def ram_window() -> int:
    try:
        return max(1, int(os.environ.get("KANPAN_RAM_WINDOW", str(RAM_WINDOW)) or RAM_WINDOW))
    except (TypeError, ValueError):
        return 500


def process_rss_bytes() -> int:
    """Current process RSS. Windows uses GetProcessMemoryInfo; Linux uses /proc."""
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
            return int(counters.WorkingSetSize)
        except Exception:
            return 0
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        return 0
    return 0


def _json_default(value):
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:
            return str(value)
    if isinstance(value, (set, tuple)):
        return list(value)
    return str(value)


def dumps_row(row: dict) -> str:
    payload = {k: v for k, v in row.items() if k not in _SKIP_JSON}
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=_json_default)


def loads_row(text: str) -> dict:
    got = json.loads(text)
    return got if isinstance(got, dict) else {}


def connect_sqlite(path: str | Path, *, wal: bool = True) -> sqlite3.Connection:
    con = sqlite3.connect(str(path), timeout=30.0, check_same_thread=False)
    con.execute(f"PRAGMA cache_size = {-abs(PAGE_CACHE_KIB)}")
    con.execute("PRAGMA mmap_size = 0")
    con.execute("PRAGMA temp_store = FILE")
    if wal:
        con.execute("PRAGMA journal_mode = WAL")
        con.execute("PRAGMA synchronous = NORMAL")
        con.execute("PRAGMA wal_autocheckpoint = 1000")
    return con


def store_path(directory: str | Path, day: str) -> Path:
    return Path(directory) / f"{str(day)[:10]}.sqlite"


class KanpanStore:
    """One trading day's displayed large orders, indexed for keyset pages."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self._con = connect_sqlite(self.path, wal=True)
        self._init_schema()

    def close(self) -> None:
        with self.lock:
            try:
                self._con.close()
            except Exception:
                pass

    def _init_schema(self) -> None:
        with self.lock:
            cur = self._con
            cur.execute(
                "CREATE TABLE IF NOT EXISTS prints ("
                "id INTEGER PRIMARY KEY, ns INTEGER NOT NULL, ticker TEXT, payload TEXT NOT NULL)"
            )
            cur.execute("CREATE INDEX IF NOT EXISTS prints_ns_id ON prints(ns DESC, id DESC)")
            cur.execute(
                "CREATE TABLE IF NOT EXISTS orders ("
                "id INTEGER PRIMARY KEY, ns INTEGER NOT NULL, ticker TEXT, payload TEXT NOT NULL)"
            )
            cur.execute("CREATE INDEX IF NOT EXISTS orders_ns_id ON orders(ns DESC, id DESC)")
            cur.execute(
                "CREATE TABLE IF NOT EXISTS dark ("
                "id INTEGER PRIMARY KEY, ns INTEGER NOT NULL, ticker TEXT, payload TEXT NOT NULL)"
            )
            cur.execute("CREATE INDEX IF NOT EXISTS dark_ns_id ON dark(ns DESC, id DESC)")
            cur.execute(
                "CREATE TABLE IF NOT EXISTS summary ("
                "kind TEXT NOT NULL, ticker TEXT NOT NULL, n INTEGER NOT NULL DEFAULT 0, "
                "money REAL NOT NULL DEFAULT 0, bull REAL NOT NULL DEFAULT 0, bear REAL NOT NULL DEFAULT 0, "
                "pin REAL NOT NULL DEFAULT 0, unk REAL NOT NULL DEFAULT 0, mid REAL NOT NULL DEFAULT 0, "
                "combo REAL NOT NULL DEFAULT 0, ultra INTEGER NOT NULL DEFAULT 0, "
                "PRIMARY KEY (kind, ticker))"
            )
            cur.execute("CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT)")
            cur.commit()

    def upsert_print(self, row: dict) -> None:
        self._upsert("prints", row)

    def upsert_order(self, row: dict) -> None:
        self._upsert("orders", row)
        self._rebuild_summary_row("option", row)

    def upsert_dark(self, row: dict) -> None:
        prev = self.get("dark", int(row["id"])) if row.get("id") is not None else None
        self._upsert("dark", row)
        self._apply_summary_delta("dark", prev, row)

    def _upsert(self, table: str, row: dict) -> None:
        if row.get("id") is None or row.get("ns") is None:
            return
        with self.lock:
            self._con.execute(
                f"INSERT INTO {table}(id, ns, ticker, payload) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET ns=excluded.ns, ticker=excluded.ticker, payload=excluded.payload",
                (int(row["id"]), int(row["ns"]), str(row.get("ticker") or ""), dumps_row(row)),
            )
            self._con.commit()

    def get(self, table: str, row_id: int) -> dict | None:
        with self.lock:
            got = self._con.execute(f"SELECT payload FROM {table} WHERE id = ?", (int(row_id),)).fetchone()
        return loads_row(got[0]) if got else None

    def count(self, table: str) -> int:
        with self.lock:
            got = self._con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
        return int(got[0] if got else 0)

    def load_all(self, table: str) -> list[dict]:
        with self.lock:
            rows = self._con.execute(f"SELECT payload FROM {table} ORDER BY ns DESC, id DESC").fetchall()
        return [loads_row(text) for (text,) in rows]

    def recent(self, table: str, limit: int | None = None) -> list[dict]:
        return self.page(table, limit=limit or ram_window())["rows"]

    def page(
        self,
        table: str,
        *,
        limit: int = 200,
        after_ns: int | None = None,
        after_id: int | None = None,
    ) -> dict:
        limit = max(1, min(int(limit or 200), 1000))
        sql = f"SELECT id, ns, payload FROM {table}"
        args: list = []
        if after_ns is not None and after_id is not None:
            sql += " WHERE (ns < ?) OR (ns = ? AND id < ?)"
            args.extend([int(after_ns), int(after_ns), int(after_id)])
        sql += " ORDER BY ns DESC, id DESC LIMIT ?"
        args.append(limit + 1)
        with self.lock:
            fetched = self._con.execute(sql, args).fetchall()
        more = len(fetched) > limit
        fetched = fetched[:limit]
        rows = [loads_row(payload) for _id, _ns, payload in fetched]
        nxt = None
        if more and fetched:
            nxt = {"after_ns": int(fetched[-1][1]), "after_id": int(fetched[-1][0])}
        return {"rows": rows, "next": nxt, "limit": limit}

    def summaries(self, kind: str) -> list[dict]:
        with self.lock:
            rows = self._con.execute(
                "SELECT ticker, n, money, bull, bear, pin, unk, mid, combo, ultra "
                "FROM summary WHERE kind = ? ORDER BY money DESC",
                (kind,),
            ).fetchall()
        out = []
        for ticker, n, money, bull, bear, pin, unk, mid, combo, ultra in rows:
            out.append({
                "ticker": ticker, "n": int(n), "money": float(money),
                "bull": float(bull), "bear": float(bear), "pin": float(pin),
                "unk": float(unk), "mid": float(mid), "combo": float(combo),
                "ultra": int(ultra),
            })
        return out

    def replace_orders(self, orders: list[dict]) -> None:
        """Merge the latest combined orders. Never deletes rows already stored."""
        with self.lock:
            for row in orders:
                if row.get("id") is None or row.get("ns") is None:
                    continue
                self._con.execute(
                    "INSERT INTO orders(id, ns, ticker, payload) VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(id) DO UPDATE SET ns=excluded.ns, ticker=excluded.ticker, payload=excluded.payload",
                    (int(row["id"]), int(row["ns"]), str(row.get("ticker") or ""), dumps_row(row)),
                )
            self._con.execute("DELETE FROM summary WHERE kind = 'option'")
            for row in orders:
                self._add_summary_unlocked("option", row)
            # Keep summaries for stored orders that were not in this combine pass.
            stored_ids = {int(o["id"]) for o in orders if o.get("id") is not None}
            extra = self._con.execute("SELECT id, payload FROM orders").fetchall()
            for oid, payload in extra:
                if int(oid) not in stored_ids:
                    self._add_summary_unlocked("option", loads_row(payload))
            self._con.commit()

    def _rebuild_summary_row(self, kind: str, row: dict) -> None:
        with self.lock:
            self._con.execute("DELETE FROM summary WHERE kind = ?", (kind,))
            table = "orders" if kind == "option" else "dark"
            for payload, in self._con.execute(f"SELECT payload FROM {table}"):
                self._add_summary_unlocked(kind, loads_row(payload))
            self._con.commit()

    def _apply_summary_delta(self, kind: str, prev: dict | None, row: dict) -> None:
        with self.lock:
            if prev is not None:
                self._add_summary_unlocked(kind, prev, sign=-1)
            self._add_summary_unlocked(kind, row, sign=1)
            self._con.commit()

    def _add_summary_unlocked(self, kind: str, row: dict, sign: int = 1) -> None:
        ticker = str(row.get("ticker") or "")
        if not ticker:
            return
        side = str(row.get("side") or "unk")
        money = float(row.get("money") or 0.0) * sign
        n = 1 * sign
        ultra = (1 if row.get("ultra") else 0) * sign
        buckets = {name: 0.0 for name in ("bull", "bear", "pin", "unk", "mid", "combo")}
        if side in buckets:
            buckets[side] = money
        else:
            buckets["unk"] = money
        self._con.execute(
            "INSERT INTO summary(kind, ticker, n, money, bull, bear, pin, unk, mid, combo, ultra) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(kind, ticker) DO UPDATE SET "
            "n = n + excluded.n, money = money + excluded.money, bull = bull + excluded.bull, "
            "bear = bear + excluded.bear, pin = pin + excluded.pin, unk = unk + excluded.unk, "
            "mid = mid + excluded.mid, combo = combo + excluded.combo, ultra = ultra + excluded.ultra",
            (kind, ticker, n, money, buckets["bull"], buckets["bear"], buckets["pin"],
             buckets["unk"], buckets["mid"], buckets["combo"], ultra),
        )


class LatestQuote:
    """Time-bounded quote ring. Keeps enough history for a late trade to find its pre-trade NBBO."""

    __slots__ = ("rows", "touched")

    def __init__(self):
        self.rows: list[tuple[list, int]] = []
        self.touched = time.monotonic()

    def __iter__(self):
        return iter(self.rows)

    def __bool__(self):
        return bool(self.rows)

    def __len__(self):
        return len(self.rows)

    def append(self, item) -> None:
        """deque-compatible: tests still do tape.quotes[symbol].append((row, recv))."""
        if isinstance(item, tuple) and item and isinstance(item[0], (list, tuple)):
            self.put(list(item[0]), int(item[1]) if len(item) > 1 and item[1] is not None else 0)
            return
        if isinstance(item, (list, tuple)):
            self.put(list(item), 0)

    def __getitem__(self, index):
        return self.rows[index]

    def put(self, packed: list, recorded_ns: int) -> int:
        """Append one quote. Returns how many old rows were dropped."""
        row = list(packed[:3])
        if self.rows:
            last = self.rows[-1][0]
            if last and len(last) > 2 and row[2] == last[2] and row[0] == last[0] and row[1] == last[1]:
                self.touched = time.monotonic()
                return 0
        self.rows.append((row, int(recorded_ns)))
        self.touched = time.monotonic()
        return self.trim()

    def trim(self, *, keep_s: float | None = None, cap: int | None = None) -> int:
        keep_s = QUOTE_RING_S if keep_s is None else float(keep_s)
        cap = QUOTE_RING_MAX if cap is None else int(cap)
        before = len(self.rows)
        if self.rows and keep_s > 0:
            newest = self.rows[-1][0][2] if self.rows[-1][0] and len(self.rows[-1][0]) > 2 else None
            if newest is not None:
                cutoff = int(newest) - int(keep_s * 1_000_000_000)
                while len(self.rows) > 1:
                    q_ns = self.rows[0][0][2] if self.rows[0][0] and len(self.rows[0][0]) > 2 else None
                    if q_ns is None or int(q_ns) >= cutoff:
                        break
                    self.rows.pop(0)
        if cap > 0 and len(self.rows) > cap:
            del self.rows[:-cap]
        return before - len(self.rows)


class LatestQuoteMap(dict):
    """Contract -> quote ring. Caps contracts, per-contract rows, and total rows."""

    latest_only = True

    def __missing__(self, symbol):
        slot = LatestQuote()
        self[symbol] = slot
        return slot

    def row_count(self) -> int:
        return sum(len(slot) for slot in self.values() if slot is not None)

    def put(self, symbol: str, packed: list, recorded_ns: int) -> None:
        slot = self.get(symbol)
        if not isinstance(slot, LatestQuote):
            slot = LatestQuote()
            self[symbol] = slot
        slot.put(packed, recorded_ns)
        self._trim_global()

    def _trim_global(self) -> None:
        cap = QUOTE_ROWS_MAX
        if cap <= 0:
            return
        total = self.row_count()
        if total <= cap:
            return
        # Drop oldest rows from the least recently touched contracts first.
        ranked = sorted(self.items(), key=lambda kv: getattr(kv[1], "touched", 0.0))
        for _symbol, slot in ranked:
            if total <= cap:
                break
            rows = getattr(slot, "rows", None)
            if not rows or len(rows) <= 1:
                continue
            drop = min(len(rows) - 1, total - cap)
            del rows[:drop]
            total -= drop

    def evict(self, *, idle_s: float | None = None, cap: int | None = None, keep: set[str] | None = None) -> int:
        idle_s = QUOTE_IDLE_S if idle_s is None else float(idle_s)
        cap = QUOTE_MAP_MAX if cap is None else int(cap)
        keep = set(keep or ())
        now = time.monotonic()
        dropped = 0
        for symbol in list(self):
            slot = self.get(symbol)
            if symbol in keep:
                continue
            touched = getattr(slot, "touched", now)
            if idle_s > 0 and now - float(touched) > idle_s:
                self.pop(symbol, None)
                dropped += 1
        if len(self) > cap:
            ranked = sorted(
                ((getattr(slot, "touched", 0.0), symbol) for symbol, slot in self.items() if symbol not in keep),
            )
            overflow = len(self) - cap
            for _touched, symbol in ranked[: max(0, overflow)]:
                self.pop(symbol, None)
                dropped += 1
        return dropped


def put_latest_quote(store: dict, symbol: str, packed: list, recorded_ns: int) -> None:
    if isinstance(store, LatestQuoteMap):
        store.put(symbol, packed, recorded_ns)
        return
    slot = store.get(symbol)
    if not isinstance(slot, LatestQuote):
        slot = LatestQuote()
        store[symbol] = slot
    slot.put(packed, recorded_ns)
    trim = getattr(store, "_trim_global", None)
    if callable(trim):
        trim()


def trim_print_seq(seq: list, keep: int) -> None:
    if keep > 0 and len(seq) > keep:
        del seq[:-keep]
