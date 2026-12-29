"""Binance BTC/ETH live recorder core. Observation only, PRODUCTION_WEIGHT = 0.0.

Public market data only (no API key). Crypto comes from Binance via cryptofeed,
never Alpaca. Runtime files stay under data/live_window/crypto/ and are gitignored.

cryptofeed Binance TRADES is the exchange aggTrade stream: one print per
aggregate trade id, with the taker/aggressor side. Direction is always BUY or
SELL with dir_source='EXCHANGE'.

Default is live-only: keep BTC/ETH net-flow aggregates since the ET day starts,
plus a bounded recent ≥$100K list, and write only latest.json / status.json.
Raw trade and book files are not written unless persist=True.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
import uuid
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

PRODUCTION_WEIGHT = 0.0
assert PRODUCTION_WEIGHT == 0.0

CRYPTO_MIN = 100_000  # crypto large-order floor; kept local so the recorder needs no pandas
CRYPTO_ALERT = 500_000  # David: crypto alert ≥ $500K; large stays ≥ $100K
DEFAULT_BOOK_LEVELS = 20
DEFAULT_MAX_FILE_BYTES = 100 * 1024 * 1024
LATEST_LARGE_KEEP = 80
SOURCE = "binance"
DIR_SOURCE = "EXCHANGE"
SPOT_SYMBOLS = ("BTC-USDT", "ETH-USDT")
FLUSH_EVERY = 64
FLUSH_SECONDS = 1.0
HEALTH_WINDOW_S = 60
HEALTH_RECONNECT_KEEP = 64
ATOMIC_REPLACE_TRIES = 5
ATOMIC_REPLACE_SLEEP = 0.03  # 20-50 ms; Windows readers can lock latest.json
LATEST_WRITE_INTERVAL_S = 0.25  # trades can arrive faster than the page needs
READ_LATEST_TRIES = 5
READ_LATEST_SLEEP = 0.02
log = logging.getLogger(__name__)
_JSON_LOCKS: dict[str, threading.Lock] = {}
_JSON_LOCKS_GUARD = threading.Lock()


def utc_day(ts: float | None = None) -> str:
    when = datetime.fromtimestamp(time.time() if ts is None else float(ts), tz=timezone.utc)
    return when.strftime("%Y-%m-%d")


def et_day(ts: float | None = None) -> str:
    from zoneinfo import ZoneInfo

    when = datetime.fromtimestamp(time.time() if ts is None else float(ts), tz=ZoneInfo("America/New_York"))
    return when.strftime("%Y-%m-%d")


def _flow_bucket() -> dict:
    return {"buy": 0.0, "sell": 0.0, "buy_n": 0, "sell_n": 0}


def flow_view(agg: dict) -> dict:
    out = {}
    for key in ("BTCUSDT", "ETHUSDT", "ALL"):
        bucket = agg.get(key) or _flow_bucket()
        buy, sell = float(bucket["buy"]), float(bucket["sell"])
        out[key] = {
            "buy": round(buy, 2),
            "sell": round(sell, 2),
            "net": round(buy - sell, 2),
            "buy_n": int(bucket["buy_n"]),
            "sell_n": int(bucket["sell_n"]),
        }
    return out


def default_crypto_dir(root: Path | str | None = None) -> Path:
    env = os.environ.get("LIVE_WINDOW_CRYPTO_DIR", "").strip()
    if env:
        return Path(env)
    base = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    return base / "data" / "live_window" / "crypto"


def crypto_large_order_threshold(symbol: str | None = None) -> float:
    return float(CRYPTO_MIN)


def crypto_alert_threshold(symbol: str | None = None) -> float:
    return float(CRYPTO_ALERT)


def book_levels(raw: str | int | None = None) -> int:
    if raw is None:
        raw = os.environ.get("CRYPTO_BOOK_LEVELS", DEFAULT_BOOK_LEVELS)
    try:
        n = int(raw)
    except (TypeError, ValueError):
        n = DEFAULT_BOOK_LEVELS
    return max(1, min(n, 100))


def max_file_bytes(raw: str | int | None = None) -> int:
    if raw is None:
        raw = os.environ.get("CRYPTO_MAX_FILE_BYTES", DEFAULT_MAX_FILE_BYTES)
    try:
        n = int(raw)
    except (TypeError, ValueError):
        n = DEFAULT_MAX_FILE_BYTES
    return max(1024, n)


def compact_symbol(symbol: str | None) -> str:
    s = str(symbol or "").strip().upper().replace("_", "-")
    return s.replace("-", "").replace("/", "")


def market_of(symbol: str | None = None, exchange: str | None = None) -> str:
    return "spot"


def _as_float(value) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def map_aggressor_side(side=None, raw: dict | None = None) -> str | None:
    """Map exchange aggressor/taker side to BUY/SELL. Never returns '?'."""
    token = str(side or "").strip().upper()
    if token in {"BUY", "B", "BID", "TAKER_BUY"}:
        return "BUY"
    if token in {"SELL", "S", "ASK", "TAKER_SELL"}:
        return "SELL"
    payload = raw if isinstance(raw, dict) else {}
    if "m" in payload:
        # Binance: m=true means the buyer is the maker, so the taker sold.
        return "SELL" if bool(payload.get("m")) else "BUY"
    maker = payload.get("isBuyerMaker")
    if maker is not None:
        return "SELL" if bool(maker) else "BUY"
    return None


def trade_flags(notional: float, symbol: str | None = None) -> dict:
    large_cut = crypto_large_order_threshold(symbol)
    alert_cut = crypto_alert_threshold(symbol)
    money = float(notional or 0.0)
    return {
        "large": money >= large_cut,
        "alert": money >= alert_cut,
        "large_threshold": large_cut,
        "alert_threshold": alert_cut,
    }


def normalize_trade(trade, receipt_timestamp: float | None = None, *, exchange: str | None = None) -> dict | None:
    """Normalize a cryptofeed Trade (or a simple mock) into one recorded row."""
    raw = getattr(trade, "raw", None)
    if raw is None and isinstance(trade, dict):
        raw = trade.get("raw") if isinstance(trade.get("raw"), dict) else trade
        getter = trade.get
    else:
        getter = lambda key, default=None: getattr(trade, key, default)  # noqa: E731
        if isinstance(trade, dict):
            getter = trade.get
            raw = trade.get("raw") if isinstance(trade.get("raw"), dict) else trade

    side = map_aggressor_side(getter("side"), raw if isinstance(raw, dict) else None)
    if side not in {"BUY", "SELL"}:
        return None
    price = _as_float(getter("price"))
    size = _as_float(getter("amount") if getter("amount") is not None else getter("size"))
    if price is None or size is None or price <= 0 or size <= 0:
        return None
    exchange_ts = _as_float(getter("timestamp"))
    receive_ts = _as_float(receipt_timestamp)
    if receive_ts is None:
        receive_ts = _as_float(getter("receipt_timestamp")) or time.time()
    if exchange_ts is None:
        exchange_ts = receive_ts
    symbol = compact_symbol(getter("symbol"))
    if symbol not in {"BTCUSDT", "ETHUSDT"}:
        return None
    exch = str(exchange or getter("exchange") or SOURCE).upper()
    market = market_of(getter("symbol"), exch)
    trade_id = getter("id")
    if trade_id is None and isinstance(raw, dict):
        trade_id = raw.get("a") or raw.get("t")
    notional = price * size
    flags = trade_flags(notional, symbol)
    row = {
        "exchange_ts": exchange_ts,
        "receive_ts": receive_ts,
        "price": price,
        "size": size,
        "notional_usd": notional,
        "trade_id": str(trade_id) if trade_id is not None else "",
        "side": side,
        "dir_source": DIR_SOURCE,
        "symbol": symbol,
        "market": market,
        "exchange": exch or "BINANCE",
        "source": SOURCE,
        "large": flags["large"],
        "alert": flags["alert"],
    }
    if isinstance(raw, dict):
        if raw.get("f") is not None:
            row["first_trade_id"] = str(raw.get("f"))
        if raw.get("l") is not None:
            row["last_trade_id"] = str(raw.get("l"))
    return row


def _levels_from_side(side, *, reverse: bool, depth: int) -> list[list[float]]:
    items: list[tuple[float, float]] = []
    if side is None:
        return []
    if isinstance(side, dict):
        pairs = side.items()
    elif hasattr(side, "items"):
        pairs = side.items()
    else:
        pairs = side
    for entry in pairs:
        if isinstance(entry, (list, tuple)) and len(entry) >= 2:
            px, sz = entry[0], entry[1]
        else:
            continue
        price, size = _as_float(px), _as_float(sz)
        if price is None or size is None or size <= 0:
            continue
        items.append((price, size))
    items.sort(key=lambda x: x[0], reverse=reverse)
    return [[px, sz] for px, sz in items[:depth]]


def extract_book_sides(book, depth: int) -> tuple[list[list[float]], list[list[float]]]:
    inner = getattr(book, "book", book)
    bids = getattr(inner, "bids", None)
    asks = getattr(inner, "asks", None)
    if bids is None and isinstance(book, dict):
        bids = book.get("bids")
        asks = book.get("asks")
        inner_book = book.get("book")
        if bids is None and isinstance(inner_book, dict):
            bids = inner_book.get("bids")
            asks = inner_book.get("asks")
    return (
        _levels_from_side(bids, reverse=True, depth=depth),
        _levels_from_side(asks, reverse=False, depth=depth),
    )


def book_metrics(bids: list[list[float]], asks: list[list[float]]) -> dict:
    best_bid = bids[0][0] if bids else None
    best_ask = asks[0][0] if asks else None
    mid = spread = None
    if best_bid is not None and best_ask is not None:
        mid = (best_bid + best_ask) / 2.0
        spread = best_ask - best_bid
    bid_usd = sum(px * sz for px, sz in bids)
    ask_usd = sum(px * sz for px, sz in asks)
    denom = bid_usd + ask_usd
    imbalance = ((bid_usd - ask_usd) / denom) if denom else None
    return {
        "best_bid": best_bid,
        "best_ask": best_ask,
        "mid": mid,
        "spread": spread,
        "bid_depth_usd": bid_usd,
        "ask_depth_usd": ask_usd,
        "imbalance": imbalance,
    }


def normalize_book(book, receipt_timestamp: float | None = None, *, depth: int | None = None,
                   exchange: str | None = None) -> dict | None:
    depth = book_levels(depth)
    bids, asks = extract_book_sides(book, depth)
    if not bids and not asks:
        return None
    getter = book.get if isinstance(book, dict) else lambda key, default=None: getattr(book, key, default)
    symbol = compact_symbol(getter("symbol"))
    if symbol not in {"BTCUSDT", "ETHUSDT"}:
        return None
    exch = str(exchange or getter("exchange") or SOURCE).upper()
    market = market_of(getter("symbol"), exch)
    exchange_ts = _as_float(getter("timestamp"))
    receive_ts = _as_float(receipt_timestamp) or time.time()
    metrics = book_metrics(bids, asks)
    return {
        "exchange_ts": exchange_ts if exchange_ts is not None else receive_ts,
        "receive_ts": receive_ts,
        "symbol": symbol,
        "market": market,
        "exchange": "BINANCE",
        "source": SOURCE,
        "depth": depth,
        "bids": bids,
        "asks": asks,
        **metrics,
    }


def _require_zstd():
    try:
        import zstandard as zstd
    except ImportError as exc:  # pragma: no cover - Windows deploy installs it
        raise RuntimeError("zstandard is required for crypto jsonl.zst files") from exc
    return zstd


class RotatingZstdJsonl:
    """Append-only zstd jsonl writer. Rotates before any file exceeds max_bytes."""

    def __init__(self, directory: Path | str, prefix: str, *, max_bytes: int | None = None,
                 flush_every: int = FLUSH_EVERY, flush_seconds: float = FLUSH_SECONDS):
        self.directory = Path(directory)
        self.prefix = prefix
        self.max_bytes = max_file_bytes(max_bytes)
        self.flush_every = max(1, int(flush_every))
        self.flush_seconds = float(flush_seconds)
        self._buf: list[bytes] = []
        self._part = 1
        self._last_flush = time.time()
        self.directory.mkdir(parents=True, exist_ok=True)
        self._part = self._discover_part()

    def _discover_part(self) -> int:
        parts = [1]
        for path in self.directory.glob(f"{self.prefix}*.jsonl.zst"):
            name = path.name
            if name == f"{self.prefix}.jsonl.zst":
                parts.append(1)
            elif name.startswith(f"{self.prefix}.part") and name.endswith(".jsonl.zst"):
                mid = name[len(self.prefix) + 5:-9]
                if mid.isdigit():
                    parts.append(int(mid))
        current = max(parts)
        path = self.path_for(current)
        if path.is_file() and path.stat().st_size >= self.max_bytes:
            return current + 1
        return current

    def path_for(self, part: int) -> Path:
        if part <= 1:
            return self.directory / f"{self.prefix}.jsonl.zst"
        return self.directory / f"{self.prefix}.part{part:03d}.jsonl.zst"

    @property
    def path(self) -> Path:
        return self.path_for(self._part)

    def write(self, row: dict) -> None:
        line = (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        self._buf.append(line)
        due = len(self._buf) >= self.flush_every or (time.time() - self._last_flush) >= self.flush_seconds
        if due:
            self.flush()

    def flush(self) -> None:
        if not self._buf:
            return
        zstd = _require_zstd()
        blob = zstd.ZstdCompressor(level=3).compress(b"".join(self._buf))
        self._buf.clear()
        self._last_flush = time.time()
        path = self.path
        if path.is_file() and path.stat().st_size > 0 and path.stat().st_size + len(blob) > self.max_bytes:
            self._part += 1
            path = self.path
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("ab") as fh:
            fh.write(blob)
        if path.stat().st_size >= self.max_bytes:
            self._part += 1

    def close(self) -> None:
        self.flush()


def iter_jsonl_zst(path: Path):
    """Read concatenated zstd frames written by RotatingZstdJsonl.flush()."""
    zstd = _require_zstd()
    dctx = zstd.ZstdDecompressor()
    with Path(path).open("rb") as fh:
        with dctx.stream_reader(fh, read_across_frames=True) as reader:
            buf = b""
            while True:
                chunk = reader.read(1 << 16)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if line.strip():
                        yield json.loads(line.decode("utf-8"))
            if buf.strip():
                yield json.loads(buf.decode("utf-8"))


def list_runtime_files(day_dir: Path, prefix: str) -> list[Path]:
    day_dir = Path(day_dir)
    files = []
    first = day_dir / f"{prefix}.jsonl.zst"
    if first.is_file():
        files.append(first)
    files.extend(sorted(day_dir.glob(f"{prefix}.part*.jsonl.zst")))
    return files


class CryptoRecorder:
    """In-process recorder used by the supervised crypto process and by tests."""

    def __init__(self, root: Path | str | None = None, *, data_dir: Path | str | None = None,
                 depth: int | None = None, max_bytes: int | None = None, flush_every: int = FLUSH_EVERY,
                 persist: bool = False):
        self.root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
        self.data_dir = Path(data_dir) if data_dir is not None else default_crypto_dir(self.root)
        self.depth = book_levels(depth)
        self.max_bytes = max_file_bytes(max_bytes)
        self.flush_every = flush_every
        self.persist = bool(persist)
        self._lock = threading.RLock()
        self._writers: dict[tuple[str, str], RotatingZstdJsonl] = {}
        self._books: dict[tuple[str, str], dict] = {}
        self._last_snap_sec: dict[tuple[str, str], int] = {}
        self._large: deque[dict] = deque(maxlen=LATEST_LARGE_KEEP)
        self._alerts: deque[dict] = deque(maxlen=LATEST_LARGE_KEEP)
        self._flow_day = ""
        self._flow: dict[str, dict] = {}
        self._seen: dict[str, set[str]] = {}
        self._seen_order: dict[str, list[str]] = {}
        self.trade_count = 0
        self.book_count = 0
        self.started_at = time.time()
        self.last_trade_at = None
        self.last_book_at = None
        self.status = "starting"
        self.last_error = ""
        self._last_latest_write = 0.0
        self._latest_dirty = False
        self._msg_buckets = [0] * HEALTH_WINDOW_S
        self._msg_bucket_sec = 0
        self._reconnects_today = 0
        self._reconnect_day = ""
        self._reconnect_at: deque[float] = deque(maxlen=HEALTH_RECONNECT_KEEP)
        self._was_down = False
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def _et_day(self, ts: float | None = None) -> str:
        from zoneinfo import ZoneInfo
        when = datetime.fromtimestamp(time.time() if ts is None else float(ts), tz=ZoneInfo("America/New_York"))
        return when.date().isoformat()

    def _roll_health_unlocked(self, now: float) -> None:
        now_sec = int(now)
        day = self._et_day(now)
        if day != self._reconnect_day:
            self._reconnect_day = day
            self._reconnects_today = 0
        if self._msg_bucket_sec == 0:
            self._msg_bucket_sec = now_sec
            return
        delta = now_sec - self._msg_bucket_sec
        if delta <= 0:
            return
        if delta >= HEALTH_WINDOW_S:
            self._msg_buckets = [0] * HEALTH_WINDOW_S
        else:
            for step in range(1, delta + 1):
                self._msg_buckets[(self._msg_bucket_sec + step) % HEALTH_WINDOW_S] = 0
        self._msg_bucket_sec = now_sec

    def _note_health_message_unlocked(self, now: float) -> None:
        self._roll_health_unlocked(now)
        self._msg_buckets[int(now) % HEALTH_WINDOW_S] += 1
        if self._was_down:
            self._reconnects_today += 1
            self._reconnect_at.append(now)
            self._was_down = False

    def note_reconnect(self) -> None:
        with self._lock:
            self._was_down = True
            self._roll_health_unlocked(time.time())

    def health_counters_unlocked(self, now: float | None = None) -> dict:
        stamp = time.time() if now is None else float(now)
        self._roll_health_unlocked(stamp)
        cutoff = stamp - 600.0
        return {
            "messages_60s": int(sum(self._msg_buckets)),
            "reconnects_today": int(self._reconnects_today),
            "reconnects_10m": sum(1 for ts in self._reconnect_at if ts >= cutoff),
        }

    def day_dir(self, ts: float | None = None) -> Path:
        path = self.data_dir / utc_day(ts)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _writer(self, kind: str, market: str, symbol: str, ts: float) -> RotatingZstdJsonl:
        day = utc_day(ts)
        key = (day, f"{kind}-{market}-{symbol}")
        writer = self._writers.get(key)
        if writer is None:
            writer = RotatingZstdJsonl(self.day_dir(ts), f"{kind}-{market}-{symbol}",
                                       max_bytes=self.max_bytes, flush_every=self.flush_every)
            self._writers[key] = writer
        return writer

    def _roll_flow_unlocked(self, ts: float) -> None:
        day = et_day(ts)
        if day == self._flow_day:
            return
        self._flow_day = day
        self._flow = {}
        self._seen = {}
        self._seen_order = {}
        self._large.clear()
        self._alerts.clear()

    def _add_flow_unlocked(self, row: dict) -> None:
        side = row.get("side")
        if side not in {"BUY", "SELL"}:
            return
        symbol = str(row.get("symbol") or "").upper().replace("-", "")
        if symbol not in {"BTCUSDT", "ETHUSDT"}:
            return
        money = float(row.get("notional_usd") or 0)
        if money <= 0:
            return
        for key in (symbol, "ALL"):
            bucket = self._flow.setdefault(key, _flow_bucket())
            if side == "BUY":
                bucket["buy"] += money
                bucket["buy_n"] += 1
            else:
                bucket["sell"] += money
                bucket["sell_n"] += 1

    def _remember_unlocked(self, venue: str, trade_id: str) -> bool:
        if not trade_id:
            return True
        seen = self._seen.setdefault(venue, set())
        order = self._seen_order.setdefault(venue, [])
        if trade_id in seen:
            return False
        seen.add(trade_id)
        order.append(trade_id)
        if len(order) > 4000:
            old = order.pop(0)
            seen.discard(old)
        return True

    def on_trade(self, trade, receipt_timestamp: float | None = None) -> dict | None:
        row = normalize_trade(trade, receipt_timestamp)
        if row is None:
            return None
        with self._lock:
            self._roll_flow_unlocked(float(row.get("exchange_ts") or row["receive_ts"]))
            venue = str(row.get("exchange") or "BINANCE")
            if not self._remember_unlocked(venue, str(row.get("trade_id") or "")):
                return None
            if self.persist:
                self._writer("trades", row["market"], row["symbol"], row["receive_ts"]).write(row)
            self._add_flow_unlocked(row)
            self.trade_count += 1
            self.last_trade_at = row["receive_ts"]
            self.status = "live"
            self._note_health_message_unlocked(time.time())
            if row["large"]:
                self._large.appendleft(row)
            if row["alert"]:
                self._alerts.appendleft(row)
            self._write_latest_unlocked()
        return row

    def on_book(self, book, receipt_timestamp: float | None = None) -> dict | None:
        snap = normalize_book(book, receipt_timestamp, depth=self.depth)
        if snap is None:
            return None
        key = (snap["market"], snap["symbol"])
        with self._lock:
            self._books[key] = snap
            self.last_book_at = snap["receive_ts"]
            self.status = "live"
            self._note_health_message_unlocked(time.time())
        return snap

    def snapshot_books(self, now: float | None = None) -> list[dict]:
        """Emit at most one L2 snapshot per market/symbol per UTC second."""
        now = time.time() if now is None else float(now)
        sec = int(now)
        out = []
        with self._lock:
            for key, snap in list(self._books.items()):
                if self._last_snap_sec.get(key) == sec:
                    continue
                row = dict(snap)
                row["snapshot_ts"] = now
                row["cadence_s"] = 1
                if self.persist:
                    self._writer("book", snap["market"], snap["symbol"], now).write(row)
                self._last_snap_sec[key] = sec
                self.book_count += 1
                out.append(row)
            if out:
                self._write_latest_unlocked(force=True)
        return out

    def flush(self) -> None:
        with self._lock:
            for writer in self._writers.values():
                writer.flush()
            self._write_latest_unlocked(force=True)

    def close(self) -> None:
        with self._lock:
            for writer in self._writers.values():
                writer.close()
            self.status = "stopped"
            self._write_latest_unlocked(force=True)

    def latest_payload(self) -> dict:
        with self._lock:
            return self._latest_unlocked()

    def _latest_unlocked(self) -> dict:
        books = {}
        for (market, symbol), snap in self._books.items():
            books[f"{market}:{symbol}"] = {
                "symbol": symbol,
                "market": market,
                "mid": snap.get("mid"),
                "spread": snap.get("spread"),
                "bid_depth_usd": snap.get("bid_depth_usd"),
                "ask_depth_usd": snap.get("ask_depth_usd"),
                "imbalance": snap.get("imbalance"),
                "best_bid": snap.get("best_bid"),
                "best_ask": snap.get("best_ask"),
                "receive_ts": snap.get("receive_ts"),
                "depth": snap.get("depth"),
            }
        now = time.time()
        fresh_at = _fresh_stamp(self.last_trade_at, self.last_book_at) or now
        return {
            "ok": True,
            "source": SOURCE,
            "production_weight": PRODUCTION_WEIGHT,
            "status": self.status,
            "updated_at": now,
            "fresh_at": fresh_at,
            "trade_count": self.trade_count,
            "book_count": self.book_count,
            "last_trade_at": self.last_trade_at,
            "last_book_at": self.last_book_at,
            "last_error": self.last_error,
            **self.health_counters_unlocked(),
            "large_threshold": float(CRYPTO_MIN),
            "alert_threshold": float(CRYPTO_ALERT),
            "books": books,
            "large_trades": list(self._large),
            "alerts": list(self._alerts),
            "flow": flow_view(self._flow),
            "flow_day": self._flow_day or et_day(),
            "flow_tz": "America/New_York",
            "persist": self.persist,
        }

    def _write_latest_unlocked(self, *, force: bool = False) -> None:
        now = time.time()
        if not force and (now - float(self._last_latest_write or 0.0)) < LATEST_WRITE_INTERVAL_S:
            self._latest_dirty = True
            return
        try:
            payload = self._latest_unlocked()
            if self.persist:
                _atomic_json(self.day_dir() / "latest.json", payload)
            _atomic_json(self.data_dir / "latest.json", payload)
            _atomic_json(self.data_dir / "status.json", {
                "status": self.status,
                "updated_at": payload["updated_at"],
                "fresh_at": payload.get("fresh_at"),
                "last_trade_at": payload.get("last_trade_at"),
                "trade_count": self.trade_count,
                "book_count": self.book_count,
                "last_error": self.last_error,
                "source": SOURCE,
                "production_weight": PRODUCTION_WEIGHT,
                **self.health_counters_unlocked(),
            })
            self._last_latest_write = now
            self._latest_dirty = False
        except Exception as exc:  # noqa: BLE001
            # latest.json is a view of in-memory state; a failed write must not drop trades.
            self.last_error = f"{type(exc).__name__}: {exc}"
            log.warning("crypto latest write failed: %s", exc)


def _fresh_stamp(*values) -> float | None:
    stamps = []
    for value in values:
        try:
            if value is None or value == "":
                continue
            stamps.append(float(value))
        except (TypeError, ValueError):
            continue
    return max(stamps) if stamps else None


def _json_lock_for(path: Path) -> threading.Lock:
    key = str(Path(path).resolve())
    with _JSON_LOCKS_GUARD:
        lock = _JSON_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _JSON_LOCKS[key] = lock
        return lock


def _unique_tmp(path: Path) -> Path:
    return path.with_name(
        f"{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}.tmp"
    )


def _retryable_replace_error(exc: OSError) -> bool:
    if isinstance(exc, (PermissionError, FileNotFoundError)):
        return True
    winerror = getattr(exc, "winerror", None)
    if winerror in {2, 5, 32}:
        return True
    err = getattr(exc, "errno", None)
    return err in {2, 11, 13, 16}


@contextmanager
def _file_lock(path: Path):
    """Cross-process lock beside latest.json. Failure to lock still allows the write."""
    lock_path = Path(path).with_name(Path(path).name + ".lock")
    fh = None
    locked = False
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(lock_path, "a+b")
        if os.name == "nt":
            import msvcrt

            fh.seek(0, os.SEEK_END)
            if fh.tell() < 1:
                fh.write(b"0")
                fh.flush()
            fh.seek(0)
            for _ in range(ATOMIC_REPLACE_TRIES * 4):
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    locked = True
                    break
                except OSError:
                    time.sleep(ATOMIC_REPLACE_SLEEP)
            if not locked:
                msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
                locked = True
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            locked = True
    except Exception as exc:  # noqa: BLE001
        log.debug("crypto latest lock skipped for %s: %s", path, exc)
    try:
        yield
    finally:
        if fh is not None:
            if locked:
                try:
                    if os.name == "nt":
                        import msvcrt

                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except Exception:  # noqa: BLE001
                    pass
            try:
                fh.close()
            except Exception:  # noqa: BLE001
                pass


def _atomic_json(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    last_exc: OSError | None = None
    with _json_lock_for(path):
        with _file_lock(path):
            for attempt in range(1, ATOMIC_REPLACE_TRIES + 1):
                tmp = _unique_tmp(path)
                try:
                    tmp.write_text(blob, encoding="utf-8")
                    os.replace(tmp, path)
                    return
                except OSError as exc:
                    last_exc = exc
                    try:
                        tmp.unlink(missing_ok=True)
                    except OSError:
                        pass
                    if not _retryable_replace_error(exc):
                        break
                    if attempt >= ATOMIC_REPLACE_TRIES:
                        break
                    time.sleep(ATOMIC_REPLACE_SLEEP)
    log.warning("skip atomic json write %s after %s tries: %s", path, ATOMIC_REPLACE_TRIES, last_exc)


def empty_crypto_payload() -> dict:
    return {
        "ok": False,
        "source": SOURCE,
        "production_weight": PRODUCTION_WEIGHT,
        "status": "missing",
        "updated_at": None,
        "trade_count": 0,
        "book_count": 0,
        "books": {},
        "large_trades": [],
        "alerts": [],
        "large_threshold": float(CRYPTO_MIN),
        "alert_threshold": float(CRYPTO_ALERT),
    }


def read_latest_payload(root: Path | str | None = None, data_dir: Path | str | None = None) -> dict:
    folder = Path(data_dir) if data_dir is not None else default_crypto_dir(root)
    path = folder / "latest.json"
    last_error = None
    for attempt in range(1, READ_LATEST_TRIES + 1):
        if not path.is_file():
            if attempt >= READ_LATEST_TRIES:
                return empty_crypto_payload()
            time.sleep(READ_LATEST_SLEEP)
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt >= READ_LATEST_TRIES:
                return empty_crypto_payload() | {"status": "unreadable"}
            time.sleep(READ_LATEST_SLEEP)
            continue
        if not isinstance(payload, dict):
            return empty_crypto_payload()
        payload.setdefault("source", SOURCE)
        payload.setdefault("production_weight", PRODUCTION_WEIGHT)
        payload.setdefault("large_trades", [])
        payload.setdefault("alerts", [])
        payload.setdefault("books", {})
        fresh = _fresh_stamp(payload.get("last_trade_at"), payload.get("last_book_at"),
                             payload.get("fresh_at"), payload.get("updated_at"))
        if fresh is not None:
            payload["fresh_at"] = fresh
        return payload
    if last_error is not None:
        return empty_crypto_payload() | {"status": "unreadable"}
    return empty_crypto_payload()


def pid_path(root: Path | str | None = None, data_dir: Path | str | None = None) -> Path:
    folder = Path(data_dir) if data_dir is not None else default_crypto_dir(root)
    return folder / "recorder.pid"


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    except Exception:  # noqa: BLE001
        return False
    return True


def iter_process_cmdlines():
    """Yield process command lines. Used to detect an already-running crypto recorder."""
    if os.name == "nt":
        try:
            import subprocess

            raw = subprocess.check_output(  # noqa: S603
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | Select-Object -ExpandProperty CommandLine",
                ],
                timeout=5,
                stderr=subprocess.DEVNULL,
            )
        except Exception:  # noqa: BLE001
            return
        text = raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
        for line in text.splitlines():
            line = line.strip()
            if line:
                yield line
        return
    proc = Path("/proc")
    if not proc.is_dir():
        return
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmd = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if cmd.strip():
            yield cmd


def crypto_recorder_cmdline_running() -> bool:
    """True when any process command line contains crypto_recorder.py."""
    try:
        for cmd in iter_process_cmdlines():
            if "crypto_recorder.py" in cmd:
                return True
    except Exception:  # noqa: BLE001
        return False
    return False


def crypto_recorder_python() -> str:
    """Prefer the dedicated crypto-venv; window-venv has no cryptofeed."""
    candidates = []
    env_py = os.environ.get("CRYPTO_RECORDER_PYTHON", "").strip()
    if env_py:
        candidates.append(Path(env_py))
    home_sqrc = Path.home() / "sqrc" / "crypto-venv"
    if os.name == "nt":
        candidates.append(Path(r"C:\Users\uscre\sqrc\crypto-venv\Scripts\python.exe"))
        candidates.append(home_sqrc / "Scripts" / "python.exe")
    else:
        candidates.append(home_sqrc / "bin" / "python")
        candidates.append(Path(r"C:\Users\uscre\sqrc\crypto-venv\bin\python"))
    for path in candidates:
        try:
            if path.is_file():
                return str(path)
        except OSError:
            continue
    return sys.executable


def recorder_running(root: Path | str | None = None, data_dir: Path | str | None = None) -> bool:
    path = pid_path(root, data_dir)
    if path.is_file():
        try:
            pid = int(path.read_text(encoding="utf-8").strip())
        except (TypeError, ValueError):
            pid = 0
        if _pid_alive(pid):
            return True
    return crypto_recorder_cmdline_running()
