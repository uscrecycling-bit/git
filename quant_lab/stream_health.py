"""Cheap in-memory Alpaca/crypto feed health for SQRC看盘 (port 8765).

Counters are updated on the ingest path with a 60-slot ring (one slot per
second). Snapshot reads do not scan files or rebuild /data. Observation only;
PRODUCTION_WEIGHT stays 0.0.
"""
from __future__ import annotations

import re
import threading
import time
from collections import deque
from datetime import datetime
from zoneinfo import ZoneInfo

from quant_lab.live_nbbo import QUOTE_POLL_BUDGET, QUOTE_WS_BUDGET

PRODUCTION_WEIGHT = 0.0
SCHEMA = "sqrc-stream-health-v1"
WINDOW_S = 60
RECONNECT_KEEP = 64
ET = ZoneInfo("America/New_York")

STREAM_OPRA_TRADES = "opra_trades"
STREAM_OPRA_QUOTES = "opra_quotes"
STREAM_SIP_EQUITY = "sip_equity"
STREAM_CRYPTO = "crypto"

GUARD_STREAM = {
    "期权": STREAM_OPRA_TRADES,
    "报价": STREAM_OPRA_QUOTES,
    "链上报价": STREAM_OPRA_QUOTES,
    "暗池": STREAM_SIP_EQUITY,
    "暗池补数": STREAM_SIP_EQUITY,
    "大盘": STREAM_SIP_EQUITY,
}

# During the matching live session, a silent loop is treated as disconnected
# even when no exception was raised (hung REST / dropped websocket).
STALE_LIVE_MS = {
    STREAM_OPRA_TRADES: 20_000,
    STREAM_OPRA_QUOTES: 15_000,
    STREAM_SIP_EQUITY: 20_000,
    STREAM_CRYPTO: 15_000,
}
STALE_IDLE_MS = 90_000

_URL = re.compile(r"https?://\S+", re.I)
_SECRET = re.compile(
    r"(?i)\b(?:api[_-]?key(?:[_-]?id)?|secret(?:[_-]?key)?|token|authorization|bearer|"
    r"apca[_-]?api(?:[_-]?(?:key|secret)(?:[_-]?id|[_-]?key)?)?)\b\s*[=:]\s*\S+"
)
_LONG_HEX = re.compile(r"\b[A-Fa-f0-9]{24,}\b")


def sanitize_error(text, limit: int = 160) -> str:
    """Drop URLs, credential-looking tokens, and long hex secrets."""
    raw = str(text or "").strip()
    if not raw:
        return ""
    raw = _URL.sub("[url]", raw)
    raw = _SECRET.sub("[redacted]", raw)
    raw = _LONG_HEX.sub("[redacted]", raw)
    return raw[:limit]


def _et_day(now: float | None = None) -> str:
    ts = time.time() if now is None else float(now)
    return datetime.fromtimestamp(ts, ET).date().isoformat()


class StreamMeter:
    """One feed: O(1) updates, fixed 60-second ring, bounded reconnect log."""

    def __init__(self, name: str, *, transport: str, feed: str, kind: str, budget: int | None = None):
        self.name = name
        self.transport = transport
        self.feed = feed
        self.kind = kind
        self.budget = budget
        self._lock = threading.Lock()
        self.connected = False
        self.last_message_ns = 0
        self.last_poll_ns = 0
        self.last_error = ""
        self.subscribed = 0
        self.poll_budget: int | None = None
        self._buckets = [0] * WINDOW_S
        self._bucket_sec = 0
        self._reconnects_today = 0
        self._reconnect_day = ""
        self._reconnect_at: deque[float] = deque(maxlen=RECONNECT_KEEP)
        self._down = False
        self._ever_ok = False
        self._ws_managed = False

    def _roll_unlocked(self, now_sec: int) -> None:
        if self._bucket_sec == 0:
            self._bucket_sec = now_sec
            return
        delta = now_sec - self._bucket_sec
        if delta <= 0:
            return
        if delta >= WINDOW_S:
            self._buckets = [0] * WINDOW_S
        else:
            for step in range(1, delta + 1):
                self._buckets[(self._bucket_sec + step) % WINDOW_S] = 0
        self._bucket_sec = now_sec

    def _roll_day_unlocked(self, now: float) -> None:
        day = _et_day(now)
        if day != self._reconnect_day:
            self._reconnect_day = day
            self._reconnects_today = 0

    def note_messages(self, n: int, now_ns: int | None = None) -> None:
        count = int(n or 0)
        if count <= 0:
            return
        stamp = time.time_ns() if now_ns is None else int(now_ns)
        now_sec = stamp // 1_000_000_000
        with self._lock:
            self._roll_unlocked(now_sec)
            self._buckets[now_sec % WINDOW_S] += count
            if stamp > self.last_message_ns:
                self.last_message_ns = stamp

    def note_ok(self, now_ns: int | None = None, *, source: str | None = None) -> None:
        stamp = time.time_ns() if now_ns is None else int(now_ns)
        now = stamp / 1_000_000_000
        now_sec = stamp // 1_000_000_000
        with self._lock:
            self._roll_day_unlocked(now)
            self._roll_unlocked(now_sec)
            if source == "ws":
                self._ws_managed = True
                self.transport = "websocket"
            elif self._ws_managed and source == "rest":
                # When WebSocket owns this stream, REST poll ticks must NOT flip `_down`
                # or falsely increment reconnect counts while WS is down or recovering.
                self.last_poll_ns = stamp
                if stamp > self.last_message_ns:
                    self.last_message_ns = stamp
                return
            if self._down and self._ever_ok:
                self._reconnects_today += 1
                self._reconnect_at.append(now)
            self._down = False
            self._ever_ok = True
            self.connected = True
            self.last_error = ""
            self.last_poll_ns = stamp
            if stamp > self.last_message_ns:
                self.last_message_ns = stamp

    def note_error(self, text, now_ns: int | None = None, *, source: str | None = None) -> None:
        stamp = time.time_ns() if now_ns is None else int(now_ns)
        with self._lock:
            self._roll_day_unlocked(stamp / 1_000_000_000)
            if source == "ws":
                self._ws_managed = True
            elif self._ws_managed and source == "rest":
                # Do not let a REST poll error override live WebSocket connection state.
                return
            self.connected = False
            self._down = True
            self.last_error = sanitize_error(text)

    def note_warning(self, text, now_ns: int | None = None) -> None:
        """Record a non-disconnect error message without marking disconnected or bumping reconnects."""
        stamp = time.time_ns() if now_ns is None else int(now_ns)
        with self._lock:
            self._roll_day_unlocked(stamp / 1_000_000_000)
            self.last_error = sanitize_error(text)

    def set_subscribed(self, n: int, *, budget: int | None = None, poll_budget: int | None = None) -> None:
        with self._lock:
            self.subscribed = max(0, int(n or 0))
            if budget is not None:
                self.budget = int(budget)
            if poll_budget is not None:
                self.poll_budget = int(poll_budget)

    def snapshot(self, *, now_ns: int | None = None, live: bool = False, present: bool = True) -> dict:
        stamp = time.time_ns() if now_ns is None else int(now_ns)
        now = stamp / 1_000_000_000
        now_sec = stamp // 1_000_000_000
        with self._lock:
            self._roll_day_unlocked(now)
            self._roll_unlocked(now_sec)
            messages = int(sum(self._buckets))
            last_ns = int(self.last_message_ns or 0)
            age_ms = None if last_ns <= 0 else max(0, int((stamp - last_ns) / 1_000_000))
            stale_ms = STALE_LIVE_MS.get(self.name, 20_000) if live else STALE_IDLE_MS
            connected = bool(self.connected and present and (age_ms is None or age_ms <= stale_ms))
            if last_ns <= 0:
                connected = False
            cutoff = now - 600.0
            reconnects_10m = sum(1 for ts in self._reconnect_at if ts >= cutoff)
            budget = self.budget
            subscribed = int(self.subscribed)
            at_budget = bool(budget is not None and subscribed >= int(budget))
            return {
                "name": self.name,
                "feed": self.feed,
                "kind": self.kind,
                "transport": self.transport,
                "present": bool(present),
                "connected": connected,
                "last_message_ts": None if last_ns <= 0 else int(last_ns // 1_000_000),
                "last_message_ts_ns": None if last_ns <= 0 else last_ns,
                "age_ms": age_ms,
                "messages_60s": messages,
                "reconnects_today": int(self._reconnects_today),
                "reconnects_10m": int(reconnects_10m),
                "last_error": self.last_error,
                "subscribed": subscribed,
                "budget": budget,
                "poll_budget": self.poll_budget,
                "at_budget": at_budget,
            }


class StreamHealth:
    """Process-local registry used by Tape and the 8765 HTTP handler."""

    def __init__(self) -> None:
        self.streams = {
            STREAM_OPRA_TRADES: StreamMeter(
                STREAM_OPRA_TRADES, transport="rest", feed="opra", kind="option_trades",
            ),
            STREAM_OPRA_QUOTES: StreamMeter(
                STREAM_OPRA_QUOTES, transport="rest", feed="opra", kind="option_quotes",
                budget=QUOTE_WS_BUDGET,
            ),
            STREAM_SIP_EQUITY: StreamMeter(
                STREAM_SIP_EQUITY, transport="rest", feed="sip", kind="equity_dark_pool",
            ),
            STREAM_CRYPTO: StreamMeter(
                STREAM_CRYPTO, transport="websocket", feed="binance", kind="crypto",
            ),
        }
        self.streams[STREAM_OPRA_QUOTES].poll_budget = QUOTE_POLL_BUDGET

    def meter(self, name: str) -> StreamMeter:
        return self.streams[name]

    def note_messages(self, name: str, n: int, now_ns: int | None = None) -> None:
        meter = self.streams.get(name)
        if meter is not None:
            meter.note_messages(n, now_ns)

    def note_ok(self, name: str, now_ns: int | None = None, *, source: str | None = None) -> None:
        meter = self.streams.get(name)
        if meter is not None:
            meter.note_ok(now_ns, source=source)

    def note_error(self, name: str, text, now_ns: int | None = None, *, source: str | None = None) -> None:
        meter = self.streams.get(name)
        if meter is not None:
            meter.note_error(text, now_ns, source=source)

    def note_warning(self, name: str, text, now_ns: int | None = None) -> None:
        meter = self.streams.get(name)
        if meter is not None:
            meter.note_warning(text, now_ns)

    def note_guard(self, guard_name: str, *, ok: bool, error: str = "") -> None:
        stream = GUARD_STREAM.get(guard_name)
        if not stream:
            return
        if ok:
            self.note_ok(stream, source="rest")
        else:
            self.note_error(stream, error, source="rest")

    def set_subscribed(self, name: str, n: int, *, budget: int | None = None, poll_budget: int | None = None) -> None:
        meter = self.streams.get(name)
        if meter is not None:
            meter.set_subscribed(n, budget=budget, poll_budget=poll_budget)

    def snapshot(self, *, option_live: bool = False, equity_live: bool = False, crypto: dict | None = None) -> dict:
        now_ns = time.time_ns()
        now_et = datetime.fromtimestamp(now_ns / 1_000_000_000, ET)
        crypto_row = crypto_stream_snapshot(crypto, now_ns=now_ns)
        streams = {
            STREAM_OPRA_TRADES: self.streams[STREAM_OPRA_TRADES].snapshot(now_ns=now_ns, live=option_live),
            STREAM_OPRA_QUOTES: self.streams[STREAM_OPRA_QUOTES].snapshot(now_ns=now_ns, live=option_live),
            STREAM_SIP_EQUITY: self.streams[STREAM_SIP_EQUITY].snapshot(now_ns=now_ns, live=equity_live),
            STREAM_CRYPTO: crypto_row,
        }
        return {
            "ok": True,
            "schema": SCHEMA,
            "production_weight": PRODUCTION_WEIGHT,
            "now_ts": int(now_ns // 1_000_000),
            "now_et": now_et.isoformat(timespec="seconds"),
            "option_live": bool(option_live),
            "equity_live": bool(equity_live),
            "quote_ws_budget": QUOTE_WS_BUDGET,
            "quote_poll_budget": QUOTE_POLL_BUDGET,
            "streams": streams,
        }


def crypto_stream_snapshot(payload: dict | None, *, now_ns: int | None = None) -> dict:
    """Build the crypto row from the recorder's latest.json. One small file read."""
    stamp = time.time_ns() if now_ns is None else int(now_ns)
    data = payload if isinstance(payload, dict) else {}
    status = str(data.get("status") or "missing")
    present = status not in {"missing", "unreadable"}
    last_ts = None
    for value in (data.get("last_trade_at"), data.get("last_book_at"), data.get("updated_at")):
        try:
            if value is not None:
                last_ts = float(value)
                break
        except (TypeError, ValueError):
            continue
    last_ns = int(last_ts * 1_000_000_000) if last_ts else 0
    age_ms = None if last_ns <= 0 else max(0, int((stamp - last_ns) / 1_000_000))
    live = status == "live"
    connected = bool(present and live and age_ms is not None and age_ms <= STALE_LIVE_MS[STREAM_CRYPTO])
    try:
        messages_n = int(data["messages_60s"]) if data.get("messages_60s") is not None else 0
    except (TypeError, ValueError):
        messages_n = 0
    try:
        reconnects_n = int(data.get("reconnects_today") or 0)
    except (TypeError, ValueError):
        reconnects_n = 0
    try:
        reconnects_10m = int(data.get("reconnects_10m") or 0)
    except (TypeError, ValueError):
        reconnects_10m = 0
    books = data.get("books") if isinstance(data.get("books"), dict) else {}
    subscribed = len(books) if books else (2 if present else 0)
    err = ""
    if not live:
        err = sanitize_error(data.get("last_error") or ("" if status in {"missing", "starting", "stopped"} else status))
    return {
        "name": STREAM_CRYPTO,
        "feed": "binance",
        "kind": "crypto",
        "transport": "websocket",
        "present": bool(present),
        "connected": connected,
        "last_message_ts": None if last_ns <= 0 else int(last_ns // 1_000_000),
        "last_message_ts_ns": None if last_ns <= 0 else last_ns,
        "age_ms": age_ms,
        "messages_60s": max(0, messages_n),
        "reconnects_today": max(0, reconnects_n),
        "reconnects_10m": max(0, reconnects_10m),
        "last_error": err,
        "subscribed": subscribed,
        "budget": None,
        "poll_budget": None,
        "at_budget": False,
        "status": status,
        "source": data.get("source") or "binance",
    }


def empty_payload() -> dict:
    return StreamHealth().snapshot()
