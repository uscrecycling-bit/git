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


STREAM_LABELS = {
    STREAM_OPRA_TRADES: "期权成交",
    STREAM_OPRA_QUOTES: "盘口",
    STREAM_SIP_EQUITY: "暗池",
    STREAM_CRYPTO: "加密",
}
STREAM_ORDER = (STREAM_OPRA_TRADES, STREAM_OPRA_QUOTES, STREAM_SIP_EQUITY, STREAM_CRYPTO)

# #415 / #419 add processing latency and backlog. Until those keys exist, show 未知.
# #419 writes processing_lag_s and backlog_count on the health snapshot.
LATENCY_S_KEYS = (
    "latency_s", "latency_seconds", "process_latency_s", "processing_latency_s",
    "processing_lag_s", "data_latency_s", "lag_s",
)
LATENCY_MS_KEYS = ("latency_ms", "process_latency_ms", "processing_latency_ms", "data_latency_ms")
BACKLOG_KEYS = ("backlog", "backlog_n", "backlog_count", "pending_n", "queue_n")

# 406/407 含义见 quant_lab.opra_live_stream._reason。这些规则必须放在 ConnectionError 前面。
OPRA_ERROR_ZH = {
    "400": "期权请求格式不对",
    "401": "期权连接没有登录",
    "402": "期权登录失败",
    "403": "期权连接已经登录",
    "404": "期权登录超时",
    "405": "期权订阅数量超限",
    "406": "期权连接被别的程序占用",
    "407": "期权连接收得太慢",
    "409": "期权订阅权限不够",
    "410": "期权订阅请求无效",
    "500": "期权服务器出错",
}
_OPRA_ERROR = re.compile(r"opra_error_(\d+)", re.I)

_ERROR_RULES = (
    (re.compile(r"opra_handshake", re.I), "期权连接握手失败"),
    (re.compile(r"connection refused|errno\s*111|10061|ConnectionRefusedError", re.I), "服务器拒绝连接"),
    (re.compile(r"timed?\s*out|timeout|TimeoutError|ConnectTimeout|ReaderTimeout", re.I), "连接超时"),
    (re.compile(r"HTTP\s*401|unauthorized", re.I), "没有权限"),
    (re.compile(r"HTTP\s*403|forbidden", re.I), "访问被拒绝"),
    (re.compile(r"HTTP\s*429", re.I), "请求太频繁"),
    (re.compile(r"HTTP\s*404", re.I), "找不到接口"),
    (re.compile(r"HTTP\s*5\d\d", re.I), "服务器出错"),
    (re.compile(r"reader_backlog", re.I), "收包积压超限"),
    (re.compile(r"reader_exited", re.I), "收数据进程退出"),
    (re.compile(r"geo_blocked", re.I), "地区限制"),
    (re.compile(r"\bmissing\b", re.I), "还没启动"),
    (re.compile(r"unreadable", re.I), "状态文件读不到"),
    (re.compile(r"\bstopped\b", re.I), "已停止"),
    (re.compile(r"\bstale\b", re.I), "数据过期"),
    (re.compile(r"no_data", re.I), "没有新数据"),
    (re.compile(r"ConnectionError|ConnectError", re.I), "连接失败"),
    (re.compile(r"name or service not known|getaddrinfo|nodename", re.I), "找不到服务器"),
    (re.compile(r"network is unreachable|errno\s*101", re.I), "网络不通"),
)

PAGE_WARN_S = 10.0
PAGE_DOWN_S = 30.0
PAGE_STOP_S = 15.0  # 出错清单：画面停住 15 秒内检出，灯立刻变红
LATENCY_WARN_S = 3.0
OPTION_STREAMS = {STREAM_OPRA_TRADES, STREAM_OPRA_QUOTES}
_prev_backlog: dict[str, int] = {}
_prev_page_age: float | None = None


def _as_float(value):
    if value is None or value is False:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:  # NaN
        return None
    return number


def _first_number(row: dict | None, keys: tuple[str, ...]):
    if not isinstance(row, dict):
        return None
    for key in keys:
        if key not in row:
            continue
        number = _as_float(row.get(key))
        if number is not None:
            return number
    return None


def pick_latency_s(payload: dict | None, stream: dict | None = None, *, allow_top_level: bool = False) -> float | None:
    """Read #415 latency fields only. Never invent a value from age_ms.

    Top-level numbers belong to the OPRA path. Dark pool and crypto read only
    their own stream row.
    """
    rows = (stream, payload) if allow_top_level else (stream,)
    for row in rows:
        seconds = _first_number(row, LATENCY_S_KEYS)
        if seconds is not None:
            return max(0.0, seconds)
        millis = _first_number(row, LATENCY_MS_KEYS)
        if millis is not None:
            return max(0.0, millis / 1000.0)
    return None


def pick_backlog(payload: dict | None, stream: dict | None = None, *, allow_top_level: bool = False) -> int | None:
    """Read #415 backlog fields only. Never invent a value from message counts."""
    rows = (stream, payload) if allow_top_level else (stream,)
    for row in rows:
        number = _first_number(row, BACKLOG_KEYS)
        if number is not None:
            return max(0, int(number))
    return None


def reset_backlog_watch() -> None:
    _prev_backlog.clear()


def reset_page_age_watch() -> None:
    global _prev_page_age
    _prev_page_age = None


def page_age_grew(age: float | None) -> bool:
    """True when page_age_s is known and higher than the previous reading."""
    global _prev_page_age
    if age is None:
        _prev_page_age = None
        return False
    prev = _prev_page_age
    _prev_page_age = float(age)
    return prev is not None and float(age) > float(prev)


def backlog_is_rising(name: str, backlog: int | None) -> bool:
    """True only when this stream's backlog is known and higher than last reading."""
    if backlog is None:
        _prev_backlog.pop(name, None)
        return False
    prev = _prev_backlog.get(name)
    _prev_backlog[name] = int(backlog)
    return prev is not None and int(backlog) > int(prev)


def format_latency_zh(seconds: float | None) -> str:
    if seconds is None:
        return "延迟 未知"
    if seconds < 1.0:
        return f"延迟 {int(round(seconds * 1000))} 毫秒"
    text = f"{seconds:.1f}".rstrip("0").rstrip(".")
    return f"延迟 {text} 秒"


def format_backlog_zh(count: int | None) -> str:
    if count is None:
        return "积压 未知"
    return f"积压 {count:,} 条"


def translate_error_zh(text) -> str:
    raw = sanitize_error(text)
    if not raw:
        return ""
    opra = _OPRA_ERROR.search(raw)
    if opra:
        code = opra.group(1)
        return OPRA_ERROR_ZH.get(code, f"期权连接出错（代码 {code}）")
    for pattern, word in _ERROR_RULES:
        if pattern.search(raw):
            return word
    return raw


def _coverage_pct(payload: dict, stream: dict) -> float | None:
    for row in (stream, payload):
        if not isinstance(row, dict):
            continue
        for key in ("coverage", "coverage_total_pct", "option_quote_coverage", "live_quote_coverage_pct"):
            number = _as_float(row.get(key))
            if number is not None:
                return number
    return None


def disconnect_reason_zh(name: str, stream: dict | None, payload: dict | None = None) -> str:
    """Plain Chinese reason for a stream that is not connected."""
    label = STREAM_LABELS.get(name, name)
    row = stream if isinstance(stream, dict) else {}
    err = translate_error_zh(row.get("last_error"))
    if err:
        return f"{label}断线：{err}"
    if row.get("present") is False:
        return f"{label}断线：还没启动"
    age_ms = _as_float(row.get("age_ms"))
    live = False
    if isinstance(payload, dict):
        if name in {STREAM_OPRA_TRADES, STREAM_OPRA_QUOTES}:
            live = bool(payload.get("option_live"))
        elif name == STREAM_SIP_EQUITY:
            live = bool(payload.get("equity_live"))
        elif name == STREAM_CRYPTO:
            live = str(row.get("status") or "") == "live"
    if age_ms is None:
        return f"{label}断线：还没收到数据"
    stale_ms = STALE_LIVE_MS.get(name, 20_000) if live else STALE_IDLE_MS
    if age_ms > stale_ms:
        seconds = max(1, int(round(age_ms / 1000.0)))
        return f"{label}断线：超过 {seconds} 秒没有新数据"
    return f"{label}断线：连接已断开"


def _page_lag_s(payload: dict) -> float | None:
    if "page_age_s" in payload:
        return _as_float(payload.get("page_age_s"))
    return _as_float(payload.get("page_lag_s"))


def _page_live(payload: dict) -> bool:
    return bool(payload.get("option_live") or payload.get("equity_live") or payload.get("live"))


def page_age_text(payload: dict) -> str:
    if "page_age_s" not in payload or _as_float(payload.get("page_age_s")) is None:
        return "画面 未知"
    age = _as_float(payload.get("page_age_s"))
    return f"画面 {age:.1f} 秒前"


def page_error_text(payload: dict) -> str:
    if "page_error" not in payload or payload.get("page_error") is None:
        return "画面错误 未知"
    err = str(payload.get("page_error") or "").strip()
    return f"画面错误 {err}" if err else "画面正常"


def bad_orders_text(payload: dict) -> str:
    if "bad_orders" not in payload or payload.get("bad_orders") is None:
        return "坏单 未知"
    try:
        count = int(payload.get("bad_orders"))
    except (TypeError, ValueError):
        return "坏单 未知"
    return f"坏单 {count}"


def page_stall_text(payload: dict, *, grew: bool = False) -> str:
    """Page stop uses #425 page_age_s / page_error. Missing fields stay 未知."""
    if "page_error" in payload and payload.get("page_error"):
        err = str(payload.get("page_error")).strip()
        if err:
            return f"画面停了：{err}"
    age = _as_float(payload.get("page_age_s")) if "page_age_s" in payload else None
    if age is not None:
        if age >= PAGE_STOP_S or (grew and age > PAGE_WARN_S):
            return f"画面停了 {int(round(age))} 秒"
        return ""
    lag = _as_float(payload.get("page_lag_s"))
    if lag is None or not _page_live(payload):
        return ""
    if lag > PAGE_WARN_S:
        return f"画面停了 {int(round(lag))} 秒"
    return ""


def _light_level(
    connected: bool,
    latency_s: float | None,
    backlog_rising: bool,
    stream: dict,
    payload: dict,
) -> str:
    if not connected:
        return "down"
    if page_stall_text(payload, grew=bool(payload.get("_page_age_grew"))):
        return "down"
    lag = _page_lag_s(payload)
    if lag is not None and "page_age_s" not in payload and _page_live(payload) and lag > PAGE_DOWN_S:
        return "down"
    if latency_s is not None and latency_s > LATENCY_WARN_S:
        return "warn"
    if backlog_rising:
        return "warn"
    if stream.get("name") == STREAM_OPRA_QUOTES and payload.get("coverage_alert"):
        return "warn"
    if lag is not None and _page_live(payload) and lag > PAGE_WARN_S:
        return "warn"
    if latency_s is None:
        return "unk"
    return "ok"


def _summary_text(worst: str, lights: list[dict], payload: dict) -> str:
    stall = page_stall_text(payload, grew=bool(payload.get("_page_age_grew")))
    if stall:
        return stall
    downs = [row for row in lights if row.get("level") == "down"]
    if downs:
        return downs[0]["link_text"]
    latency = None
    for row in lights:
        if row.get("name") in OPTION_STREAMS and row.get("latency_s") is not None:
            latency = row["latency_s"] if latency is None else max(latency, row["latency_s"])
    if worst == "warn":
        if latency is not None and latency > LATENCY_WARN_S:
            text = f"{latency:.1f}".rstrip("0").rstrip(".")
            return f"慢 {text} 秒"
        if payload.get("coverage_alert"):
            return "盘口覆盖不足"
        return "注意"
    if worst == "unk" or latency is None:
        return "延迟未知"
    text = f"{latency:.1f}".rstrip("0").rstrip(".")
    return f"正常，慢 {text} 秒"


def build_status_lights(payload: dict | None) -> dict:
    """Map a cached /api/stream_health snapshot onto four Chinese status lights.

    Latency and backlog stay 未知 unless #415 fields are present. This function
    only reads the snapshot; it does not touch ingest or large-order paths.
    """
    data = dict(payload) if isinstance(payload, dict) else {}
    streams = data.get("streams") if isinstance(data.get("streams"), dict) else {}
    age_now = _as_float(data.get("page_age_s")) if "page_age_s" in data else None
    data["_page_age_grew"] = page_age_grew(age_now)
    lights = []
    for name in STREAM_ORDER:
        row = streams.get(name) if isinstance(streams.get(name), dict) else {}
        connected = bool(row.get("connected"))
        top_ok = name in OPTION_STREAMS
        latency_s = pick_latency_s(data, row, allow_top_level=top_ok)
        backlog = pick_backlog(data, row, allow_top_level=top_ok)
        rising = backlog_is_rising(name, backlog)
        latency_text = format_latency_zh(latency_s)
        backlog_text = format_backlog_zh(backlog)
        if connected:
            link_text = "已连接"
            age_ms = _as_float(row.get("age_ms"))
            if age_ms is not None:
                link_text = f"已连接 · {int(age_ms)} 毫秒前"
            reconnects = row.get("reconnects_10m")
            try:
                n_re = int(reconnects or 0)
            except (TypeError, ValueError):
                n_re = 0
            if n_re > 0:
                link_text += f" · 10分钟重连 {n_re} 次"
            messages = row.get("messages_60s")
            try:
                n_msg = int(messages or 0)
            except (TypeError, ValueError):
                n_msg = 0
            if n_msg > 0:
                link_text += f" · 60秒 {n_msg:,} 条"
            if name == STREAM_OPRA_QUOTES:
                coverage = _coverage_pct(data, row)
                if coverage is not None:
                    link_text += f" · 覆盖 {coverage:.1f}%"
        else:
            link_text = disconnect_reason_zh(name, row, data)
        stall = page_stall_text(data, grew=bool(data.get("_page_age_grew")))
        if stall:
            link_text = f"{link_text} · {stall}"
        level = _light_level(connected, latency_s, rising, row | {"name": name}, data)
        lights.append({
            "name": name,
            "label": STREAM_LABELS[name],
            "level": level,
            "connected": connected,
            "latency_s": latency_s,
            "backlog": backlog,
            "latency_text": latency_text,
            "backlog_text": backlog_text,
            "link_text": link_text,
            "reason": f"{STREAM_LABELS[name]} · {latency_text} · {backlog_text} · {link_text}",
        })
    worst = "ok"
    order = {"ok": 0, "unk": 1, "warn": 2, "down": 3}
    for light in lights:
        # 总灯只看期权成交、盘口的延迟和画面；暗池、加密只在断线或过期时拉低总灯。
        if light["name"] in OPTION_STREAMS:
            if order.get(light["level"], 0) > order.get(worst, 0):
                worst = light["level"]
        elif light["level"] == "down" and order.get(worst, 0) < order["down"]:
            worst = "down"
    stall = page_stall_text(data, grew=bool(data.get("_page_age_grew")))
    lag = _page_lag_s(data)
    if stall:
        worst = "down"
    elif lag is not None and "page_age_s" not in data and _page_live(data):
        if lag > PAGE_DOWN_S:
            worst = "down"
        elif lag > PAGE_WARN_S and order.get(worst, 0) < order["warn"]:
            worst = "warn"
    page_now = str(data.get("page_now") or "")
    latest_large = str(data.get("latest_large_time") or "")
    summary = _summary_text(worst, lights, data)
    return {
        "ok": True,
        "production_weight": PRODUCTION_WEIGHT,
        "worst": worst,
        "summary": summary,
        "alert": stall,
        "page_now": page_now,
        "latest_large_time": latest_large,
        "page_lag_s": lag,
        "page_age_s": age_now,
        "page_age_text": page_age_text(data),
        "page_error_text": page_error_text(data),
        "bad_orders_text": bad_orders_text(data),
        "lights": lights,
    }


def empty_payload() -> dict:
    payload = StreamHealth().snapshot()
    payload["lights"] = build_status_lights(payload)
    return payload
