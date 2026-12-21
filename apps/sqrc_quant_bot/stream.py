"""Alpaca WebSocket data state and explicitly provisional tick-rule flow monitor."""
from __future__ import annotations

import json
import math
import os
import queue
import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from typing import Callable

from quant_lab.alpaca_data import SKIP_CONDITIONS
from .data import is_regular_session, session_hours

FEEDS = {
    "sip": "v2/sip", "iex": "v2/iex", "delayed_sip": "v2/delayed_sip",
    "boats": "v1beta1/boats", "overnight": "v1beta1/overnight",
}
ET = ZoneInfo("America/New_York")


def parse_time(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


@dataclass
class FeedStatus:
    feed: str
    state: str = "not_started"
    authenticated: bool = False
    subscription_acknowledged: bool = False
    subscribed_symbols: set[str] = field(default_factory=set)
    last_event_at: str | None = None
    last_received_at: str | None = None
    message: str = ""
    reconnects: int = 0
    gap_status: str = "none"
    baseline_established: bool = False
    baseline_symbols: set[str] = field(default_factory=set)
    gap_unverified_symbols: set[str] = field(default_factory=set)


@dataclass
class FlowAccumulator:
    """One-session tick-rule estimate. It is not institutional flow or a validated factor."""
    session_date: str = ""
    turnover: float = 0.0
    tick_net: float = 0.0
    large_order_net: float = 0.0
    off_exchange_turnover: float = 0.0
    close_auction_turnover: float = 0.0
    trade_count: int = 0
    eligible_trade_count: int = 0
    previous_price: float | None = None
    previous_side: int = 0
    last_timestamp: str | None = None
    last_feed: str | None = None
    last_received_at: str | None = None
    coverage_start: str | None = None
    incomplete_reason: str | None = None
    out_of_order_count: int = 0
    _seen_ids: set[str] = field(default_factory=set, repr=False)
    _id_order: deque[str] = field(default_factory=deque, repr=False)
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    def add(self, trade: dict) -> dict:
        try:
            price = float(trade.get("p", 0))
            size = float(trade.get("s", 0))
        except (TypeError, ValueError):
            return self.snapshot()
        if not math.isfinite(price) or not math.isfinite(size) or price <= 0 or size <= 0:
            return self.snapshot()
        stamp = str(trade.get("t", ""))
        event_time = parse_time(stamp)
        if event_time is None:
            return self.snapshot()
        session = event_time.astimezone(ET).date().isoformat()
        event_id = str(trade.get("i", ""))
        conditions = set(trade.get("c", []) or [])
        exchange = str(trade.get("x", ""))
        dollars = price * size
        with self._lock:
            previous = parse_time(self.last_timestamp) if self.last_timestamp else None
            if previous is not None and event_time < previous:
                self.out_of_order_count += 1
                return self.snapshot()
            if self.session_date and session < self.session_date:
                self.out_of_order_count += 1
                return self.snapshot()
            if session and self.session_date and session != self.session_date:
                self._reset_session(session)
            elif not self.session_date:
                self.session_date = session
            if event_id and event_id in self._seen_ids:
                return self.snapshot()
            if event_id:
                self._remember(event_id)
            self.turnover += dollars
            self.trade_count += 1
            self.last_timestamp = stamp
            self.last_feed = str(trade.get("_feed", "unknown"))
            self.last_received_at = str(trade.get("_received_at", "")) or None
            local = event_time.astimezone(ET)
            hours = session_hours(local.date())
            is_close_auction = bool(hours and local.replace(second=0, microsecond=0) == hours[1].replace(second=0, microsecond=0))
            is_regular_session = bool(hours and hours[0] <= local < hours[1])
            is_off_exchange = exchange == "D"
            if is_close_auction:
                self.close_auction_turnover += dollars
            if is_off_exchange:
                self.off_exchange_turnover += dollars
            if self.coverage_start is None:
                self.coverage_start = stamp
            if (is_regular_session and not is_off_exchange
                    and not conditions.intersection(SKIP_CONDITIONS)):
                self.eligible_trade_count += 1
                side = (1 if self.previous_price is not None and price > self.previous_price else
                        -1 if self.previous_price is not None and price < self.previous_price else self.previous_side)
                self.previous_side = side
                self.tick_net += side * dollars
                if dollars >= 200_000:
                    self.large_order_net += side * dollars
                self.previous_price = price
        return self.snapshot()

    def _remember(self, event_id: str) -> None:
        self._seen_ids.add(event_id)
        self._id_order.append(event_id)
        if len(self._id_order) > 20_000:
            self._seen_ids.discard(self._id_order.popleft())

    def _reset_session(self, session: str) -> None:
        self.session_date = session
        self.turnover = self.tick_net = self.large_order_net = 0.0
        self.off_exchange_turnover = self.close_auction_turnover = 0.0
        self.trade_count = self.out_of_order_count = 0
        self.eligible_trade_count = 0
        self.previous_price, self.previous_side, self.last_timestamp = None, 0, None
        self.last_feed = self.last_received_at = None
        self._seen_ids.clear()
        self._id_order.clear()
        self.coverage_start = None
        self.incomplete_reason = None

    def mark_incomplete(self, reason: str) -> None:
        with self._lock:
            self.incomplete_reason = str(reason)[:120]

    def snapshot(self) -> dict:
        with self._lock:
            have_data = self.trade_count > 0
            have_directional_data = self.eligible_trade_count > 0
            return {"status": ("partial_after_gap" if self.incomplete_reason else
                                "partial_intraday_estimate" if have_data else "no_data"),
                    "session": self.session_date or None,
                    "turnover": self.turnover if have_data else None,
                    "active_tick_estimate": self.tick_net if have_directional_data else None,
                    "large_trade_tick_estimate": self.large_order_net if have_directional_data else None,
                    "off_exchange_turnover": self.off_exchange_turnover if have_data else None,
                    "closing_auction_turnover": self.close_auction_turnover if have_data else None,
                    "trade_count": self.trade_count, "eligible_trade_count": self.eligible_trade_count,
                    "last_event_at": self.last_timestamp, "feed": self.last_feed,
                    "last_received_at": self.last_received_at,
                    "coverage_start": self.coverage_start,
                    "coverage": "partial; minute-bar recovery cannot restore trade-level tick flow" if have_data else "unknown",
                    "incomplete_reason": self.incomplete_reason,
                    "out_of_order_count": self.out_of_order_count,
                    "direction_rule": "regular-session eligible on-exchange trades only; tick-rule estimate, not institutional net flow"}


class AlpacaWebSocket:
    MAX_EVENT_AGE_SECONDS = 120

    def __init__(self, tickers: list[str], on_event: Callable[[dict], None], feed: str | None = None,
                 gap_recovery: Callable[[str, datetime, datetime, str], list[dict]] | None = None,
                 now_provider: Callable[[], datetime] | None = None):
        self.tickers = sorted({str(t).strip().upper().replace(".", "-") for t in tickers if str(t).strip()})
        self.feed = (feed or os.getenv("SQRC_ALPACA_FEED", "sip")).strip().lower()
        if self.feed not in FEEDS:
            raise ValueError(f"unsupported feed: {self.feed}")
        self.on_event = on_event
        self.status = FeedStatus(self.feed)
        self.stop_event = threading.Event()
        self._socket = None
        self._last_ordered: dict[tuple[str, str], datetime] = {}
        self._last_bar_at: dict[str, datetime] = {}
        self.gap_recovery = gap_recovery
        self.now_provider = now_provider or (lambda: datetime.now(timezone.utc))
        self._backfill_attempts = 0
        self._max_backfill_attempts = 20
        self._events: queue.Queue[dict] = queue.Queue(maxsize=2000)
        self._dispatcher_active = False
        self.events_dropped = 0
        self.max_processing_lag_seconds = 0.0

    @staticmethod
    def credentials_present() -> bool:
        return bool(os.getenv("APCA_API_KEY_ID") and os.getenv("APCA_API_SECRET_KEY"))

    def _now(self) -> datetime:
        value = self.now_provider()
        return value.astimezone(timezone.utc)

    def _emit(self, event: dict) -> None:
        if not self._dispatcher_active:
            self.on_event(event)
            return
        try:
            self._events.put_nowait(event)
        except queue.Full:
            self.events_dropped += 1
            ticker = str(event.get("S", "")).upper().replace(".", "-")
            if ticker:
                self.status.gap_unverified_symbols.add(ticker)
                self.status.baseline_symbols.discard(ticker)
            self.status.gap_status = "event_queue_overflow"
            self.status.state = "streaming_gap_unverified"

    def _dispatch_loop(self) -> None:
        while not self.stop_event.is_set() or not self._events.empty():
            try:
                event = self._events.get(timeout=0.25)
            except queue.Empty:
                continue
            received = parse_time(event.get("_received_at", ""))
            if received:
                self.max_processing_lag_seconds = max(
                    self.max_processing_lag_seconds,
                    max(0.0, (datetime.now(timezone.utc) - received).total_seconds()))
            try:
                self.on_event(event)
            finally:
                self._events.task_done()

    def _on_open(self, ws):
        if self.status.reconnects:
            self._backfill_attempts = 0
        self.status.authenticated = False
        self.status.subscription_acknowledged = False
        self.status.subscribed_symbols.clear()
        self.status.baseline_established = False
        self.status.baseline_symbols.clear()
        self.status.state = "authenticating"
        ws.send(json.dumps({"action": "auth", "key": os.environ["APCA_API_KEY_ID"],
                            "secret": os.environ["APCA_API_SECRET_KEY"]}))

    def _on_message(self, ws, message: str):
        try:
            payload = json.loads(message)
        except (TypeError, ValueError):
            self.status.state, self.status.message = "invalid_message", "Alpaca 返回无法解析的消息"
            self.status.authenticated = self.status.subscription_acknowledged = False
            return
        rows = payload if isinstance(payload, list) else [payload]
        for row in rows:
            if not isinstance(row, dict):
                continue
            kind = row.get("T")
            if kind == "success" and "authenticated" in str(row.get("msg", "")).lower():
                self.status.authenticated = True
                self.status.state = "authenticating_subscription"
                ws.send(json.dumps({"action": "subscribe", "bars": self.tickers, "trades": self.tickers}))
            elif kind == "subscription":
                bars = {str(x).upper().replace(".", "-") for x in row.get("bars", []) or []}
                trades = {str(x).upper().replace(".", "-") for x in row.get("trades", []) or []}
                names = bars | trades
                self.status.subscribed_symbols = names
                self.status.subscription_acknowledged = (bool(self.tickers)
                                                         and set(self.tickers).issubset(bars)
                                                         and set(self.tickers).issubset(trades))
                self.status.baseline_symbols.clear()
                self.status.gap_unverified_symbols = set(self.tickers) if self.status.reconnects else set()
                self.status.state = "subscribed_waiting_baseline" if self.status.subscription_acknowledged else "subscription_incomplete"
                self.status.gap_status = "unverified_after_reconnect" if self.status.reconnects else "none"
            elif kind == "error":
                self.status.authenticated = self.status.subscription_acknowledged = False
                self.status.state = "unauthorized_or_feed_unavailable"
                self.status.message = str(row.get("msg", "feed authorization failed"))[:180]
                ws.close()
            elif kind in {"b", "t", "d", "u", "q"}:
                ticker = str(row.get("S", "")).upper().replace(".", "-")
                event_time = parse_time(row.get("t", ""))
                if not self.status.authenticated or not self.status.subscription_acknowledged or event_time is None:
                    continue
                stream_kind = str(kind)
                key = (ticker, stream_kind)
                previous = self._last_ordered.get(key)
                if previous and event_time < previous:
                    self.status.gap_status = "out_of_order_event"
                    self.status.gap_unverified_symbols.add(ticker)
                    self.status.baseline_symbols.discard(ticker)
                    continue
                if previous and event_time == previous and kind == "b":
                    continue
                self._last_ordered[key] = event_time
                now = self._now().isoformat()
                self.status.last_event_at = str(row.get("t"))
                self.status.last_received_at = now
                if kind == "b" and ticker not in self.status.baseline_symbols:
                    previous_bar = self._last_bar_at.get(ticker)
                    received_time = datetime.fromisoformat(now.replace("Z", "+00:00"))
                    event_age = (received_time - event_time).total_seconds()
                    if not (-5 <= event_age <= self.MAX_EVENT_AGE_SECONDS and is_regular_session(event_time)):
                        self.status.gap_unverified_symbols.add(ticker)
                        self.status.gap_status = "stale_or_nonregular_baseline"
                        self.status.state = "streaming_gap_unverified"
                        self._emit(dict(row, _feed=self.feed, _received_at=now,
                                           _gap_clear=False, _baseline_only=True))
                        continue
                    if ticker in self.status.gap_unverified_symbols:
                        same_session = (previous_bar is not None and
                                        previous_bar.astimezone(ET).date() == event_time.astimezone(ET).date())
                        gap = (event_time - previous_bar).total_seconds() if same_session else None
                        if previous_bar is None and self.status.reconnects == 0:
                            self.status.gap_unverified_symbols.discard(ticker)
                        elif previous_bar is not None and not same_session:
                            self.status.gap_unverified_symbols.discard(ticker)
                        elif gap == 60:
                            self.status.gap_unverified_symbols.discard(ticker)
                        elif (same_session and previous_bar is not None and self.gap_recovery is not None
                              and self._backfill_attempts < self._max_backfill_attempts):
                            try:
                                self._backfill_attempts += 1
                                recovered = self.gap_recovery(ticker, previous_bar, event_time, self.feed)
                                recovered = sorted(recovered, key=lambda item: str(item.get("t", "")))
                                valid = [item for item in recovered if parse_time(item.get("t", ""))
                                         and previous_bar < parse_time(item.get("t", "")) < event_time
                                         and item.get("c") is not None]
                                required, cursor = [], previous_bar.replace(second=0, microsecond=0) + timedelta(minutes=1)
                                end_minute = event_time.replace(second=0, microsecond=0)
                                while cursor < end_minute and len(required) <= 1000:
                                    required.append(cursor)
                                    cursor += timedelta(minutes=1)
                                recovered_times = [parse_time(item.get("t", "")) for item in valid]
                                recovered_times = [x.replace(second=0, microsecond=0) for x in recovered_times if x]
                                if len(required) <= 1000 and recovered_times == required:
                                    for item in valid:
                                        self._emit({"T": "b", "S": ticker, **item, "_feed": self.feed,
                                                       "_received_at": now, "_gap_clear": False, "_backfill": True})
                                    self.status.gap_unverified_symbols.discard(ticker)
                                else:
                                    self.status.gap_unverified_symbols.add(ticker)
                            except Exception as exc:  # recovery fails closed; never block the live stream
                                self.status.gap_unverified_symbols.add(ticker)
                                self.status.message = f"gap backfill unavailable: {type(exc).__name__}"
                        else:
                            self.status.gap_unverified_symbols.add(ticker)
                    self._last_bar_at[ticker] = event_time
                    self.status.baseline_symbols.add(ticker)
                    self.status.baseline_established = set(self.tickers).issubset(self.status.baseline_symbols)
                    self.status.gap_status = "none" if not self.status.gap_unverified_symbols else "gap_detected_backfill_required"
                    self.status.state = "streaming" if not self.status.gap_unverified_symbols else "streaming_gap_unverified"
                    self._emit(dict(row, _feed=self.feed, _received_at=now,
                                       _gap_clear=ticker not in self.status.gap_unverified_symbols, _baseline_only=True))
                    continue
                if kind == "b":
                    previous_bar = self._last_bar_at.get(ticker)
                    age = (self._now() - event_time).total_seconds()
                    same_session = previous_bar is not None and previous_bar.astimezone(ET).date() == event_time.astimezone(ET).date()
                    if not (-5 <= age <= self.MAX_EVENT_AGE_SECONDS) or not is_regular_session(event_time):
                        self.status.gap_unverified_symbols.add(ticker)
                    elif previous_bar is not None and same_session and (event_time - previous_bar).total_seconds() != 60:
                        self.status.gap_unverified_symbols.add(ticker)
                    elif previous_bar is not None and not same_session:
                        self.status.baseline_symbols.discard(ticker)
                    if ticker in self.status.gap_unverified_symbols:
                        self.status.baseline_symbols.discard(ticker)
                    self._last_bar_at[ticker] = event_time
                    self.status.gap_status = "none" if not self.status.gap_unverified_symbols else "gap_detected_backfill_required"
                self.status.state = "streaming" if self.status.gap_status == "none" else "streaming_gap_unverified"
                enriched = dict(row, _feed=self.feed, _received_at=now,
                                _gap_clear=ticker in self.status.baseline_symbols and ticker not in self.status.gap_unverified_symbols)
                self._emit(enriched)

    def _on_close(self, _ws, code, message):
        self.status.authenticated = False
        self.status.subscription_acknowledged = False
        self.status.baseline_established = False
        self.status.state = "stopped" if self.stop_event.is_set() else "disconnected"
        if code:
            self.status.message = str(message or "WebSocket disconnected")[:180]
        self.status.gap_status = "unverified_after_disconnect"

    def _on_error(self, _ws, error):
        self.status.authenticated = self.status.subscription_acknowledged = False
        self.status.state = "stream_error"
        self.status.message = type(error).__name__

    def run(self):
        if not self.credentials_present():
            self.status.state = "credentials_missing"
            self.status.message = "缺少现有 Alpaca 环境凭据；没有进行订阅更改。"
            return
        import websocket
        self._dispatcher_active = True
        dispatcher = threading.Thread(target=self._dispatch_loop, name="sqrc-stream-dispatch", daemon=True)
        dispatcher.start()
        backoff = 1.0
        url = "wss://stream.data.alpaca.markets/" + FEEDS[self.feed]
        while not self.stop_event.is_set():
            self.status.state = "connecting"
            self._socket = websocket.WebSocketApp(url, on_open=self._on_open, on_message=self._on_message,
                                                  on_error=self._on_error, on_close=self._on_close)
            self._socket.run_forever(ping_interval=30, ping_timeout=10)
            if self.stop_event.is_set():
                break
            self.status.reconnects += 1
            self.status.authenticated = self.status.subscription_acknowledged = False
            self.status.baseline_established = False
            self.status.gap_status = "unverified_after_reconnect"
            self.status.state = "reconnecting"
            self.stop_event.wait(backoff)
            backoff = min(60.0, backoff * 2)
        dispatcher.join(timeout=5)

    def stop(self):
        self.stop_event.set()
        if self._socket is not None:
            self._socket.close()

    def snapshot(self) -> dict:
        now = self._now()
        received = parse_time(self.status.last_received_at or "")
        event_time = parse_time(self.status.last_event_at or "")
        received_age = (now - received).total_seconds() if received else None
        lag_seconds = (now - event_time).total_seconds() if event_time else None
        fresh = (received_age is not None and 0 <= received_age <= self.MAX_EVENT_AGE_SECONDS
                 and lag_seconds is not None and -5 <= lag_seconds <= self.MAX_EVENT_AGE_SECONDS)
        realtime_allowed = (self.feed != "delayed_sip" and self.status.authenticated
                            and self.status.subscription_acknowledged and fresh
                            and self.status.baseline_established
                            and self.status.state == "streaming" and self.status.gap_status == "none")
        return {"feed": self.feed, "actual_feed": self.feed, "state": self.status.state,
                "authenticated": self.status.authenticated,
                "subscription_acknowledged": self.status.subscription_acknowledged,
                "subscribed_symbols": sorted(self.status.subscribed_symbols),
                "last_event_at": self.status.last_event_at, "last_received_at": self.status.last_received_at,
                "last_event_lag_seconds": lag_seconds, "last_receive_age_seconds": received_age,
                "data_delayed": not fresh,
                "gap_status": self.status.gap_status, "reconnects": self.status.reconnects,
                "backfill_attempts": self._backfill_attempts,
                "event_queue_depth": self._events.qsize(), "events_dropped": self.events_dropped,
                "max_processing_lag_seconds": self.max_processing_lag_seconds,
                "message": self.status.message, "realtime_claim_allowed": realtime_allowed}


def probe_feed(feed: str, timeout: float = 8.0) -> dict:
    """Authenticate only; do not subscribe to symbols or print credentials."""
    name = str(feed).strip().lower()
    if name not in FEEDS:
        raise ValueError(f"unsupported feed: {name}")
    if not (os.getenv("APCA_API_KEY_ID") and os.getenv("APCA_API_SECRET_KEY")):
        return {"feed": name, "authorized": False, "state": "credentials_missing"}
    import websocket
    done = threading.Event()
    result = {"feed": name, "authorized": False, "state": "timeout"}

    def on_open(ws):
        ws.send(json.dumps({"action": "auth", "key": os.environ["APCA_API_KEY_ID"],
                            "secret": os.environ["APCA_API_SECRET_KEY"]}))

    def on_message(ws, message):
        try:
            rows = json.loads(message)
            rows = rows if isinstance(rows, list) else [rows]
        except (TypeError, ValueError):
            result.update(state="invalid_response")
            done.set()
            ws.close()
            return
        for row in rows:
            if row.get("T") == "success" and "authenticated" in str(row.get("msg", "")).lower():
                result.update(authorized=True, state="authorized")
                done.set()
                ws.close()
            elif row.get("T") == "error":
                result.update(authorized=False, state="unauthorized_or_feed_unavailable",
                              message=str(row.get("msg", ""))[:180])
                done.set()
                ws.close()

    ws = websocket.WebSocketApp("wss://stream.data.alpaca.markets/" + FEEDS[name], on_open=on_open, on_message=on_message)
    worker = threading.Thread(target=ws.run_forever, daemon=True)
    worker.start()
    done.wait(timeout)
    ws.close()
    worker.join(timeout=1)
    return result

