"""Alpaca market-data WebSocket client and in-memory, provisional flow monitor."""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from typing import Callable

from quant_lab.alpaca_data import SKIP_CONDITIONS

FEEDS = {
    "sip": "v2/sip", "iex": "v2/iex", "delayed_sip": "v2/delayed_sip",
    "boats": "v1beta1/boats", "overnight": "v1beta1/overnight",
}


@dataclass
class FeedStatus:
    feed: str
    state: str = "not_started"
    authorized: bool | None = None
    last_event_at: str | None = None
    message: str = ""
    reconnects: int = 0


@dataclass
class FlowAccumulator:
    """Session-local trade classification; no files are written and results stay provisional."""
    session_date: str = ""
    turnover: float = 0.0
    tick_net: float = 0.0
    large_order_net: float = 0.0
    off_exchange_turnover: float = 0.0
    close_auction_turnover: float = 0.0
    trade_count: int = 0
    previous_price: float | None = None
    previous_side: int = 0
    last_timestamp: str | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, trade: dict) -> dict:
        price, size = float(trade.get("p", 0) or 0), int(trade.get("s", 0) or 0)
        if price <= 0 or size <= 0:
            return self.snapshot()
        stamp = str(trade.get("t", ""))
        try:
            session = datetime.fromisoformat(stamp.replace("Z", "+00:00")).astimezone(ZoneInfo("America/New_York")).date().isoformat()
        except ValueError:
            session = ""
        conditions = set(trade.get("c", []) or [])
        exchange = str(trade.get("x", ""))
        dollars = price * size
        with self._lock:
            if session and self.session_date and session != self.session_date:
                self.turnover = self.tick_net = self.large_order_net = 0.0
                self.off_exchange_turnover = self.close_auction_turnover = 0.0
                self.trade_count = 0
                self.previous_price, self.previous_side = None, 0
            if session:
                self.session_date = session
            self.turnover += dollars
            self.trade_count += 1
            self.last_timestamp = stamp or None
            # Alpaca trade-condition "C" is not a reliable cross-feed auction marker.
            # Keep a transparent time window estimate; direction remains excluded.
            try:
                event_time = datetime.fromisoformat(stamp.replace("Z", "+00:00")).astimezone(ZoneInfo("America/New_York"))
                closing_auction = event_time.hour == 16 and event_time.minute == 0
            except ValueError:
                closing_auction = False
            off_exchange = exchange == "D"
            if closing_auction:
                self.close_auction_turnover += dollars
            if off_exchange:
                self.off_exchange_turnover += dollars
            if not conditions.intersection(SKIP_CONDITIONS) and not closing_auction and not off_exchange:
                side = 1 if self.previous_price is not None and price > self.previous_price else -1 if self.previous_price is not None and price < self.previous_price else self.previous_side
                self.previous_side = side
                self.tick_net += side * dollars
                if dollars >= 200_000:
                    self.large_order_net += side * dollars
                self.previous_price = price
        return self.snapshot()

    def snapshot(self) -> dict:
        with self._lock:
            return {"status": "provisional_intraday", "session": self.session_date,
                    "turnover": self.turnover, "active_tick_net": self.tick_net,
                    "large_order_net": self.large_order_net,
                    "off_exchange_turnover": self.off_exchange_turnover,
                    "closing_auction_turnover": self.close_auction_turnover,
                    "trade_count": self.trade_count, "last_event_at": self.last_timestamp,
                    "direction_rule": "eligible on-exchange trades only; tick-rule estimate; not a validated factor"}


class AlpacaWebSocket:
    def __init__(self, tickers: list[str], on_event: Callable[[dict], None], feed: str | None = None):
        self.tickers = sorted({str(t).strip().upper().replace(".", "-") for t in tickers if str(t).strip()})
        self.feed = (feed or os.getenv("SQRC_ALPACA_FEED", "sip")).strip().lower()
        if self.feed not in FEEDS:
            raise ValueError(f"unsupported feed: {self.feed}")
        self.on_event = on_event
        self.status = FeedStatus(self.feed)
        self.stop_event = threading.Event()
        self._socket = None

    @staticmethod
    def credentials_present() -> bool:
        return bool(os.getenv("APCA_API_KEY_ID") and os.getenv("APCA_API_SECRET_KEY"))

    def _on_open(self, ws):
        self.status.state = "authenticating"
        ws.send(json.dumps({"action": "auth", "key": os.environ["APCA_API_KEY_ID"],
                            "secret": os.environ["APCA_API_SECRET_KEY"]}))

    def _on_message(self, ws, message: str):
        try:
            payload = json.loads(message)
        except (TypeError, ValueError):
            self.status.state, self.status.message = "invalid_message", "Alpaca 返回无法解析的消息"
            return
        rows = payload if isinstance(payload, list) else [payload]
        for row in rows:
            kind = row.get("T")
            if kind == "success" and "authenticated" in str(row.get("msg", "")).lower():
                self.status.authorized = True
                self.status.state = "connected"
                ws.send(json.dumps({"action": "subscribe", "bars": self.tickers, "trades": self.tickers}))
            elif kind == "error":
                self.status.authorized = False
                self.status.state = "unauthorized_or_feed_unavailable"
                self.status.message = str(row.get("msg", "feed authorization failed"))[:180]
                ws.close()
            elif kind in {"b", "t", "d", "u", "q"}:
                self.status.last_event_at = row.get("t")
                self.on_event(row)

    def run(self):
        if not self.credentials_present():
            self.status.state = "credentials_missing"
            self.status.message = "缺少现有 Alpaca 环境凭据；没有进行订阅更改。"
            return
        import websocket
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
            self.status.state = "reconnecting"
            self.stop_event.wait(backoff)
            backoff = min(60.0, backoff * 2)

    def _on_error(self, _ws, error):
        self.status.state = "stream_error"
        self.status.message = type(error).__name__

    def _on_close(self, _ws, code, message):
        if not self.stop_event.is_set() and self.status.state != "unauthorized_or_feed_unavailable":
            self.status.state = "disconnected"
        if code and self.status.authorized is False:
            self.status.message = str(message or "feed unavailable")[:180]

    def stop(self):
        self.stop_event.set()
        if self._socket is not None:
            self._socket.close()

    def snapshot(self) -> dict:
        lag_seconds = None
        if self.status.last_event_at:
            try:
                observed = datetime.fromisoformat(self.status.last_event_at.replace("Z", "+00:00"))
                lag_seconds = max(0.0, (datetime.now(timezone.utc) - observed.astimezone(timezone.utc)).total_seconds())
            except ValueError:
                pass
        return {"feed": self.status.feed, "state": self.status.state,
                "authorized": self.status.authorized, "last_event_at": self.status.last_event_at,
                "last_event_lag_seconds": lag_seconds,
                "data_delayed": lag_seconds is not None and lag_seconds > 30,
                "message": self.status.message, "reconnects": self.status.reconnects,
                "realtime_claim_allowed": self.status.state == "connected" and self.status.authorized is True}


def probe_feed(feed: str, timeout: float = 8.0) -> dict:
    """Authenticate only; do not subscribe to symbols or print credentials."""
    import os
    import threading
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

    ws = websocket.WebSocketApp("wss://stream.data.alpaca.markets/" + FEEDS[name],
                                on_open=on_open, on_message=on_message)
    worker = threading.Thread(target=ws.run_forever, daemon=True)
    worker.start()
    done.wait(timeout)
    ws.close()
    worker.join(timeout=1)
    return result

