"""IEX websocket for Alpaca free tier. Caps subscriptions at 30 symbols.

Does not connect to SIP or OPRA. Observation only. PRODUCTION_WEIGHT stays 0.0.
Keys are read from the environment and never logged.
"""
from __future__ import annotations

import json
import os
import threading
import time
from typing import Callable

from quant_lab.alpaca_tier import IEX_SYMBOL_CAP, iex_cap, is_free
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0

IEX_URL = "wss://stream.data.alpaca.markets/v2/iex"
RECONNECT_MIN_S = 5.0
RECONNECT_MAX_S = 120.0


class IexLiveStream:
    def __init__(self, on_trade: Callable[[dict], None] | None = None, connect=None):
        self.on_trade = on_trade
        self._connect = connect
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._symbols: list[str] = []
        self.connected = False
        self.last_error = ""
        self.trades_seen = 0

    def set_symbols(self, symbols: list[str]) -> None:
        self._symbols = iex_cap(symbols)

    def start(self) -> None:
        if not is_free():
            return
        if self._thread and self._thread.is_alive():
            return
        if not os.environ.get("APCA_API_KEY_ID") or not os.environ.get("APCA_API_SECRET_KEY"):
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="iex-live-stream", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        backoff = RECONNECT_MIN_S
        while not self._stop.is_set():
            try:
                self._session()
                backoff = RECONNECT_MIN_S
            except Exception as exc:  # noqa: BLE001
                self.connected = False
                self.last_error = type(exc).__name__
                self._stop.wait(backoff)
                backoff = min(RECONNECT_MAX_S, backoff * 2.0)

    def _session(self) -> None:
        connect = self._connect
        if connect is None:
            import websocket
            connect = lambda url: websocket.create_connection(url, timeout=30)
        ws = connect(IEX_URL)
        try:
            ws.send(json.dumps({
                "action": "auth",
                "key": os.environ.get("APCA_API_KEY_ID", ""),
                "secret": os.environ.get("APCA_API_SECRET_KEY", ""),
            }))
            symbols = self._symbols[:IEX_SYMBOL_CAP]
            if symbols:
                ws.send(json.dumps({"action": "subscribe", "trades": symbols}))
            self.connected = True
            self.last_error = ""
            while not self._stop.is_set():
                raw = ws.recv()
                rows = json.loads(raw) if isinstance(raw, str) else raw
                if isinstance(rows, dict):
                    rows = [rows]
                for msg in rows or []:
                    if isinstance(msg, dict) and msg.get("T") == "t" and self.on_trade:
                        self.trades_seen += 1
                        self.on_trade(msg)
        finally:
            self.connected = False
            try:
                ws.close()
            except Exception:
                pass
