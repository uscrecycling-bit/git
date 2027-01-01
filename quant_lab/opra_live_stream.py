"""Local OPRA websocket for SQRC看盘.

Subscribes option trades with `*` (full tape for OCIM-01 candidates) and option
quotes for the dynamic slot set. Quote `*` is rejected by Alpaca (error 413).
If the single OPRA connection is busy, the caller keeps REST polling.

Keys are read from the environment and never logged.
Observation only. PRODUCTION_WEIGHT stays 0.0.
"""
from __future__ import annotations

import os
import re
import threading
import time
from typing import Callable

from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT
from quant_lab.quote_slot_allocator import QuoteSlotAllocator, slot_budget

assert PRODUCTION_WEIGHT == 0.0

OPRA_URL = "wss://stream.data.alpaca.markets/v1beta1/opra"
SUBSCRIBE_BATCH = 80
QUOTE_BATCH = 500
SUBSCRIBE_GAP_S = 0.05
RECONNECT_MIN_S = 1.0
REJECT_WAIT_S = 1.0  # 被拒后先歇一下再补，不连环重发
REJECT_CAP_STEP = 20  # 每被拒一次，自己少用 20 个名额；重连后恢复
REJECT_CAP_FLOOR = 0.75
ACK_TIMEOUT_S = 10.0  # 回执这么久没来，就只认最近一次确认过的名单
# 对“换订”这条命令本身的拒绝；slow client（407）只是警告，不对应任何一条命令
SUBSCRIBE_REJECT_CODES = frozenset({400, 405, 410})
RECONNECT_MAX_S = 30.0
ENTITLEMENT_BACKOFF_MIN_S = 60.0
ENTITLEMENT_BACKOFF_MAX_S = 900.0


def is_entitlement_error(detail: str) -> bool:
    text = str(detail or "").lower()
    return "409" in text or "insufficient subscription" in text or "opra_error_409" in text


def ws_enabled() -> bool:
    raw = os.environ.get("LIVE_WINDOW_OPRA_WS", "1").strip()
    return raw not in {"0", "false", "False", "off", "OFF"}


def _msg_ts_ns(value) -> int | None:
    if value is None:
        return None
    if hasattr(value, "to_unix_nano"):
        try:
            return int(value.to_unix_nano())
        except Exception:
            pass
    if isinstance(value, int):
        return value
    try:
        from quant_lab.live_nbbo import parse_quote_ns
        return parse_quote_ns(value)
    except Exception:
        return None


def _reason(exc: Exception) -> str:
    """断线原因给人看：Alpaca 错误码（406 = 连接被占用，407 = 收得太慢）或错误类型，不带其他内容。"""
    text = str(exc)
    if isinstance(exc, ConnectionError) and text:
        cleaned = re.sub(r"[^A-Za-z0-9_ .-]", "", text)[:80]
        if cleaned:
            return cleaned
    lowered = text.lower()
    if "409" in lowered or "insufficient subscription" in lowered:
        return "opra_error_409_insufficient_subscription"
    return type(exc).__name__


class OpraLiveStream:
    """One OPRA socket: trades `*`, quotes = allocator slots, diff subscribe."""

    def __init__(
        self,
        allocator: QuoteSlotAllocator,
        *,
        on_trade: Callable[[dict], None] | None = None,
        on_quote: Callable[[dict], None] | None = None,
        on_status: Callable[[str, str], None] | None = None,
        on_quotes: Callable[[list[dict]], None] | None = None,
        connect: Callable | None = None,
        pack: Callable | None = None,
        unpack: Callable | None = None,
    ):
        self.allocator = allocator
        self.on_trade = on_trade
        self.on_quote = on_quote
        self.on_quotes = on_quotes  # 一批报价只抢一次锁
        self.on_status = on_status
        self._connect = connect
        self._pack = pack
        self._unpack = unpack
        self._ws = None
        self._lock = threading.Lock()
        self._subs: set[str] = set()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.connected = False
        self.last_error = ""
        self.entitlement_blocked = False
        self._entitlement_backoff = ENTITLEMENT_BACKOFF_MIN_S
        self.trades_seen = 0
        self.quotes_seen = 0
        self._last_sub_at = 0.0
        self._real: set[str] = set()  # Alpaca 回执里真正订上的名单
        self._acked = False  # 本次连接收到过带名单的回执
        self._inflight: list[tuple[str, frozenset[str], float]] = []  # 已发出、还没回执的命令，按顺序
        self._cap: int | None = None
        self._hold_until = 0.0
        self.sub_rejects = 0
        self._stats_base = {
            "coalesced_quotes": 0,
            "dropped_quotes": 0,
            "dropped_trades": 0,
        }
        self._last_ws_stats = {
            "processing_lag_s": 0.0,
            "backlog_count": 0,
            "coalesced_quotes": 0,
            "dropped_quotes": 0,
            "dropped_trades": 0,
        }

    def reader_stats(self) -> dict:
        ws = self._ws
        cur = None
        if ws is not None and hasattr(ws, "stats"):
            try:
                cur = ws.stats()
            except Exception:
                cur = None
        if isinstance(cur, dict):
            self._last_ws_stats = cur
            return {
                "processing_lag_s": float(cur.get("processing_lag_s") or 0.0),
                "backlog_count": int(cur.get("backlog_count") or 0),
                "coalesced_quotes": int(self._stats_base["coalesced_quotes"] + int(cur.get("coalesced_quotes") or 0)),
                "dropped_quotes": int(self._stats_base["dropped_quotes"] + int(cur.get("dropped_quotes") or 0)),
                "dropped_trades": int(self._stats_base["dropped_trades"] + int(cur.get("dropped_trades") or 0)),
            }
        return {
            "processing_lag_s": 0.0,
            "backlog_count": 0,
            "coalesced_quotes": int(self._stats_base["coalesced_quotes"]),
            "dropped_quotes": int(self._stats_base["dropped_quotes"]),
            "dropped_trades": int(self._stats_base["dropped_trades"]),
        }

    def start(self) -> None:
        if not ws_enabled():
            return
        try:
            from quant_lab.alpaca_tier import option_ws_allowed
            if not option_ws_allowed():
                self.last_error = "free tier: OPRA websocket disabled"
                self.entitlement_blocked = True
                return
        except Exception:
            pass
        if not os.environ.get("APCA_API_KEY_ID") or not os.environ.get("APCA_API_SECRET_KEY"):
            return
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="opra-live-stream", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        ws = self._ws
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass

    def sync_quotes(self) -> tuple[int, int]:
        """Diff-based subscribe/unsubscribe. Never exceeds the allocator budget."""
        ws = self._ws
        if ws is None or not self.connected or getattr(ws, "failed", False):
            return 0, 0
        now = time.time()
        if now - self._last_sub_at < SUBSCRIBE_GAP_S:
            return 0, 0
        try:
            pack = self._pack or _pack
            with self._lock:
                if self._inflight and now - self._inflight[0][2] > ACK_TIMEOUT_S:
                    self._inflight.clear()
                    if self._acked:
                        self._subs = set(self._real)
                add, drop = self.allocator.diff_against(self._subs)
                budget = min(self.allocator.budget, slot_budget())
                if self._cap is not None:
                    budget = min(budget, self._cap)
                excess = len(self._subs - set(drop)) - budget
                if excess > 0:  # 名额调小后，先退掉多出来的
                    drop = drop + sorted(self._subs - set(drop))[:excess]
                for i in range(0, len(drop), SUBSCRIBE_BATCH):
                    batch = drop[i:i + SUBSCRIBE_BATCH]
                    ws.send_binary(pack({"action": "unsubscribe", "quotes": batch}))
                    self._subs.difference_update(batch)
                    self._inflight.append(("unsubscribe", frozenset(batch), now))
                sent = 0
                if now >= self._hold_until:
                    # 退订没确认之前，对方可能还算着那些名额：留给下一轮再订，不赌
                    busy = self._subs | self._real if self._acked else self._subs
                    room = budget - len(busy)
                    add = [x for x in add if x not in busy][:max(0, room)] if self._acked else add[:max(0, room)]
                    for i in range(0, len(add), SUBSCRIBE_BATCH):
                        batch = add[i:i + SUBSCRIBE_BATCH]
                        ws.send_binary(pack({"action": "subscribe", "quotes": batch}))
                        self._subs.update(batch)
                        self._inflight.append(("subscribe", frozenset(batch), now))
                        sent += len(batch)
            if sent or drop:
                self._last_sub_at = now
            return sent, len(drop)
        except Exception as exc:
            self.last_error = type(exc).__name__
            if not getattr(ws, "failed", False):
                self._note("error", self.last_error)
            return 0, 0

    def _settle_unlocked(self) -> None:
        """程序记的名单 = 对方确认的名单 + 还没回执的命令。"""
        subs = set(self._real)
        for action, symbols, _at in self._inflight:
            subs = subs | symbols if action == "subscribe" else subs - symbols
        self._subs = subs

    def _on_subscription(self, msg: dict) -> None:
        quotes = msg.get("quotes")
        if not isinstance(quotes, (list, tuple)):
            return
        with self._lock:
            if self._inflight:
                self._inflight.pop(0)
            self._real = {str(x) for x in quotes}
            self._acked = True
            self._settle_unlocked()

    def _on_reject(self) -> None:
        """换订被拒：那一批没有订上，不能算已订。减一点名额，歇一下再补。"""
        with self._lock:
            self.sub_rejects += 1
            hit = next((i for i, x in enumerate(self._inflight) if x[0] == "subscribe"), None)
            if hit is not None:
                symbols = self._inflight.pop(hit)[1]
                if self._acked:
                    self._settle_unlocked()
                else:
                    self._subs -= symbols
            budget = min(self.allocator.budget, slot_budget())
            self._cap = max(1, int(budget * REJECT_CAP_FLOOR), (self._cap or budget) - REJECT_CAP_STEP)
            self._hold_until = time.time() + REJECT_WAIT_S

    def quote_subscription_stats(self) -> dict:
        with self._lock:
            return {
                "quotes_wanted": len(self.allocator.current()),
                "quotes_confirmed": len(self._real) if self._acked else None,
                "quote_sub_rejects": self.sub_rejects,
                "quote_sub_cap": self._cap,
            }

    def _reset_subs(self) -> None:
        with self._lock:
            self._subs = set()
            self._real = set()
            self._acked = False
            self._inflight = []
            self._cap = None
            self._hold_until = 0.0

    def handle_messages(self, messages) -> None:
        if isinstance(messages, dict):
            messages = [messages]
        held: list[dict] = []
        held_symbols: set[str] = set()

        def flush() -> None:
            if held:
                self.on_quotes(list(held))
                held.clear()
                held_symbols.clear()

        for msg in messages or ():
            if not isinstance(msg, dict):
                continue
            kind = msg.get("T")
            if kind == "q":
                if self.on_quotes is None:
                    self._handle_quote(msg)
                    continue
                quote = self._parse_quote(msg)
                if quote:
                    held.append(quote)
                    held_symbols.add(quote["symbol"])
                    if len(held) >= QUOTE_BATCH:
                        flush()
            elif kind == "t":
                # 同一合约先到的报价必须先入本子，成交才配得上当时的买卖价。
                if msg.get("S") in held_symbols:
                    flush()
                self._handle_trade(msg)
            elif kind == "error":
                self.last_error = str(msg.get("msg") or msg.get("code") or "error")[:160]
                if msg.get("code") in SUBSCRIBE_REJECT_CODES or "symbol limit" in self.last_error:
                    self._on_reject()
                self._note("error", self.last_error)
            elif kind == "subscription":
                self._on_subscription(msg)
        flush()

    def _parse_quote(self, msg: dict) -> dict | None:
        symbol = msg.get("S")
        q_ns = _msg_ts_ns(msg.get("t"))
        if not symbol or q_ns is None:
            return None
        self.quotes_seen += 1
        return {
            "symbol": symbol,
            "bid": msg.get("bp"),
            "ask": msg.get("ap"),
            "bid_size": msg.get("bs"),
            "ask_size": msg.get("as"),
            "quote_ts": int(q_ns),
            "quote_source": "live_ws",
        }

    def _handle_quote(self, msg: dict) -> None:
        quote = self._parse_quote(msg)
        if quote and self.on_quote:
            self.on_quote(quote)

    def _handle_trade(self, msg: dict) -> None:
        symbol = msg.get("S")
        t_ns = _msg_ts_ns(msg.get("t"))
        if not symbol or t_ns is None:
            return
        self.trades_seen += 1
        price = msg.get("p")
        size = msg.get("s")
        try:
            premium = float(price) * float(size) * 100.0
        except (TypeError, ValueError):
            premium = 0.0
        if self.on_trade:
            trade = {
                "symbol": symbol,
                "price": price,
                "size": size,
                "premium": premium,
                "time": t_ns,
                "ns": int(t_ns),
                "codes": msg.get("c") or "",
                "exchange": msg.get("x"),
                "trade_id": None if msg.get("i") in (None, "") else str(msg.get("i")),
                "multi": False,
            }
            if msg.get("_causal_bid") is not None and msg.get("_causal_ask") is not None and msg.get("_causal_quote_ts") is not None:
                trade["causal_bid"] = msg.get("_causal_bid")
                trade["causal_ask"] = msg.get("_causal_ask")
                trade["causal_quote_ts"] = msg.get("_causal_quote_ts")
                trade["causal_quote_received_at"] = msg.get("_causal_quote_received_at")
            self.on_trade(trade)

    def _note(self, status: str, detail: str = "") -> None:
        if self.on_status:
            try:
                self.on_status(status, detail)
            except Exception:
                pass

    def _run(self) -> None:
        backoff = RECONNECT_MIN_S
        while not self._stop.is_set():
            try:
                self._session()
                backoff = RECONNECT_MIN_S
                self.entitlement_blocked = False
                self._entitlement_backoff = ENTITLEMENT_BACKOFF_MIN_S
            except Exception as exc:
                self.connected = False
                self.last_error = _reason(exc)
                self._note("disconnected", self.last_error)
                if is_entitlement_error(self.last_error) or is_entitlement_error(str(exc)):
                    # Free-tier OPRA login returns 409 insufficient subscription.
                    # Do not hot-loop reconnect; REST polling continues.
                    try:
                        from quant_lab.alpaca_tier import mark_free
                        mark_free(self.last_error or str(exc))
                    except Exception:
                        pass
                    self.entitlement_blocked = True
                    wait = self._entitlement_backoff
                    self._entitlement_backoff = min(ENTITLEMENT_BACKOFF_MAX_S, wait * 2.0)
                    self._stop.wait(wait)
                    continue
                self._stop.wait(backoff)
                backoff = min(RECONNECT_MAX_S, backoff * 2.0)

    def _session(self) -> None:
        key = os.environ.get("APCA_API_KEY_ID", "")
        secret = os.environ.get("APCA_API_SECRET_KEY", "")
        if not key or not secret:
            raise RuntimeError("missing_alpaca_keys")
        connect = self._connect or _connect
        pack = self._pack or _pack
        unpack = self._unpack or _unpack
        ws = connect(OPRA_URL)
        self._ws = ws
        try:
            def read():
                raw = ws.recv()
                return unpack(raw)

            def expect(kind: str):
                got = read()
                rows = got if isinstance(got, list) else [got]
                if any(isinstance(m, dict) and m.get("T") == "error" for m in rows):
                    err = next((m for m in rows if isinstance(m, dict) and m.get("T") == "error"), {})
                    code = err.get("code") if isinstance(err, dict) else "unknown"
                    msg = str((err or {}).get("msg") or (err or {}).get("message") or "")
                    if str(code) == "409" or "insufficient" in msg.lower():
                        raise ConnectionError("opra_error_409 insufficient subscription")
                    raise ConnectionError(f"opra_error_{code}")
                if not any(isinstance(m, dict) and m.get("T") == kind for m in rows):
                    raise ConnectionError("opra_handshake")
                return rows

            expect("success")
            with self._lock:
                ws.send_binary(pack({"action": "auth", "key": key, "secret": secret}))
            expect("success")
            with self._lock:
                ws.send_binary(pack({"action": "subscribe", "trades": ["*"]}))
            first = expect("subscription")
            self.connected = True
            self.last_error = ""
            self._reset_subs()
            self._note("connected", "")
            self.allocator.maybe_rotate(force=True)
            self.sync_quotes()
            # 同一批里可能已经带着成交；开头那条回执对应的是成交订阅，不是换报价
            self.handle_messages([m for m in first if not (isinstance(m, dict) and m.get("T") == "subscription")])
            while not self._stop.is_set():
                try:
                    payload = read()
                except Exception as exc:
                    name = type(exc).__name__
                    if "Timeout" in name:
                        try:
                            ws.ping()
                        except Exception:
                            raise
                        self.allocator.maybe_rotate()
                        self.sync_quotes()
                        continue
                    raise
                rows = payload if isinstance(payload, list) else [payload]
                self.handle_messages(rows)
                self.allocator.maybe_rotate()
                self.sync_quotes()
        finally:
            if hasattr(ws, "stats"):
                try:
                    last = ws.stats()
                    self._stats_base["coalesced_quotes"] += int(last.get("coalesced_quotes") or 0)
                    self._stats_base["dropped_quotes"] += int(last.get("dropped_quotes") or 0)
                    self._stats_base["dropped_trades"] += int(last.get("dropped_trades") or 0)
                except Exception:
                    pass
            self.connected = False
            self._ws = None
            self._reset_subs()
            try:
                ws.close()
            except Exception:
                pass


def _connect(url: str):
    # 收数据放在独立进程里，不和画面、轮询线程抢锁；OPRA_READER_PROCESS=0 可退回旧方式。
    if os.environ.get("OPRA_READER_PROCESS", "1").strip().lower() not in {"0", "false", "off"}:
        from quant_lab.opra_reader_proc import ProxyWS

        return ProxyWS(url)
    import websocket

    return websocket.create_connection(url, header=["Content-Type: application/msgpack"], timeout=30)


def _pack(payload: dict) -> bytes:
    import msgpack

    return msgpack.packb(payload)


def _unpack(raw):
    import msgpack

    if isinstance(raw, list):  # 收数据小进程一次交来一批已解析事件或原始帧
        if not raw or isinstance(raw[0], dict):
            return raw
        rows = []
        for frame in raw:
            if isinstance(frame, dict):
                rows.append(frame)
                continue
            got = msgpack.unpackb(frame, raw=False, strict_map_key=False)
            rows.extend(got if isinstance(got, list) else [got])
        return rows
    if isinstance(raw, str):
        raw = raw.encode("utf-8")
    return msgpack.unpackb(raw, raw=False, strict_map_key=False)
