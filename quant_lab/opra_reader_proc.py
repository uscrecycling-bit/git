"""把 Alpaca OPRA 的 websocket 放进独立小进程里收、合并报价、控积压。

看盘主进程里画面线程、轮询线程、HTTP 线程共用一把 Python 解释器锁（GIL），
报价高峰 1.7 万条/秒时，如果把每条原始报价都交给主进程解析入本，主进程会被拖死。

这里在独立子进程里完成：
1. 解析原始 msgpack 帧（不占主进程 GIL）。
2. 短窗口内按合约合并报价：
   - 硬要求：每笔成交之前，该合约最近的一条有效报价必须保留，且排在这笔成交前面。
   - 报价原始时间戳和价量字段原样保留，绝不改时间、绝不补造。
3. 有界积压：超限时先丢可合并的报价；成交绝不悄悄丢，逼不得已丢弃时明确计数。
4. 只转发消息与统计，不解析方向、不写盘、不把钥匙放进环境变量/命令行/日志。

协议（stdin / stdout，4 字节大端长度 + 1 字节类型 + 内容）：
  进 S=发送给 Alpaca  P=ping
  出 B=已解析合并的一批事件+统计（msgpack dict）  F=旧版原始帧列表  O=已连接  E=错误类型名
stdin 关闭（主进程退出）时子进程自己退出。
"""
from __future__ import annotations

from collections import deque
import os
import struct
import subprocess
import sys
import threading
import time

BATCH_S = 0.05
QUOTE_COALESCE_S = 0.50
BATCH_FRAMES = 4000
CONNECT_TIMEOUT_S = 40.0
HEAD = struct.Struct(">IB")
MAX_WAITING_BATCHES = 400
MAX_READER_BACKLOG = 20_000
MAX_PENDING_QUOTES = 5_000
MAX_PROXY_BACKLOG_EVENTS = 25_000
REORDER_NS = 1_500_000_000  # 成交晚到时往回找报价的范围，和方向判断认可的报价时效一致


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    return str(raw).strip().lower() not in {"0", "false", "no", "off"}


def _env_float(name: str, default: float, *, low: float = 0.0, high: float = 60.0) -> float:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return max(low, min(high, float(raw)))
    except ValueError:
        return default


def _env_int(name: str, default: int, *, low: int = 1, high: int = 500_000) -> int:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return max(low, min(high, int(raw)))
    except ValueError:
        return default


def _valid_quote_msg(msg: dict) -> bool:
    if not msg.get("S") or msg.get("t") is None:
        return False
    try:
        bp = float(msg.get("bp"))
        ap = float(msg.get("ap"))
    except (TypeError, ValueError):
        return False
    return bp >= 0.0 and ap > bp


def write_msg(stream, kind: bytes, body: bytes = b"") -> None:
    stream.write(HEAD.pack(len(body), kind[0]) + body)
    stream.flush()


def _exact(stream, n: int) -> bytes:
    out = b""
    while len(out) < n:
        part = stream.read(n - len(out))
        if not part:
            raise EOFError
        out += part
    return out


def read_msg(stream) -> tuple[bytes, bytes]:
    size, kind = HEAD.unpack(_exact(stream, HEAD.size))
    return bytes([kind]), _exact(stream, size) if size else b""


def _msg_ns(value) -> int | None:
    if hasattr(value, "to_unix_nano"):
        return int(value.to_unix_nano())
    return value if isinstance(value, int) and not isinstance(value, bool) else None


class ReaderTimeout(TimeoutError):
    pass


class QuoteCoalescer:
    """Short-window per-contract quote coalescer with strict pre-trade causal barrier.

    Invariants:
    - Before any trade on contract S is emitted, the most recent valid quote for S
      received before that trade MUST be emitted strictly before the trade.
    - When quotes stamped after the trade arrive before it, the newest quote stamped at or
      before the trade is still emitted, even if a later quote had replaced it.
    - Quote timestamps (`t`) and prices (`bp`, `ap`, `bs`, `as`) are NEVER altered.
    - Backlog is strictly bounded (`max_ready`, `max_pending_quotes`): when full,
      coalescable quotes are dropped first; trades are never silently dropped and
      any forced drop increments `dropped_trades`.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        preserve_pre_trade_quote: bool = True,
        max_ready: int = MAX_READER_BACKLOG,
        max_pending_quotes: int = MAX_PENDING_QUOTES,
    ) -> None:
        self.enabled = bool(enabled)
        self.preserve_pre_trade_quote = bool(preserve_pre_trade_quote)
        self.max_ready = max(16, int(max_ready))
        self.max_pending_quotes = max(16, int(max_pending_quotes))
        # Each ready item: (msg, recv_at, is_droppable_quote)
        self.ready: deque[tuple[dict, float, bool]] = deque()
        # Latest un-emitted valid quote per symbol: symbol -> (msg, recv_at)
        self.pending_quotes: dict[str, tuple[dict, float]] = {}
        # Short per-symbol trail, exchange-time ordered: [quote_ns, msg, recv_at, emitted]
        self.recent: dict[str, deque] = {}
        self.coalesced_quotes = 0
        self.dropped_quotes = 0
        self.dropped_trades = 0
        self.has_control = False

    def _shed_ready_quotes(self, need: int = 1) -> int:
        """Drop coalescable quote entries inside `ready` before touching any trade."""
        if not self.ready:
            return 0
        dropped = 0
        kept: deque[tuple[dict, float, bool]] = deque()
        for item in self.ready:
            if dropped < need and item[2]:
                dropped += 1
                self.dropped_quotes += 1
            else:
                kept.append(item)
        self.ready = kept
        return dropped

    def _push_ready(self, msg: dict, recv_at: float, *, droppable_quote: bool = False, control: bool = False) -> None:
        if control:
            self.has_control = True
        if len(self.ready) >= self.max_ready:
            # First drop incoming droppable quote directly.
            if droppable_quote:
                self.dropped_quotes += 1
                return
            # Next shed droppable quotes already sitting in `ready`.
            if self._shed_ready_quotes(max(1, self.max_ready // 20)) == 0:
                # Shed oldest non-control item; count explicitly if it is a trade.
                evicted = None
                for idx, item in enumerate(self.ready):
                    t = item[0].get("T")
                    if t in ("q", "t"):
                        evicted = item
                        del self.ready[idx]
                        break
                if evicted is not None:
                    if evicted[0].get("T") == "t":
                        self.dropped_trades += 1
                    else:
                        self.dropped_quotes += 1
                elif not control:
                    if msg.get("T") == "t":
                        self.dropped_trades += 1
                    else:
                        self.dropped_quotes += 1
                    return
        self.ready.append((msg, recv_at, droppable_quote))

    def _remember(self, sym: str, msg: dict, at: float) -> None:
        ns = _msg_ns(msg.get("t"))
        if ns is None:
            return
        trail = self.recent.get(sym)
        if trail is None:
            trail = self.recent[sym] = deque()
        if trail and ns < trail[-1][0]:  # 交易所时间倒着来的报价很少见：不改变顺序，只补进队列
            i = len(trail)
            while i and trail[i - 1][0] > ns:
                i -= 1
            trail.insert(i, [ns, msg, at, False])
        else:
            trail.append([ns, msg, at, False])
        cutoff = trail[-1][0] - REORDER_NS
        while len(trail) > 1 and trail[1][0] <= cutoff:  # 窗口外只留最近一条
            trail.popleft()

    def _mark_emitted(self, sym: str, msg: dict) -> None:
        for entry in reversed(self.recent.get(sym) or ()):
            if entry[1] is msg:
                entry[3] = True
                return

    def _causal_entry(self, sym: str, trade_ns: int):
        for entry in reversed(self.recent.get(sym) or ()):
            if entry[0] <= trade_ns:
                return entry
        return None

    def feed(self, messages, recv_at: float | None = None) -> None:
        if isinstance(messages, dict):
            messages = [messages]
        at = time.time() if recv_at is None else float(recv_at)
        for msg in messages or ():
            if not isinstance(msg, dict):
                continue
            kind = msg.get("T")
            if kind == "q":
                if not _valid_quote_msg(msg):
                    continue
                if not self.enabled:
                    self._push_ready(msg, at, droppable_quote=True)
                    continue
                sym = msg["S"]
                if sym in self.pending_quotes:
                    self.coalesced_quotes += 1
                    held, ns = _msg_ns(self.pending_quotes[sym][0].get("t")), _msg_ns(msg.get("t"))
                    if held is not None and ns is not None and ns < held:
                        self._remember(sym, msg, at)  # 后到但时间更早：不顶掉更新的，留着给成交回查
                        continue
                elif len(self.pending_quotes) >= self.max_pending_quotes:
                    oldest_sym = next(iter(self.pending_quotes))
                    self.pending_quotes.pop(oldest_sym, None)
                    self.dropped_quotes += 1
                # Keep original msg and original quote timestamp `t` completely untouched.
                self.pending_quotes[sym] = (msg, at)
                self._remember(sym, msg, at)
            elif kind == "t":
                sym = msg.get("S")
                if self.enabled and self.preserve_pre_trade_quote and sym in self.recent:
                    trade_ns = _msg_ns(msg.get("t"))
                    entry = self._causal_entry(sym, trade_ns) if trade_ns is not None else None
                    held = self.pending_quotes.get(sym)
                    if entry is not None and not entry[3] and (held is None or held[0] is not entry[1]):
                        entry[3] = True
                        self._push_ready(entry[1], entry[2], droppable_quote=False)
                if self.enabled and sym and sym in self.pending_quotes:
                    q_msg, q_at = self.pending_quotes.pop(sym)
                    if self.preserve_pre_trade_quote:
                        # Pinned pre-trade quote MUST precede this trade; never treated as droppable.
                        self._mark_emitted(sym, q_msg)
                        self._push_ready(q_msg, q_at, droppable_quote=False)
                    else:
                        # Anti-example fault injection mode only.
                        self.dropped_quotes += 1
                trade_msg = dict(msg)
                trade_ns = _msg_ns(trade_msg.get("t"))
                entry = self._causal_entry(sym, trade_ns) if (sym and trade_ns is not None) else None
                if self.preserve_pre_trade_quote and entry is not None:
                    q_msg = entry[1]
                    trade_msg["_causal_bid"] = q_msg.get("bp")
                    trade_msg["_causal_ask"] = q_msg.get("ap")
                    trade_msg["_causal_quote_ts"] = entry[0]
                    trade_msg["_causal_quote_received_at"] = int(entry[2] * 1_000_000_000) if entry[2] else None
                self._push_ready(trade_msg, at, droppable_quote=False)
            else:
                self._push_ready(msg, at, droppable_quote=False, control=True)

    @property
    def backlog_count(self) -> int:
        return len(self.ready) + len(self.pending_quotes)

    def oldest_buffered_at(self) -> float:
        oldest = 0.0
        if self.ready:
            oldest = self.ready[0][1]
        if self.pending_quotes:
            q_at = next(iter(self.pending_quotes.values()))[1]
            if oldest == 0.0 or q_at < oldest:
                oldest = q_at
        return oldest

    def pop_batch(self, *, flush_quotes: bool, max_items: int = BATCH_FRAMES) -> tuple[list[dict], float, bool]:
        """Pop up to `max_items` events. Returns `(rows, oldest_recv_at, quote_only)`."""
        rows: list[dict] = []
        oldest = 0.0
        has_non_quote = False
        limit = max(1, int(max_items))
        while self.ready and len(rows) < limit:
            msg, at, _ = self.ready.popleft()
            rows.append(msg)
            if oldest == 0.0 or at < oldest:
                oldest = at
            if msg.get("T") != "q":
                has_non_quote = True
        if not self.ready:
            self.has_control = False
        if flush_quotes and self.pending_quotes and len(rows) < limit:
            take = min(len(self.pending_quotes), limit - len(rows))
            for _ in range(take):
                sym = next(iter(self.pending_quotes))
                q_msg, q_at = self.pending_quotes.pop(sym)
                self._mark_emitted(sym, q_msg)
                rows.append(q_msg)
                if oldest == 0.0 or q_at < oldest:
                    oldest = q_at
        return rows, oldest, (bool(rows) and not has_non_quote)


class ProxyWS:
    """和 websocket-client 一样用（recv / send_binary / ping / close），真正的连接在子进程里。

    recv() 返回一批已解析并合并过报价的消息列表（list[dict]）。
    积压超过上限时先丢可合并的报价、不悄悄丢成交，也不因此把一次拥堵放大成重连风暴。
    """

    def __init__(
        self,
        url: str,
        timeout: float = 30.0,
        *,
        coalesce_quotes: bool | None = None,
        quote_coalesce_s: float | None = None,
        preserve_pre_trade_quote: bool | None = None,
        max_backlog_events: int | None = None,
    ):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = dict(os.environ, PYTHONPATH=root + os.pathsep + os.environ.get("PYTHONPATH", ""))
        for name in list(env):  # 钥匙只在登录那一帧里经管道传过去，不留在子进程环境里
            if name.startswith("APCA_"):
                env.pop(name)
        if coalesce_quotes is not None:
            env["OPRA_QUOTE_COALESCE"] = "1" if coalesce_quotes else "0"
        if quote_coalesce_s is not None:
            env["OPRA_QUOTE_COALESCE_MS"] = str(int(round(max(0.0, float(quote_coalesce_s)) * 1000.0)))
        if preserve_pre_trade_quote is not None:
            env["OPRA_PRESERVE_PRE_TRADE_QUOTE"] = "1" if preserve_pre_trade_quote else "0"
        if max_backlog_events is not None:
            env["OPRA_MAX_READER_BACKLOG"] = str(max(16, int(max_backlog_events)))

        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.timeout = timeout
        self.max_backlog_events = (
            max(16, int(max_backlog_events))
            if max_backlog_events is not None
            else _env_int("OPRA_MAX_PROXY_BACKLOG", MAX_PROXY_BACKLOG_EVENTS)
        )
        self._lock = threading.Lock()
        self._cond = threading.Condition()
        # Each entry: (rows_or_frames, oldest_recv_at, quote_only, item_count)
        self._batches: deque[tuple[list, float, bool, int]] = deque()
        self._queued_events = 0
        self._error = ""
        self._coalesced_quotes = 0
        self._reader_dropped_quotes = 0
        self._reader_dropped_trades = 0
        self._proxy_dropped_quotes = 0
        self._proxy_dropped_trades = 0
        self._reader_backlog = 0
        self._last_lag_s = 0.0
        self._last_batch_at = 0.0
        self._proc = subprocess.Popen(
            [sys.executable, "-m", "quant_lab.opra_reader_proc", url],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
            cwd=root,
            creationflags=flags,
        )
        self._ready = threading.Event()
        threading.Thread(target=self._pump, name="opra-reader-pump", daemon=True).start()
        if not self._ready.wait(CONNECT_TIMEOUT_S) or self._error:
            error = self._error or "ConnectTimeout"
            self.close()
            raise ConnectionError(error)

    @property
    def failed(self) -> bool:
        return bool(self._error)

    def _enqueue_batch_unlocked(self, rows: list, oldest_at: float, quote_only: bool) -> None:
        count = len(rows)
        if count <= 0:
            return
        if self._queued_events + count > self.max_backlog_events:
            # First drop incoming quote-only batch if we are already overloaded.
            if quote_only:
                self._proxy_dropped_quotes += count
                return
            # Shed existing quote-only batches from the queue first.
            if self._batches:
                kept: deque[tuple[list, float, bool, int]] = deque()
                for entry in self._batches:
                    if self._queued_events + count > self.max_backlog_events and entry[2]:
                        self._queued_events -= entry[3]
                        self._proxy_dropped_quotes += entry[3]
                    else:
                        kept.append(entry)
                self._batches = kept
            # If still above hard cap, strip pure-quote messages from oldest queued batches,
            # and only as a last resort evict trades with explicit accounting.
            while self._batches and self._queued_events + count > self.max_backlog_events:
                old_rows, old_at, old_qonly, old_n = self._batches.popleft()
                self._queued_events -= old_n
                if old_qonly:
                    self._proxy_dropped_quotes += old_n
                    continue
                trades = 0
                quotes = 0
                for item in old_rows:
                    if isinstance(item, dict) and item.get("T") == "t":
                        trades += 1
                    elif isinstance(item, dict) and item.get("T") == "q":
                        quotes += 1
                self._proxy_dropped_trades += trades
                self._proxy_dropped_quotes += quotes
        self._batches.append((rows, oldest_at, quote_only, count))
        self._queued_events += count
        self._cond.notify()

    def _pump(self) -> None:
        import msgpack

        try:
            while True:
                kind, body = read_msg(self._proc.stdout)
                if kind == b"B":
                    doc = msgpack.unpackb(body, raw=False, strict_map_key=False)
                    rows = doc.get("rows") or []
                    oldest_at = float(doc.get("at") or 0.0)
                    quote_only = bool(doc.get("qo"))
                    with self._cond:
                        self._coalesced_quotes = int(doc.get("c") or 0)
                        self._reader_dropped_quotes = int(doc.get("dq") or 0)
                        self._reader_dropped_trades = int(doc.get("dt") or 0)
                        self._reader_backlog = int(doc.get("b") or 0)
                        self._enqueue_batch_unlocked(rows, oldest_at, quote_only)
                elif kind == b"F":
                    frames = msgpack.unpackb(body, raw=False)
                    now = time.time()
                    with self._cond:
                        self._enqueue_batch_unlocked(frames, now, False)
                elif kind == b"O":
                    self._ready.set()
                elif kind == b"E":
                    with self._cond:
                        self._error = body.decode("utf-8", "replace")[:80]
                        self._cond.notify_all()
                    break
        except Exception:  # noqa: BLE001 - 管道断开就是连接断开
            with self._cond:
                self._error = self._error or "reader_exited"
                self._cond.notify_all()
        self._ready.set()

    def recv(self) -> list:
        end = time.monotonic() + self.timeout
        with self._cond:
            while not self._batches:
                if self._error:
                    raise ConnectionError(self._error) from None
                rem = end - time.monotonic()
                if rem <= 0:
                    raise ReaderTimeout("no_data") from None
                self._cond.wait(min(0.25, rem))
            rows, oldest_at, _, count = self._batches.popleft()
            self._queued_events = max(0, self._queued_events - count)
            if oldest_at > 0.0:
                now = time.time()
                self._last_lag_s = max(0.0, now - oldest_at)
                self._last_batch_at = now
            return rows

    def stats(self) -> dict:
        now = time.time()
        with self._cond:
            queued_lag = 0.0
            if self._batches and self._batches[0][1] > 0.0:
                queued_lag = max(0.0, now - self._batches[0][1])
            # Report the larger of current head-of-queue age and last delivered batch lag
            # (decay last lag if idle > 5s with empty queue).
            last_lag = self._last_lag_s if (self._last_batch_at > 0.0 and now - self._last_batch_at <= 5.0) else 0.0
            lag_s = max(queued_lag, last_lag)
            return {
                "processing_lag_s": round(lag_s, 3),
                "backlog_count": int(self._queued_events + self._reader_backlog),
                "coalesced_quotes": int(self._coalesced_quotes),
                "dropped_quotes": int(self._reader_dropped_quotes + self._proxy_dropped_quotes),
                "dropped_trades": int(self._reader_dropped_trades + self._proxy_dropped_trades),
            }

    def _send(self, kind: bytes, body: bytes = b"") -> None:
        if self._error:
            raise ConnectionError(self._error)
        with self._lock:
            write_msg(self._proc.stdin, kind, body)

    def send_binary(self, body: bytes) -> None:
        self._send(b"S", body)

    def ping(self) -> None:
        self._send(b"P")

    def close(self) -> None:
        with self._cond:
            self._error = self._error or "closed"
            self._cond.notify_all()
        proc = self._proc
        try:
            proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def main(url: str) -> int:
    import msgpack
    import websocket

    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    out_lock = threading.Lock()

    coalesce_enabled = _env_bool("OPRA_QUOTE_COALESCE", True)
    quote_coalesce_s = _env_float("OPRA_QUOTE_COALESCE_MS", QUOTE_COALESCE_S * 1000.0, low=0.0, high=5000.0) / 1000.0
    if quote_coalesce_s <= 0.0:
        coalesce_enabled = False
    preserve_pre_trade = _env_bool("OPRA_PRESERVE_PRE_TRADE_QUOTE", True)
    max_backlog = _env_int("OPRA_MAX_READER_BACKLOG", MAX_READER_BACKLOG)

    def out(kind: bytes, body: bytes = b"") -> None:
        with out_lock:
            write_msg(stdout, kind, body)

    try:
        ws = websocket.create_connection(url, header=["Content-Type: application/msgpack"], timeout=30)
    except Exception as exc:  # noqa: BLE001 - 只回传错误类型
        out(b"E", type(exc).__name__.encode())
        return 1
    out(b"O")

    def control() -> None:
        try:
            while True:
                kind, body = read_msg(stdin)
                if kind == b"S":
                    ws.send_binary(body)
                elif kind == b"P":
                    ws.ping()
        except Exception:  # noqa: BLE001 - 主进程关了，跟着退出
            os._exit(0)

    threading.Thread(target=control, daemon=True).start()
    coalescer = QuoteCoalescer(
        enabled=coalesce_enabled,
        preserve_pre_trade_quote=preserve_pre_trade,
        max_ready=max_backlog,
    )
    gate = threading.Condition()
    done_reading = False

    def sender() -> None:
        last_quote_flush = time.monotonic()
        while True:
            with gate:
                while not coalescer.ready and not coalescer.pending_quotes and not done_reading:
                    gate.wait()
                if done_reading and not coalescer.ready and not coalescer.pending_quotes:
                    return
                immediate = coalescer.has_control or done_reading
            if not immediate:
                time.sleep(BATCH_S)
            now_mono = time.monotonic()
            flush_quotes = done_reading or (not coalesce_enabled) or (now_mono - last_quote_flush >= quote_coalesce_s)
            if flush_quotes:
                last_quote_flush = now_mono
            while True:
                with gate:
                    rows, oldest_at, quote_only = coalescer.pop_batch(
                        flush_quotes=flush_quotes,
                        max_items=BATCH_FRAMES,
                    )
                    if not rows:
                        break
                    packet = {
                        "rows": rows,
                        "c": coalescer.coalesced_quotes,
                        "dq": coalescer.dropped_quotes,
                        "dt": coalescer.dropped_trades,
                        "b": coalescer.backlog_count,
                        "at": oldest_at,
                        "qo": quote_only,
                    }
                try:
                    out(b"B", msgpack.packb(packet, use_bin_type=True))
                except OSError:
                    os._exit(0)
                # Only flush pending_quotes once per cycle.
                flush_quotes = False

    sender_thread = threading.Thread(target=sender, daemon=True)
    sender_thread.start()
    while True:
        try:
            raw = ws.recv()
            if raw in ("", b"") and not ws.connected:
                raise ConnectionError
        except websocket.WebSocketTimeoutException:
            continue  # 主进程自己会按超时发 ping
        except Exception as exc:  # noqa: BLE001
            with gate:
                done_reading = True
                gate.notify_all()
            sender_thread.join(timeout=2.0)
            out(b"E", type(exc).__name__.encode())
            return 1
        if isinstance(raw, str):
            raw = raw.encode("utf-8")
        try:
            decoded = msgpack.unpackb(raw, raw=False, strict_map_key=False)
        except Exception:  # noqa: BLE001
            continue
        recv_at = time.time()
        with gate:
            coalescer.feed(decoded, recv_at=recv_at)
            gate.notify()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
