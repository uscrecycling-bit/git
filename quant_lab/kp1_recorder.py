"""KP1 standalone recorder: option trades, option quotes, and dark-pool prints.

One process, one OPRA connection for trades and quotes. Append-only hourly
JSONL. No UI imports. No network quote backfill. Missing quote → direction unk
(the page still shows ?). Observation only. PRODUCTION_WEIGHT stays 0.0.
"""
from __future__ import annotations

import gc
import os
import queue
import sys
import threading
import time
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import quant_lab.ocim_v3.recording as ocim_recording

from quant_lab.alpaca_data import OFF_EXCHANGE
from quant_lab.kp1_io import (
    ET,
    HourlyAppender,
    dark_event_key,
    iter_stream_records,
    load_event_keys,
    now_et,
)
from quant_lab.kp1_quotes import DEFAULT_QUOTE_CAP, QuoteCache
from quant_lab.live_monitor import dark_pool_large_order_threshold, dark_pool_unusual_threshold
from quant_lab.live_nbbo import quote_tape_event
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT
from quant_lab.ocim_v3.recording import build_record, parse_contract

_ORIG_SESSION_DATE = ocim_recording.session_date_utc_ns
_ORIG_PARSE_CONTRACT = ocim_recording.parse_contract


@lru_cache(maxsize=8192)
def _session_date_for_second(sec: int):
    return _ORIG_SESSION_DATE(sec * 1_000_000_000)


def _cached_session_date(ns):
    if ns is None:
        return None
    try:
        return _session_date_for_second(int(ns) // 1_000_000_000)
    except Exception:
        return _ORIG_SESSION_DATE(ns)


@lru_cache(maxsize=8192)
def _cached_parse_contract(symbol: str):
    return _ORIG_PARSE_CONTRACT(symbol)


def _parse_contract_cached(symbol: str):
    return dict(_cached_parse_contract(str(symbol)))


# Same outputs as recording.py, without a pandas Timestamp on every trade.
ocim_recording.session_date_utc_ns = _cached_session_date
ocim_recording.parse_contract = _parse_contract_cached
from quant_lab.option_flow import BIG as OPTION_DISPLAY_MIN
from quant_lab.option_sides import direction as option_direction

assert PRODUCTION_WEIGHT == 0.0

FORBIDDEN_IMPORTS = (
    "scripts.live_window",
    "live_window",
    "quant_lab.live_flow_view",
    "live_flow_view",
    "quant_lab.live_tape",
    "live_tape",
)
MEMORY_CAP_BYTES = int(0.7 * 1024 * 1024 * 1024)
DARK_MIN = dark_pool_large_order_threshold()
DARK_ULTRA = dark_pool_unusual_threshold()


def rss_bytes() -> int:
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports kilobytes; macOS reports bytes.
        if sys.platform == "darwin":
            return int(usage)
        return int(usage) * 1024
    except Exception:
        pass
    try:
        with open("/proc/self/statm", encoding="utf-8") as fh:
            pages = int(fh.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE")
    except Exception:
        return 0


def current_rss_bytes() -> int:
    try:
        with open("/proc/self/statm", encoding="utf-8") as fh:
            pages = int(fh.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE")
    except Exception:
        return rss_bytes()


def assert_no_ui_imports() -> None:
    for name in FORBIDDEN_IMPORTS:
        if name in sys.modules:
            raise RuntimeError(f"KP1 must not import UI module {name}")


class Kp1Recorder:
    def __init__(
        self,
        root: str | Path,
        *,
        quote_cap: int = DEFAULT_QUOTE_CAP,
        quiesce_s: float = 2.0,
        fsync_every: int = 64,
        record_all_option_trades: bool = True,
    ):
        assert_no_ui_imports()
        gc.set_threshold(50_000, 50, 50)
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.quotes = QuoteCache(cap=quote_cap)
        self.io = HourlyAppender(self.root, quiesce_s=quiesce_s, fsync_every=fsync_every)
        self.record_all_option_trades = bool(record_all_option_trades)
        self._lock = threading.Lock()
        self._seen_trades: set[str] = set()
        self._seen_quotes: set[str] = set()
        self._seen_dark: set[str] = set()
        self._occurrence: dict[tuple, int] = {}
        self.trades_written = 0
        self.quotes_written = 0
        self.dark_written = 0
        self.duplicates = 0
        self.missing_quote = 0
        self.queue_blocks = 0
        self._in_q: queue.Queue = queue.Queue(maxsize=20_000)
        self._build_stop = threading.Event()
        self._build_thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._seal_thread: threading.Thread | None = None
        self.recovered = self.io.recover_all()
        self._reload_keys()
        self._start_builder()

    def _reload_keys(self) -> None:
        today = now_et().date().isoformat()
        self._seen_trades = load_event_keys(self.root, "ocim01", today)
        self._seen_quotes = load_event_keys(self.root, "nbbo_quotes", today)
        self._seen_dark = load_event_keys(self.root, "dark", today)
        self._occurrence = {}
        for row in iter_stream_records(self.root, "ocim01", today):
            try:
                occ_key = (
                    str(row.get("symbol") or ""),
                    int(row.get("execution_ts") or 0),
                    float(row.get("price") or 0.0),
                    float(row.get("size") or 0.0),
                    str(row.get("exchange") or ""),
                    str(row.get("trade_id") or ""),
                )
            except (TypeError, ValueError):
                continue
            prev = self._occurrence.get(occ_key, 0)
            self._occurrence[occ_key] = max(prev, int(row.get("occurrence_index") or 0) + 1)

    def start_background(self) -> None:
        if self._seal_thread and self._seal_thread.is_alive():
            return
        self._stop.clear()
        self._seal_thread = threading.Thread(target=self._seal_loop, name="kp1-seal", daemon=True)
        self._seal_thread.start()

    def _seal_loop(self) -> None:
        while not self._stop.wait(0.5):
            try:
                self.io.freeze_finished_hours()
                self.io.seal_ready()
                self._enforce_memory()
            except Exception:
                pass

    def _enforce_memory(self) -> None:
        rss = current_rss_bytes()
        if rss <= MEMORY_CAP_BYTES:
            return
        # Evict oldest quotes first; recording of trades continues.
        while len(self.quotes) > max(1, self.quotes.cap // 4) and current_rss_bytes() > MEMORY_CAP_BYTES:
            if not self.quotes._order:
                break
            old_key, _ = self.quotes._order.popitem(last=False)
            self.quotes.evicted += 1
            hist = self.quotes._by_symbol.get(old_key[0])
            if hist:
                try:
                    hist.remove(old_key[1])
                except ValueError:
                    pass

    def on_quote(self, event: dict) -> bool:
        received = event.get("received_at")
        if received is None:
            received = time.time_ns()
        packed = self.quotes.put({**event, "received_at": received})
        if packed is None:
            return False
        row = quote_tape_event(
            packed["symbol"],
            packed["bid"],
            packed["ask"],
            packed["quote_ts"],
            bid_size=packed.get("bid_size"),
            ask_size=packed.get("ask_size"),
            received_at=packed.get("received_at"),
            quote_source=packed.get("quote_source") or "ws",
        )
        if not row:
            return False
        key = str(row["event_key"])
        with self._lock:
            if key in self._seen_quotes:
                self.duplicates += 1
                return False
            self._seen_quotes.add(key)
        self.io.append("nbbo_quotes", row, packed["quote_ts"])
        self.quotes_written += 1
        return True

    def on_trade(self, event: dict) -> dict | None:
        symbol = str(event.get("symbol") or "")
        if not symbol:
            return None
        exec_ns = event.get("execution_ts", event.get("ns", event.get("time")))
        try:
            exec_ns = int(exec_ns)
            price = float(event.get("price"))
            size = float(event.get("size"))
        except (TypeError, ValueError):
            return None
        received = event.get("received_at")
        if received is None:
            received = time.time_ns()
        received = int(received)
        arrived = event.get("_arrived")
        trade_id = event.get("trade_id")
        exchange = event.get("exchange")
        source = event.get("source") or "live_8765"
        sequence = event.get("sequence")
        occ_key = (symbol, exec_ns, price, size, str(exchange or ""), str(trade_id or ""))
        with self._lock:
            occurrence = self._occurrence.get(occ_key, 0)
            self._occurrence[occ_key] = occurrence + 1
        quote = self.quotes.usable_for_direction(symbol, exec_ns, received)
        spec = _parse_contract_cached(symbol)
        right = spec.get("right") or event.get("right") or ""
        if quote is None:
            self.missing_quote += 1
            bid = ask = bid_size = ask_size = quote_ts = quote_received = None
            quote_source = "none"
            side = "unk"
        else:
            bid, ask, quote_ts = quote["bid"], quote["ask"], quote["quote_ts"]
            bid_size, ask_size = quote.get("bid_size"), quote.get("ask_size")
            quote_received = quote.get("received_at")
            quote_source = quote.get("quote_source") or "ws"
            side = option_direction(
                str(right),
                price,
                exec_ns,
                [bid, ask, quote_ts],
                quote_received_at=quote_received,
                trade_received_at=received,
            )
        rec = build_record(
            source=source,
            symbol=symbol,
            price=price,
            size=size,
            execution_ts=exec_ns,
            received_at=received,
            condition=event.get("condition", event.get("codes")),
            exchange=exchange,
            trade_id=trade_id,
            bid=bid,
            ask=ask,
            bid_size=bid_size,
            ask_size=ask_size,
            quote_ts=quote_ts,
            occurrence_index=occurrence,
            sequence=sequence,
            quote_received_at=quote_received,
            trade_received_at=received,
            display_min=OPTION_DISPLAY_MIN,
        )
        rec["side"] = side or "unk"
        rec["quote_source"] = quote_source
        rec["quote_lag_ms"] = None if quote_ts is None else int(round((int(quote_ts) - int(exec_ns)) / 1_000_000.0))
        rec["production_weight"] = PRODUCTION_WEIGHT
        key = str(rec.get("event_key") or "")
        with self._lock:
            if key in self._seen_trades:
                self.duplicates += 1
                return None
            self._seen_trades.add(key)
        self.io.append("ocim01", rec, exec_ns, arrived=arrived)
        self.trades_written += 1
        return rec

    def on_dark(self, event: dict) -> dict | None:
        ticker = str(event.get("ticker") or event.get("symbol") or "")
        exchange = str(event.get("exchange") or event.get("x") or "")
        try:
            ns = int(event.get("ns") or event.get("execution_ts"))
            price = float(event.get("price"))
            size = float(event.get("size"))
        except (TypeError, ValueError):
            return None
        money = float(event.get("money") or price * size)
        if exchange and exchange != OFF_EXCHANGE:
            return None
        if money < DARK_MIN:
            return None
        stamp = datetime.fromtimestamp(ns / 1_000_000_000, tz=ET)
        row = {
            "ticker": ticker,
            "ns": ns,
            "time": stamp.strftime("%H:%M:%S"),
            "price": price,
            "size": size,
            "money": money,
            "when": event.get("when") or "",
            "side": "unk",
            "q": None,
            "prev": None,
            "prev_ns": None,
            "tick_side": None,
            "quote_source": "none",
            "quote_ts": None,
            "quote_age_s": None,
            "close_ref": None,
            "last_tick_dir": None,
            "dir_source": None,
            "dir_confidence": None,
            "ultra": bool(money >= DARK_ULTRA),
            "conditions": list(event.get("conditions") or event.get("condition") or []),
            "exchange": exchange or OFF_EXCHANGE,
            "trade_id": "" if event.get("trade_id") in (None, "") else str(event.get("trade_id")),
        }
        # Dark SIP NBBO is a different feed; KP1 does not wait for a backfill.
        # If the caller already attached a causal stock quote, use it; else '?'.
        q = event.get("q")
        if isinstance(q, (list, tuple)) and len(q) >= 3 and q[0] and q[1] and q[2] is not None:
            try:
                if int(q[2]) <= ns and float(q[0]) > 0 and float(q[1]) > float(q[0]):
                    row["q"] = [float(q[0]), float(q[1]), int(q[2])]
                    row["quote_ts"] = int(q[2])
                    row["quote_source"] = event.get("quote_source") or "ws"
                    mid = (float(q[0]) + float(q[1])) / 2.0
                    if price > mid:
                        row["side"] = "BUY"
                    elif price < mid:
                        row["side"] = "SELL"
                    else:
                        row["side"] = "unk"
            except (TypeError, ValueError):
                row["side"] = "unk"
        key = dark_event_key(row)
        row["event_key"] = key
        with self._lock:
            if key in self._seen_dark:
                self.duplicates += 1
                return None
            self._seen_dark.add(key)
        self.io.append("dark", row, ns)
        self.dark_written += 1
        return row

    def _start_builder(self) -> None:
        if self._build_thread and self._build_thread.is_alive():
            return
        self._build_stop.clear()
        self._build_thread = threading.Thread(target=self._build_loop, name="kp1-build", daemon=True)
        self._build_thread.start()

    def _build_loop(self) -> None:
        while not self._build_stop.is_set() or not self._in_q.empty():
            try:
                event = self._in_q.get(timeout=0.05)
            except queue.Empty:
                continue
            try:
                self.on_trade(event)
            finally:
                self._in_q.task_done()

    def submit_trade(self, event: dict) -> None:
        """Socket/feed entry. Bounded queue; blocks briefly if full, never drops."""
        payload = dict(event)
        payload["_arrived"] = time.perf_counter()
        while True:
            try:
                self._in_q.put(payload, timeout=0.05)
                return
            except queue.Full:
                self.queue_blocks += 1

    def ingest(self, event: dict) -> None:
        kind = str(event.get("kind") or event.get("T") or "").lower()
        if kind in {"quote", "q"}:
            self.on_quote(event)
        elif kind in {"dark", "dark_pool"}:
            self.on_dark(event)
        else:
            self.submit_trade(event)

    def flush(self) -> None:
        deadline = time.time() + 180
        while time.time() < deadline and not self._in_q.empty():
            time.sleep(0.001)
        self._in_q.join()
        self.io.flush()

    def close(self) -> None:
        self.flush()
        self._build_stop.set()
        if self._build_thread is not None:
            self._build_thread.join(timeout=5.0)
        self._stop.set()
        if self._seal_thread is not None:
            self._seal_thread.join(timeout=2.0)
        self.io.flush()
        self.io.freeze_finished_hours()
        self.io.close()

    def stats(self) -> dict:
        return {
            "trades_written": self.trades_written,
            "quotes_written": self.quotes_written,
            "dark_written": self.dark_written,
            "duplicates": self.duplicates,
            "missing_quote": self.missing_quote,
            "queue_blocks": self.queue_blocks,
            "quote_cache": len(self.quotes),
            "quote_evicted": self.quotes.evicted,
            "rss_bytes": current_rss_bytes(),
            "production_weight": PRODUCTION_WEIGHT,
        }
