"""Glue OPRA live quotes, slot allocation, and REST backfill onto Tape.

Observation only. PRODUCTION_WEIGHT stays 0.0. Unresolved direction stays unk.
"""
from __future__ import annotations

import threading
import time

import pandas as pd

from quant_lab.live_nbbo import QUOTE_HISTORY_MAX, append_quote_history, quote_valid_for_direction, ticker_of_contract
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT
from quant_lab.opra_live_stream import OpraLiveStream, ws_enabled
from quant_lab.option_quote_backfill import (
    DEFAULT_PENDING_MAX,
    SOURCE_LIVE_WS,
    SOURCE_NONE,
    QuoteBackfillService,
    lag_tolerance_ms,
    pending_wait_ms,
    quote_lag_ms,
    short_quote_source,
    usable_for_direction,
    watchlist_ticker,
)
from quant_lab.quote_slot_allocator import (
    QuoteSlotAllocator,
    is_large_order,
    large_order_floor,
    slot_budget,
)

assert PRODUCTION_WEIGHT == 0.0

QUOTE_RING_MAX_CONTRACTS = 2500
QUOTE_WATCH_MAX = 2500
QUOTE_WATCH_IDLE_NS = 15 * 60 * 1_000_000_000  # drop a watched contract after 15 idle minutes
QUOTE_PRUNE_EVERY_S = 10.0  # 清点报价本要扫全部合约，不能每来一条报价就做一次
COVERAGE_RING = 20_000
DISPLAY_FRESH_RING = 8_000
ROLLING_FRESH_NS = 30 * 60 * 1_000_000_000
OVERFLOW_POLL_MAX = 400
OVERFLOW_POLL_GAP_S = 1.0
COMBO_GROUP_NS = 5_000_000  # 5 ms, same pairing window as combo grouping
COMBO_GROUP_MAX = 400


class LiveQuoteEngine:
    def __init__(self, tape):
        self.tape = tape
        self.allocator = QuoteSlotAllocator(budget=slot_budget())
        self.backfill = QuoteBackfillService(on_result=self._on_backfill)
        self.stream = OpraLiveStream(
            self.allocator,
            on_trade=self._on_ws_trade,
            on_quote=self._on_ws_quote,
            on_quotes=self._on_ws_quotes,
            on_status=self._on_ws_status,
        )
        self._lock = threading.Lock()
        self.recorded_n = 0
        self.live_covered_n = 0
        self.backfill_covered_n = 0
        self._seen_keys: set[str] = set()
        self._seen_order: list[str] = []
        self._pending: dict[str, dict] = {}
        self._pending_lock = threading.Lock()
        self._flush_stop = threading.Event()
        self._next_prune_at = 0.0
        self._flush_thread: threading.Thread | None = None
        self.started = False
        self.coverage_ws = 0
        self.coverage_rest = 0
        self.coverage_none = 0
        self.display_n = 0
        self.display_fresh_n = 0
        self._display_seen: set[str] = set()
        self._display_order: list[str] = []
        self._rolling_fresh: list[tuple[int, bool]] = []
        self._combo_groups: dict[tuple, list[str]] = {}
        self._combo_group_order: list[tuple] = []
        self._overflow_poll_at = 0.0
        self.overflow_poll_n = 0

    def start(self) -> None:
        if self.started:
            return
        self.started = True
        self.backfill.start()
        self._flush_stop.clear()
        self._flush_thread = threading.Thread(target=self._flush_loop, name="option-quote-pending", daemon=True)
        self._flush_thread.start()
        if ws_enabled():
            self.stream.start()

    def stop(self) -> None:
        self._flush_stop.set()
        self.flush_pending(force=True)
        self.stream.stop()
        self.backfill.stop()

    def hold_pending(self, trade: dict, *, ns: int, premium: float, received_at: int) -> None:
        symbol = str(trade.get("symbol") or "")
        price, size = trade.get("price"), trade.get("size")
        if not symbol or price is None or size is None:
            return
        key = f"{symbol}|{int(ns)}|{float(price):.8f}|{int(float(size))}"
        item = {
            "key": key,
            "trade": dict(trade),
            "ns": int(ns),
            "premium": float(premium or 0.0),
            "received_at": int(received_at),
            "held_at": time.time(),
        }
        with self._pending_lock:
            if key in self._pending:
                return
            if len(self._pending) >= DEFAULT_PENDING_MAX:
                # Fail open: write the oldest pending trade with no quote rather than drop it.
                oldest_key = min(self._pending, key=lambda k: self._pending[k]["held_at"])
                oldest = self._pending.pop(oldest_key)
                self._write_complete(oldest, quote=None, source=SOURCE_NONE)
            self._pending[key] = item
        self.backfill.enqueue({
            "symbol": symbol, "ns": int(ns), "price": float(price), "size": float(size),
            "premium": float(premium or 0.0),
        })
        ticker = trade.get("ticker") or ticker_of_contract(symbol)
        self.allocator.note_trade(
            symbol,
            premium=float(premium or 0.0),
            trade_ns=int(ns),
            big=is_large_order(symbol, float(premium or 0.0), ticker),
            combo=bool(trade.get("multi")),
            ticker=ticker,
        )
        self._note_combo_leg(trade, symbol, int(ns), float(premium or 0.0), ticker)

    def flush_pending(self, *, force: bool = False) -> int:
        now = time.time()
        limit = pending_wait_ms() / 1000.0
        due = []
        with self._pending_lock:
            for key, item in list(self._pending.items()):
                if force or (now - item["held_at"]) >= limit:
                    due.append(self._pending.pop(key))
        for item in due:
            self._write_complete(item, quote=None, source=SOURCE_NONE)
        return len(due)

    def _flush_loop(self) -> None:
        while not self._flush_stop.wait(0.05):
            try:
                self.flush_pending()
            except Exception:
                pass

    def _write_complete(self, item: dict, *, quote: dict | None, source: str) -> None:
        tape = self.tape
        trade = dict(item["trade"])
        trade["time"] = item["ns"]
        trade["premium"] = item["premium"]
        source = short_quote_source(source if quote else SOURCE_NONE)
        bid = ask = q_ns = None
        lag = None
        usable = False
        if quote is None:
            captured = tape.captured_trade_quote(
                trade.get("symbol"), item["ns"], trade.get("price"), trade.get("size")
            ) if hasattr(tape, "captured_trade_quote") else None
            if captured:
                quote = {"bid": captured[0], "ask": captured[1], "quote_ts": captured[2], "quote_source": "ws"}
                source = SOURCE_LIVE_WS
        if quote and quote.get("bid") is not None and quote.get("ask") is not None and quote.get("quote_ts") is not None:
            bid, ask, q_ns = float(quote["bid"]), float(quote["ask"]), int(quote["quote_ts"])
            lag = quote_lag_ms(item["ns"], q_ns)
            usable = quote_valid_for_direction(bid, ask, q_ns, item["ns"])
            source = short_quote_source(quote.get("quote_source") or source)
        # One write. Direction uses the quote only inside the lag gate.
        if hasattr(tape, "ocim01") and tape.ocim01 is not None:
            try:
                from quant_lab.ocim_v3.recording import build_record
                rec = build_record(
                    source="live_8765",
                    symbol=trade.get("symbol"),
                    price=trade.get("price"),
                    size=trade.get("size"),
                    execution_ts=item["ns"],
                    received_at=item["received_at"],
                    condition=trade.get("codes"),
                    exchange=trade.get("exchange"),
                    trade_id=trade.get("trade_id"),
                    bid=bid if usable or source == "ws" else None,
                    ask=ask if usable or source == "ws" else None,
                    quote_ts=q_ns if usable or source == "ws" else None,
                    display_min=200_000.0,
                )
                rec["quote_source"] = source if quote else SOURCE_NONE
                rec["quote_lag_ms"] = lag
                rec["bid"] = bid
                rec["ask"] = ask
                rec["quote_ts"] = q_ns
                side = "unk"
                if usable and hasattr(tape, "_record_side"):
                    side = tape._record_side(trade.get("symbol"), trade, item["ns"], bid, ask, q_ns, True)
                    # Rest quotes inside the lag gate may sit after the trade; classify on price vs bid/ask.
                    if side == "unk" and bid is not None and ask is not None and ask > bid:
                        where = (float(trade.get("price")) - bid) / (ask - bid)
                        right = ""
                        try:
                            from quant_lab import option_flow as of
                            matched = of.OCC.match(str(trade.get("symbol") or ""))
                            right = matched[3] if matched else ""
                        except Exception:
                            right = ""
                        if abs(where - 0.5) < 0.1:
                            side = "mid"
                        elif where >= 0.5:
                            side = "bull" if right == "C" else "bear"
                        else:
                            side = "bear" if right == "C" else "bull"
                rec["side"] = side if usable else "unk"
                tape.ocim01.upsert(rec)
                tape._ocim01_dirty = True
            except Exception:
                pass
        self.note_recorded_trade(
            {"symbol": trade.get("symbol"), "ns": item["ns"], "price": trade.get("price"),
             "size": trade.get("size"), "premium": item["premium"]},
            live_quote=source == "ws",
            quote_source=source if quote else SOURCE_NONE,
        )

    def refresh_context(self) -> None:
        tape = self.tape
        spots = {}
        try:
            for ticker, path in (tape.paths or {}).items():
                if len(path):
                    spots[str(ticker)] = float(path.iloc[-1])
        except Exception:
            spots = {}
        try:
            root_of = tape.snapshot_names()[2]
        except Exception:
            root_of = {}
        self.allocator.set_context(day=getattr(tape, "opt_day", None), spots=spots, root_of=root_of)
        self._restore_big_contracts(tape)
        seeds = []
        try:
            seeds.extend(list(getattr(tape, "prewarmed", ()) or ()))
            seeds.extend(list(getattr(tape, "quote_watch", ()) or ()))
        except Exception:
            pass
        if seeds:
            self.allocator.seed(seeds)

    def _restore_big_contracts(self, tape) -> None:
        """把当天已经显示的大单合约交给名额分配；笔数没变就不重算。"""
        try:
            store = tape.options
            sign = (getattr(tape, "opt_day", None), len(store.rows))
            if sign == getattr(self, "_big_sign", None):
                return
            self._big_sign = sign
            money: dict[str, float] = {}
            for row in store.all():
                symbol = row.get("symbol")
                if symbol and not row.get("_companion"):
                    money[symbol] = money.get(symbol, 0.0) + float(row.get("money") or 0.0)
            self.allocator.restore_big(money)
        except Exception:  # noqa: BLE001 - 恢复不了就照旧，由新成交慢慢补
            pass

    def rotate_and_sync(self) -> None:
        self.refresh_context()
        alloc = self.allocator.maybe_rotate()
        if alloc.rotated:
            try:
                print(
                    f"quote slots {alloc.slots_used}/{alloc.budget} rotated {alloc.rotated}",
                    flush=True,
                )
            except Exception:
                pass
        if self.stream.connected:
            self.stream.sync_quotes()

    def poll_overflow_rest(self, snap_fn, *, budget: int = OVERFLOW_POLL_MAX) -> int:
        """REST-poll contracts just outside the websocket slot set. Never runs on the trade hot path."""
        now = time.monotonic()
        if now - self._overflow_poll_at < OVERFLOW_POLL_GAP_S:
            return 0
        self._overflow_poll_at = now
        names = self.allocator.overflow_candidates(limit=max(1, min(int(budget), OVERFLOW_POLL_MAX)))
        if not names or snap_fn is None:
            return 0
        polled = 0
        for i in range(0, len(names), 100):
            batch = names[i:i + 100]
            try:
                snap_fn(batch)
                polled += len(batch)
            except Exception:
                break
        self.overflow_poll_n += polled
        return polled

    def note_displayed_rows(self, rows) -> None:
        """Count displayed large orders and whether each had a causal 0–1.5 s quote."""
        tape = self.tape
        for row in rows or ():
            if not isinstance(row, dict):
                continue
            symbol = str(row.get("symbol") or "")
            ns = row.get("ns")
            price, size = row.get("price"), row.get("size")
            if not symbol or ns is None or price is None or size is None:
                continue
            ticker = row.get("ticker") or ticker_of_contract(symbol)
            money = row.get("money", row.get("premium"))
            try:
                money_f = float(money) if money is not None else float(price) * float(size) * 100.0
            except (TypeError, ValueError):
                continue
            if money_f < large_order_floor(symbol, ticker):
                continue
            try:
                ns_i = int(ns)
            except (TypeError, ValueError):
                continue
            key = f"{symbol}|{ns_i}|{float(price):.8f}|{int(float(size))}"
            q = row.get("q") or [None, None, None]
            bid = q[0] if len(q) > 0 else None
            ask = q[1] if len(q) > 1 else None
            q_ns = q[2] if len(q) > 2 else None
            fresh = bool(quote_valid_for_direction(bid, ask, q_ns, ns_i))
            with self._lock:
                if key in self._display_seen:
                    continue
                self._display_seen.add(key)
                self._display_order.append(key)
                self.display_n += 1
                if fresh:
                    self.display_fresh_n += 1
                self._rolling_fresh.append((ns_i, fresh))
                while len(self._display_order) > DISPLAY_FRESH_RING:
                    old = self._display_order.pop(0)
                    self._display_seen.discard(old)
                clock = ns_i
                market_ns = int(getattr(tape, "market_ns", 0) or 0)
                if market_ns:
                    clock = max(clock, market_ns)
                cutoff = clock - ROLLING_FRESH_NS
                while self._rolling_fresh and self._rolling_fresh[0][0] < cutoff:
                    self._rolling_fresh.pop(0)
                if len(self._rolling_fresh) > DISPLAY_FRESH_RING:
                    self._rolling_fresh = self._rolling_fresh[-DISPLAY_FRESH_RING:]

    def _note_combo_leg(self, trade: dict, symbol: str, ns: int, premium: float, ticker: str | None) -> None:
        multi = bool(trade.get("multi"))
        if not multi:
            try:
                from quant_lab.ocim_v3.recording import parse_condition_flags
                multi = bool(parse_condition_flags(trade.get("codes")).get("multi_leg"))
            except Exception:
                multi = False
        if not multi:
            return
        name = str(ticker or ticker_of_contract(symbol) or "")
        bucket = int(ns) // COMBO_GROUP_NS
        key = (name, bucket)
        legs = self._combo_groups.get(key)
        if legs is None:
            legs = []
            self._combo_groups[key] = legs
            self._combo_group_order.append(key)
            while len(self._combo_group_order) > COMBO_GROUP_MAX:
                old = self._combo_group_order.pop(0)
                self._combo_groups.pop(old, None)
        if symbol not in legs:
            legs.append(symbol)
        if len(legs) >= 2:
            self.allocator.note_combo_legs(legs, trade_ns=int(ns), premium=float(premium or 0.0), ticker=name)

    def note_recorded_trade(self, trade: dict, *, live_quote: bool, quote_source: str = "") -> None:
        symbol = str(trade.get("symbol") or "")
        ns = trade.get("ns", trade.get("execution_ts", trade.get("time")))
        price, size = trade.get("price"), trade.get("size")
        if not symbol or ns is None or price is None or size is None:
            return
        try:
            ns_i = int(ns)
        except (TypeError, ValueError):
            return
        key = f"{symbol}|{ns_i}|{float(price):.8f}|{int(float(size))}"
        premium = trade.get("premium", trade.get("money"))
        if premium is None:
            try:
                premium = float(price) * float(size) * 100.0
            except (TypeError, ValueError):
                premium = 0.0
        ticker = trade.get("ticker") or ticker_of_contract(symbol)
        big = is_large_order(symbol, float(premium or 0.0), ticker)
        self.allocator.note_trade(
            symbol,
            premium=float(premium or 0.0),
            trade_ns=ns_i,
            big=big,
            combo=bool(trade.get("multi")),
            ticker=ticker,
        )
        self._note_combo_leg(trade, symbol, ns_i, float(premium or 0.0), ticker)
        with self._lock:
            if key in self._seen_keys:
                return
            self._seen_keys.add(key)
            self._seen_order.append(key)
            self.recorded_n += 1
            src = short_quote_source(quote_source if live_quote or quote_source else SOURCE_NONE)
            if live_quote or src == "ws":
                self.live_covered_n += 1
                self.coverage_ws += 1
            elif src == "rest":
                self.backfill_covered_n += 1
                self.coverage_rest += 1
            else:
                self.coverage_none += 1
            while len(self._seen_order) > COVERAGE_RING:
                old = self._seen_order.pop(0)
                self._seen_keys.discard(old)
        if not live_quote and short_quote_source(quote_source) == SOURCE_NONE and not self.started:
            self.backfill.enqueue({
                "symbol": symbol,
                "ns": ns_i,
                "price": float(price),
                "size": float(size),
                "premium": float(premium or 0.0),
                "ticker": trade.get("ticker") or ticker_of_contract(symbol),
            })

    def coverage_stats(self) -> dict:
        with self._lock:
            n = int(self.recorded_n)
            live_n = int(self.live_covered_n)
            back_n = int(self.backfill_covered_n)
        live_pct = round(100.0 * live_n / n, 2) if n else None
        back_pct = round(100.0 * back_n / n, 2) if n else None
        covered = live_n + back_n
        pct = round(100.0 * covered / n, 2) if n else None
        none_n = max(0, n - covered)
        slots = self.allocator.stats()
        back = self.backfill.snapshot_stats()
        with self._pending_lock:
            pending_n = len(self._pending)
        with self._lock:
            display_n = int(self.display_n)
            display_fresh = int(self.display_fresh_n)
            rolling = list(self._rolling_fresh)
        display_pct = round(100.0 * display_fresh / display_n, 2) if display_n else None
        roll_n = len(rolling)
        roll_fresh = sum(1 for _ns, fresh in rolling if fresh)
        roll_pct = round(100.0 * roll_fresh / roll_n, 2) if roll_n else None
        reader = self.stream.reader_stats() if hasattr(self.stream, "reader_stats") else {
            "processing_lag_s": 0.0,
            "backlog_count": 0,
            "coalesced_quotes": 0,
            "dropped_quotes": 0,
            "dropped_trades": 0,
        }
        subs = self.stream.quote_subscription_stats() if hasattr(self.stream, "quote_subscription_stats") else {}
        return {
            **slots,
            **back,
            **subs,
            "live_quote_coverage_pct": live_pct,
            "backfill_coverage_pct": back_pct,
            "option_quote_coverage": pct,
            "coverage_total_pct": pct,
            "coverage_ws": int(self.coverage_ws),
            "coverage_rest": int(self.coverage_rest),
            "coverage_none": int(none_n),
            "coverage_by_source": {"ws": int(self.coverage_ws), "rest": int(self.coverage_rest), "none": int(none_n)},
            "pending_quotes": pending_n,
            "option_quote_coverage_n": n,
            "option_quote_coverage_covered": covered,
            "coverage_alert": bool(pct is not None and pct < 100.0),
            "ws_connected": bool(self.stream.connected),
            "ws_trades_seen": int(self.stream.trades_seen),
            "ws_quotes_seen": int(self.stream.quotes_seen),
            "processing_lag_s": float(reader.get("processing_lag_s") or 0.0),
            "backlog_count": int(reader.get("backlog_count") or 0),
            "coalesced_quotes": int(reader.get("coalesced_quotes") or 0),
            "dropped_quotes": int(reader.get("dropped_quotes") or 0),
            "dropped_trades": int(reader.get("dropped_trades") or 0),
            "lag_tolerance_ms": lag_tolerance_ms(),
            "slots_by_category": dict(slots.get("slots_by_category") or {}),
            "displayed_large_n": display_n,
            "displayed_large_fresh_n": display_fresh,
            "displayed_large_fresh_quote_pct": display_pct,
            "displayed_large_fresh_quote_pct_30m": roll_pct,
            "displayed_large_n_30m": roll_n,
            "displayed_large_fresh_n_30m": roll_fresh,
            "overflow_poll_n": int(self.overflow_poll_n),
        }

    def _on_ws_status(self, status: str, detail: str) -> None:
        health = getattr(self.tape, "health", None)
        if health is None:
            return
        try:
            if status == "connected":
                health.note_ok("opra_quotes", source="ws")
                health.note_ok("opra_trades", source="ws")
            elif status == "disconnected":
                health.note_error("opra_quotes", detail or status, source="ws")
                health.note_error("opra_trades", detail or status, source="ws")
            elif status == "error":
                if hasattr(health, "note_warning"):
                    health.note_warning("opra_quotes", detail or status)
                else:
                    health.note_error("opra_quotes", detail or status)
        except Exception:
            pass

    def _on_ws_quote(self, quote: dict) -> None:
        self._on_ws_quotes([quote])

    def _on_ws_quotes(self, quotes: list[dict]) -> None:
        tape = self.tape
        recv_ns = time.time_ns()
        good = []
        for quote in quotes:
            symbol = quote.get("symbol")
            if not symbol:
                continue
            try:
                bid, ask, q_ns = float(quote.get("bid")), float(quote.get("ask")), int(quote.get("quote_ts"))
            except (TypeError, ValueError):
                continue
            if bid >= 0 and ask > bid:
                good.append((symbol, bid, ask, q_ns, quote.get("bid_size"), quote.get("ask_size")))
        if not good:
            return
        unk_syms = getattr(tape, "_unk_symbols", None)
        hit_unk = False
        max_q_ns = 0
        with tape._quotes_lock:
            for symbol, bid, ask, q_ns, bs, az in good:
                append_quote_history(tape.quotes, symbol, [bid, ask, q_ns], recv_ns)
                tape.quote_sizes[symbol] = (bs, az)
                if q_ns > max_q_ns:
                    max_q_ns = q_ns
                if unk_syms and symbol in unk_syms:
                    hit_unk = True
            tape._quote_gen += 1
            if hit_unk:
                tape._unk_quote_gen = int(getattr(tape, "_unk_quote_gen", 0) or 0) + 1
            self._bound_quote_rings_unlocked()
        if max_q_ns > int(getattr(tape, "market_ns", 0) or 0):
            tape.market_ns = max_q_ns
        try:
            tape.health.note_messages("opra_quotes", len(good), recv_ns)
        except Exception:
            pass

    def _on_ws_trade(self, trade: dict) -> None:
        tape = self.tape
        try:
            tape.health.note_messages("opra_trades", 1)
        except Exception:
            pass
        symbol = trade.get("symbol")
        ns = trade.get("ns")
        price, size = trade.get("price"), trade.get("size")
        premium = float(trade.get("premium") or 0.0)
        if not symbol or ns is None:
            return
        # 2026-12-29 决策（#415）：不再保存小单，只处理并保存当天显示的大单（≥$200k）以供展示与重启恢复。
        from quant_lab import option_flow as _of
        if premium < _of.BIG:
            # 组合单的小腿不能丢：少了它，大腿会被当成单独看多或看空。普通小单照旧不处理。
            try:
                from quant_lab.ocim_v3.recording import is_subthreshold_candidate
                codes = trade.get("codes")
                if codes and is_subthreshold_candidate(premium, codes, watched=True, display_min=_of.BIG):
                    tape.record_ocim01_trades([trade], received_at=time.time_ns())
            except Exception:
                pass
            return
        live = False
        try:
            attached = None
            if trade.get("causal_bid") is not None:
                attached = {
                    "bid": trade.get("causal_bid"),
                    "ask": trade.get("causal_ask"),
                    "quote_ts": trade.get("causal_quote_ts"),
                    "quote_received_at": trade.get("causal_quote_received_at"),
                }
            tape.capture_trade_causal_quote(symbol, int(ns), float(price), float(size), attached=attached)
            # 全市场成交大多不在报价本里：先看有没有，再去抢锁。
            live = tape.captured_trade_quote(symbol, int(ns), float(price), float(size)) is not None
            if not live:
                live = symbol in tape.quotes and tape.lookup_causal_quote(symbol, int(ns)) is not None
        except Exception:
            live = False
        try:
            tape.record_ocim01_trades([trade], received_at=time.time_ns())
        except Exception:
            pass
        try:
            when = trade.get("time")
            if isinstance(when, (int, float)) and not isinstance(when, bool):
                when = pd.Timestamp(int(when), unit="ns", tz="UTC").isoformat()
            row_pair = tape.option_trade({
                "symbol": symbol,
                "premium": premium,
                "size": size,
                "multi": bool(trade.get("multi")),
                "time": when,
                "price": price,
                "codes": trade.get("codes") or "",
                "exchange": trade.get("exchange"),
                "trade_id": trade.get("trade_id"),
            })
            if row_pair:
                added = tape.options.add([row_pair])
                if added:
                    self.note_displayed_rows([row_pair[1]])
                    cb = getattr(tape, "_on_display_update", None)
                    if cb is not None:
                        cb()
        except Exception:
            pass
        # Slot scoring stays off the quote path. Large prints are noted once by
        # record_ocim01_trades / hold_pending; do not rescore or HTTP here.
        if bool(trade.get("multi")):
            ticker = trade.get("ticker") or ticker_of_contract(symbol)
            self._note_combo_leg(trade, symbol, int(ns), premium, ticker)
        if live:
            self.note_recorded_trade(trade, live_quote=True, quote_source=SOURCE_LIVE_WS)

    def _on_backfill(self, result: dict) -> None:
        key = result.get("key")
        pending = None
        with self._pending_lock:
            if key and key in self._pending:
                pending = self._pending.pop(key)
        if pending is not None:
            quote = result.get("quote")
            self._write_complete(pending, quote=quote, source=result.get("quote_source") or SOURCE_NONE)
            return
        quote = result.get("quote")
        if not quote:
            return
        tape = self.tape
        symbol = result["symbol"]
        ns = int(result["ns"])
        price = float(result["price"])
        size = float(result["size"])
        source = str(quote.get("quote_source") or result.get("quote_source") or "")
        lag = quote.get("quote_lag_ms")
        if lag is None:
            lag = quote_lag_ms(ns, quote.get("quote_ts"))
        usable = bool(result.get("usable")) and usable_for_direction(ns, quote.get("quote_ts"))
        key = None
        try:
            from quant_lab import live_nbbo as nbbo
            key = nbbo.trade_key(symbol, ns, price, size)
        except Exception:
            key = f"{symbol}|{ns}|{price:.8f}|{int(size)}"
        snap = {
            "bid": quote.get("bid"),
            "ask": quote.get("ask"),
            "quote_ts": quote.get("quote_ts"),
            "bid_size": quote.get("bid_size"),
            "ask_size": quote.get("ask_size"),
            "quote_source": source,
            "quote_lag_ms": lag,
        }
        tape.rest_fallback_quotes[key] = snap
        # Bound the per-trade fallback map.
        if len(tape.rest_fallback_quotes) > 8000:
            for old in list(tape.rest_fallback_quotes)[:2000]:
                tape.rest_fallback_quotes.pop(old, None)
        # Keep the REST quote in the ring for the NEXT print. Never invent a quote.
        try:
            bid_f, ask_f, q_ns = float(quote["bid"]), float(quote["ask"]), int(quote["quote_ts"])
            if bid_f >= 0 and ask_f > bid_f:
                recv_ns = time.time_ns()
                with tape._quotes_lock:
                    append_quote_history(tape.quotes, symbol, [bid_f, ask_f, q_ns], recv_ns)
        except (TypeError, ValueError, KeyError):
            pass
        causal = quote_valid_for_direction(quote.get("bid"), quote.get("ask"), quote.get("quote_ts"), ns)
        applied = False
        try:
            for row in tape.options.all():
                if row.get("symbol") != symbol:
                    continue
                if int(row.get("ns") or 0) != ns:
                    continue
                if float(row.get("price") or 0) != price or int(float(row.get("size") or 0)) != int(size):
                    continue
                row["quote_source"] = source
                row["quote_lag_ms"] = lag
                # After-trade quotes never relabel. Causal 0–1.5 s only.
                if causal:
                    row["q"] = [float(quote["bid"]), float(quote["ask"]), int(quote["quote_ts"])]
                    tape.judge(row)
                    applied = True
                else:
                    if row.get("side") not in {"bull", "bear", "pin", "mid"}:
                        row["side"] = "unk"
                break
        except Exception:
            pass
        tape._nbbo_dirty = True
        tape._ocim01_dirty = True
        if causal:
            with self._lock:
                self.backfill_covered_n += 1
        _ = applied
        _ = usable

    def _bound_quote_rings_unlocked(self) -> None:
        tape = self.tape
        quotes = tape.quotes
        now = time.monotonic()
        if now < self._next_prune_at:
            return
        self._next_prune_at = now + QUOTE_PRUNE_EVERY_S
        expire = getattr(tape, "expire_quote_watch", None)
        if callable(expire):
            expire()
        if len(quotes) <= QUOTE_RING_MAX_CONTRACTS:
            return
        keep = set(self.allocator.current())
        keep.update(getattr(tape, "quote_watch", ()) or ())
        # Subscribed contracts keep their ring. This runs at most every 10 s, not per quote.
        keep.update(getattr(self.stream, "_subs", ()) or ())
        extras = [sym for sym in list(quotes) if sym not in keep]
        overflow = len(quotes) - QUOTE_RING_MAX_CONTRACTS
        for sym in extras[: max(0, overflow)]:
            quotes.pop(sym, None)
            tape.quote_sizes.pop(sym, None)
        _ = QUOTE_HISTORY_MAX
