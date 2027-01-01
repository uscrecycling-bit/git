"""Collector process: receive trades and quotes, append displayed large orders.

Trades and quotes stay in this one process. Quotes live in a bounded memory
window and are not written to disk. The collector does not classify direction,
does not build the page, and does not scan the day's file. A slow compute or
UI process cannot block append: the outbound queue is bounded, and a full
queue drops only after the row is already on disk.
Observation only. PRODUCTION_WEIGHT stays 0.0. Crypto recording stays off.
"""
from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant_lab.kanpan_quotes import QuoteWindow
from quant_lab.kanpan_runtime import (
    COLLECTOR_QUEUE_MAX,
    append_jsonl,
    data_root,
    spool_path,
    write_heartbeat,
)
from quant_lab.live_monitor import dark_pool_large_order_threshold, option_large_order_threshold, option_underlying
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0

# Combo legs can sit under the display floor; keep the existing companion floor.
COMPANION_MIN = 200_000.0


def _premium(row: dict) -> float:
    try:
        if row.get("premium") is not None:
            return float(row["premium"])
        return float(row.get("price") or 0) * float(row.get("size") or 0) * 100.0
    except (TypeError, ValueError):
        return 0.0


def _event_key(row: dict) -> str:
    if row.get("event_key"):
        return str(row["event_key"])
    return "|".join(
        str(row.get(k) or "")
        for k in ("symbol", "trade_id", "time", "execution_ts", "price", "size")
    )


class Collector:
    def __init__(self, day: str, root: Path | None = None):
        self.day = str(day)[:10]
        self.root = root
        self.quotes = QuoteWindow()
        self.seen: set[str] = set()
        self.accepted = 0
        self.persisted = 0
        self.dropped_trades = 0
        self.quote_count = 0
        self.out: queue.Queue = queue.Queue(maxsize=COLLECTOR_QUEUE_MAX)
        self._lock = threading.Lock()

    def on_quote(self, row: dict) -> None:
        self.quotes.add(
            row.get("symbol"),
            row.get("bid"),
            row.get("ask"),
            row.get("quote_ts") or row.get("ts_ns") or row.get("time"),
            row.get("bid_size"),
            row.get("ask_size"),
        )
        self.quote_count += 1

    def on_trade(self, row: dict) -> dict | None:
        self.accepted += 1
        symbol = str(row.get("symbol") or "")
        underlying = str(row.get("underlying") or option_underlying(symbol) or "")
        premium = _premium(row)
        floor = min(COMPANION_MIN, option_large_order_threshold(underlying or symbol))
        if premium < floor:
            return None
        ts = int(row.get("execution_ts") or row.get("time") or row.get("ns") or 0)
        quote = self.quotes.causal(symbol, ts) if ts else None
        if quote is None and row.get("bid") is not None and row.get("ask") is not None and row.get("quote_ts") is not None:
            quote = self.quotes.causal(symbol, ts)
            if quote is None:
                try:
                    from quant_lab.live_nbbo import quote_valid_for_direction
                    if quote_valid_for_direction(row.get("bid"), row.get("ask"), row.get("quote_ts"), ts):
                        quote = {
                            "bid": row.get("bid"),
                            "ask": row.get("ask"),
                            "quote_ts": row.get("quote_ts"),
                            "quote_lag_ms": row.get("quote_lag_ms"),
                            "quote_source": row.get("quote_source") or "saved",
                        }
                except Exception:
                    quote = None
        key = _event_key(row)
        with self._lock:
            if key in self.seen:
                return None
            self.seen.add(key)
        saved = {
            "kind": "option",
            "event_key": key,
            "symbol": symbol,
            "underlying": underlying,
            "ticker": underlying,
            "ts_ns": ts,
            "ns": ts,
            "price": row.get("price"),
            "size": row.get("size"),
            "premium": premium,
            "money": premium,
            "trade_id": row.get("trade_id"),
            "codes": row.get("codes") or row.get("condition") or "",
            "multi": bool(row.get("multi")),
            "exchange": row.get("exchange") or "",
        }
        if quote:
            saved.update(quote)
        else:
            saved.update({"bid": None, "ask": None, "quote_ts": None, "quote_lag_ms": None, "quote_source": "none"})
        append_jsonl(spool_path(self.day, self.root), [saved])
        self.persisted += 1
        try:
            self.out.put_nowait(saved)
        except queue.Full:
            # Row is already on disk. Compute will catch up from the spool.
            pass
        return saved

    def on_dark(self, row: dict) -> dict | None:
        try:
            money = float(row.get("money") if row.get("money") is not None else float(row.get("price") or 0) * float(row.get("size") or 0))
        except (TypeError, ValueError):
            return None
        if money < dark_pool_large_order_threshold(row.get("symbol") or row.get("ticker")):
            return None
        symbol = str(row.get("symbol") or row.get("ticker") or "")
        ts = int(row.get("ts_ns") or row.get("time") or row.get("ns") or 0)
        key = str(row.get("event_key") or f"dark|{symbol}|{ts}|{row.get('price')}|{row.get('size')}|{row.get('trade_id') or ''}")
        with self._lock:
            if key in self.seen:
                return None
            self.seen.add(key)
        saved = {
            "kind": "dark",
            "event_key": key,
            "symbol": symbol,
            "ticker": symbol,
            "ts_ns": ts,
            "ns": ts,
            "price": row.get("price"),
            "size": row.get("size"),
            "money": money,
            "bid": row.get("bid"),
            "ask": row.get("ask"),
            "quote_ts": row.get("quote_ts"),
            "trade_id": row.get("trade_id"),
        }
        append_jsonl(spool_path(self.day, self.root), [saved])
        self.persisted += 1
        try:
            self.out.put_nowait(saved)
        except queue.Full:
            pass
        return saved

    def heartbeat(self) -> None:
        write_heartbeat(
            "collector",
            {
                "day": self.day,
                "accepted_trades": self.accepted,
                "persisted": self.persisted,
                "dropped_trades": self.dropped_trades,
                "quotes_in_memory": len(self.quotes),
                "quote_symbols": len(self.quotes._rings),
                "quotes_dropped": self.quotes.dropped,
            },
            self.root,
        )


def _iter_feed(path: Path):
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                yield row


def run_collector(day: str, feed: str = "", root: str = "", stop_file: str = "") -> None:
    data = Path(root) if root else None
    if data is not None:
        os.environ["SQRC_KANPAN_DATA"] = str(data)
    collector = Collector(day, data)
    stop = Path(stop_file) if stop_file else None
    feed_path = Path(feed) if feed else None
    offset = 0
    last_beat = 0.0
    # Replay never opens Alpaca. Live ingest stays on the existing reader and is
    # started only when SQRC_KANPAN_LIVE=1, so tests add no request load.
    # A replay feed never opens Alpaca. With no feed, reuse the existing Tape
    # reader so production keeps the same single connection and request budget.
    live = feed_path is None and os.environ.get("SQRC_KANPAN_REPLAY", "").strip() != "1"
    tape = None
    tape_stop = threading.Event()
    if live:
        tape = _start_live_tape(collector, tape_stop)
    try:
        while True:
            if stop is not None and stop.exists():
                break
            if feed_path is not None and feed_path.is_file():
                with feed_path.open("r", encoding="utf-8") as fh:
                    fh.seek(offset)
                    while True:
                        line = fh.readline()
                        if not line:
                            break
                        offset = fh.tell()
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            row = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        kind = str(row.get("kind") or "")
                        if kind == "quote":
                            collector.on_quote(row)
                        elif kind == "dark":
                            collector.on_dark(row)
                        elif kind in {"trade", "option", ""}:
                            collector.on_trade(row)
            if tape is not None:
                _drain_live_tape(collector, tape)
            now = time.time()
            if now - last_beat >= 0.5:
                collector.heartbeat()
                last_beat = now
            time.sleep(0.01)
    finally:
        tape_stop.set()
        collector.heartbeat()


def _start_live_tape(collector: Collector, stop: threading.Event):
    """Live path reuses the existing Tape reader. No extra Alpaca subscription."""
    from quant_lab import live_tape as lt

    tape = lt.Tape([])
    tape.nbbo_dir = data_root() / "nbbo"
    tape.dark_dir = data_root() / "dark"
    try:
        from quant_lab.ocim_v3.recording import default_ocim01_dir

        tape.ocim01_dir = default_ocim01_dir(ROOT)
    except Exception:
        tape.ocim01_dir = data_root() / "ocim01"
    tape.start(stop)
    collector._live_seen_opt = 0
    collector._live_seen_dark = 0
    return tape


def _drain_live_tape(collector: Collector, tape) -> None:
    """Copy newly displayed prints out of Tape without scanning on the quote path.

    Tape already received trades and quotes on the existing connection. This
    only forwards rows Tape has already accepted, by index, so the collector
    loop stays off the page.
    """
    try:
        rows = list(getattr(getattr(tape, "options", None), "rows", []) or [])
    except Exception:
        rows = []
    start = int(getattr(collector, "_live_seen_opt", 0) or 0)
    for row in rows[start:]:
        collector.on_trade({
            "kind": "trade",
            "symbol": row.get("symbol") or row.get("contract"),
            "underlying": row.get("ticker"),
            "price": row.get("price"),
            "size": row.get("size"),
            "premium": row.get("money") or row.get("premium"),
            "time": row.get("ns"),
            "trade_id": row.get("trade_id") or row.get("id"),
            "bid": row.get("bid"),
            "ask": row.get("ask"),
            "quote_ts": row.get("quote_ts"),
        })
    collector._live_seen_opt = len(rows)
    try:
        dark_rows = list(tape.dark.all())
    except Exception:
        dark_rows = []
    d0 = int(getattr(collector, "_live_seen_dark", 0) or 0)
    for row in dark_rows[d0:]:
        collector.on_dark(row)
    collector._live_seen_dark = len(dark_rows)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--day", required=True)
    parser.add_argument("--feed", default="")
    parser.add_argument("--root", default="")
    parser.add_argument("--stop-file", default="")
    args = parser.parse_args(argv)
    run_collector(args.day, args.feed, args.root, args.stop_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
