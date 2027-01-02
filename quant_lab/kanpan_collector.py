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


def event_ns(row: dict, day: str = "") -> int:
    """Nanoseconds for a print. A clock string such as 19:55:30 is not an integer."""
    for key in ("ts_ns", "ns", "execution_ts", "time"):
        raw = row.get(key)
        if raw in (None, ""):
            continue
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            value = int(raw)
            if value > 10**12:
                return value
            continue
        text = str(raw).strip()
        if text.isdigit():
            value = int(text)
            if value > 10**12:
                return value
            continue
        if len(text) >= 8 and text[2] == ":" and day:
            try:
                from datetime import datetime
                from zoneinfo import ZoneInfo
                stamp = datetime.strptime(f"{day[:10]} {text[:8]}", "%Y-%m-%d %H:%M:%S")
                return int(stamp.replace(tzinfo=ZoneInfo("America/New_York")).timestamp() * 1_000_000_000)
            except ValueError:
                continue
        try:
            from quant_lab.option_sides import trade_ns
            return int(trade_ns(text))
        except Exception:
            continue
    return 0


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
        self._pending: list[dict] = []
        self._seen_seq: set[str] = set()
        self.seen_quotes: dict[str, str] = {}
        self.last_option_at = 0.0
        self.last_dark_at = 0.0
        self.option_error = ""
        self.dark_error = ""
        self.error = ""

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
        ts = event_ns(row, self.day)
        bid, ask, quote_ts = _quote_fields(row)
        row = dict(row)
        row["bid"], row["ask"], row["quote_ts"] = bid, ask, quote_ts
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
        quote_mark = _quote_mark(row)
        with self._lock:
            previous = self.seen_quotes.get(key) if hasattr(self, "seen_quotes") else None
            if key in self.seen and previous == quote_mark:
                return None
            self.seen.add(key)
            if not hasattr(self, "seen_quotes"):
                self.seen_quotes = {}
            self.seen_quotes[key] = quote_mark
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
            "right": row.get("right") or "",
            "name": row.get("name") or "",
            "structure": row.get("structure") or row.get("ocim_structure") or "",
            "ocim_structure": row.get("ocim_structure") or "",
            "legs": row.get("legs") or [],
            "net_price": row.get("net_price"),
            "net_bid": row.get("net_bid"),
            "net_ask": row.get("net_ask"),
            "lean": row.get("lean") or "",
            "seq": row.get("seq"),
        }
        if quote:
            saved.update(quote)
        else:
            saved.update({"bid": None, "ask": None, "quote_ts": None, "quote_lag_ms": None, "quote_source": "none"})
        self._pending.append(saved)
        if len(self._pending) >= 40:
            self.flush()
        self.persisted += 1
        self.last_option_at = time.time()
        self.option_error = ""
        try:
            self.out.put_nowait(saved)
        except queue.Full:
            # Row is already on disk. Count the queue drop so the trial can see it.
            self.dropped_trades += 1
        return saved

    def flush(self) -> None:
        pending = getattr(self, "_pending", None)
        if not pending:
            return
        rows = list(pending)
        pending.clear()
        append_jsonl(spool_path(self.day, self.root), rows, sync=False)

    def on_dark(self, row: dict) -> dict | None:
        try:
            money = float(row.get("money") if row.get("money") is not None else float(row.get("price") or 0) * float(row.get("size") or 0))
        except (TypeError, ValueError):
            return None
        if money < dark_pool_large_order_threshold(row.get("symbol") or row.get("ticker")):
            return None
        symbol = str(row.get("symbol") or row.get("ticker") or "")
        ts = event_ns(row, self.day)
        key = str(row.get("event_key") or f"dark|{symbol}|{ts}|{row.get('price')}|{row.get('size')}|{row.get('trade_id') or ''}")
        bid, ask, quote_ts = _quote_fields(row)
        quote_mark = f"{bid}|{ask}|{quote_ts}"
        with self._lock:
            if not hasattr(self, "seen_quotes"):
                self.seen_quotes = {}
            if key in self.seen and self.seen_quotes.get(key) == quote_mark:
                return None
            self.seen.add(key)
            self.seen_quotes[key] = quote_mark
        row = dict(row)
        row["bid"], row["ask"], row["quote_ts"] = bid, ask, quote_ts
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
        self._pending.append(saved)
        if len(self._pending) >= 40:
            self.flush()
        self.persisted += 1
        self.last_dark_at = time.time()
        self.dark_error = ""
        try:
            self.out.put_nowait(saved)
        except queue.Full:
            pass
        return saved

    def heartbeat(self) -> None:
        now = time.time()
        rate_limited = False
        try:
            from quant_lab.alpaca_rate_budget import status_snapshot
            snap = status_snapshot()
            rate_limited = bool(snap.get("http_429") or snap.get("last_error"))
        except Exception as exc:
            self.error = str(exc)[:200]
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
                "option_age_ms": None if not self.last_option_at else round((now - self.last_option_at) * 1000),
                "dark_age_ms": None if not self.last_dark_at else round((now - self.last_dark_at) * 1000),
                "option_error": self.option_error,
                "dark_error": self.dark_error,
                "rate_limited": rate_limited,
                "error": self.error,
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
    beat_stop = threading.Event()

    def _beat_loop():
        # Replay can sit inside one file read for many seconds. Heartbeats stay on this timer.
        while not beat_stop.wait(0.5):
            try:
                collector.heartbeat()
            except Exception:
                pass

    collector.heartbeat()
    beat_thread = threading.Thread(target=_beat_loop, name="kanpan-collector-heartbeat", daemon=True)
    beat_thread.start()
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
                _refresh_watchlist(tape)
                _drain_live_tape(collector, tape)
            collector.flush()
            time.sleep(0.01)
    finally:
        beat_stop.set()
        tape_stop.set()
        collector.flush()
        collector.heartbeat()


def _start_live_tape(collector: Collector, stop: threading.Event):
    """Live path reuses the existing Tape reader. No extra Alpaca subscription."""
    from quant_lab import live_tape as lt

    names = _watch_names()
    tape = lt.Tape(names)
    tape.set_watchlist(names)
    tape.nbbo_dir = data_root() / "nbbo"
    tape.dark_dir = data_root() / "dark"
    try:
        import live_window as lw
        lw.attach_private_archive(tape)
    except Exception:
        pass
    try:
        from quant_lab.ocim_v3.recording import default_ocim01_dir

        tape.ocim01_dir = default_ocim01_dir(ROOT)
    except Exception:
        tape.ocim01_dir = data_root() / "ocim01"
    tape.start(stop)
    collector._live_seen_opt = 0
    collector._live_seen_dark = 0
    return tape


_WATCH_MTIME = {"value": None}


def _watch_names() -> list[str]:
    try:
        import live_window as lw
        path = lw.watchlist_path()
        try:
            mtime = path.stat().st_mtime_ns
        except OSError:
            mtime = 0
        if _WATCH_MTIME["value"] != mtime:
            lw.reset_watchlist_cache()
            _WATCH_MTIME["value"] = mtime
        names = lw.current_watchlist()
        if names:
            return list(names)
    except Exception:
        pass
    return ["QQQ", "SPY", "IWM", "TSLA", "SPCX", "SPX", "MU", "GOOGL", "NVDA", "AVGO", "VST", "SMH"]


def _refresh_watchlist(tape) -> None:
    names = _watch_names()
    current = list(getattr(tape, "option_names", []) or [])
    if names != current and hasattr(tape, "set_watchlist"):
        tape.set_watchlist(names)


def _quote_fields(row: dict) -> tuple:
    """Tape stores the causal quote in q, sometimes with quote_ts beside it."""
    bid, ask, quote_ts = row.get("bid"), row.get("ask"), row.get("quote_ts")
    q = row.get("q")
    if (bid is None or ask is None) and q:
        try:
            from quant_lab.live_tape import _quote_tuple
            q_bid, q_ask, q_ns = _quote_tuple(q)
        except Exception:
            q_bid = q_ask = q_ns = None
        if bid is None:
            bid = q_bid
        if ask is None:
            ask = q_ask
        if quote_ts is None:
            quote_ts = q_ns
    if quote_ts is None:
        quote_ts = row.get("quote_ts_ns") or row.get("q_ns")
    return bid, ask, quote_ts


def _quote_mark(row: dict) -> str:
    bid, ask, quote_ts = _quote_fields(row)
    return f"{bid}|{ask}|{quote_ts}"


def _row_seq(row: dict, kind: str) -> str:
    if row.get("seq") is not None:
        return f"{kind}:{row.get('seq')}"
    if row.get("id") is not None:
        return f"{kind}:id:{row.get('id')}"
    return "|".join(str(row.get(k) or "") for k in ("kind", "symbol", "ticker", "trade_id", "ns", "price", "size"))


def _drain_live_tape(collector: Collector, tape) -> None:
    """Forward rows Tape has already accepted, keyed by sequence id.

    A list index can skip a row if the book is rewritten. The key set does not.
    Combo fields stay on the forwarded row.
    """
    try:
        book = getattr(tape, "options", None)
        rows = list(book.all()) if book is not None and hasattr(book, "all") else []
    except Exception as exc:
        collector.option_error = str(exc)[:200]
        rows = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        key = _row_seq(row, "option") + "|" + _quote_mark(row)
        if key in collector._seen_seq:
            continue
        collector._seen_seq.add(key)
        forwarded = dict(row)
        bid, ask, quote_ts = _quote_fields(row)
        forwarded["bid"], forwarded["ask"], forwarded["quote_ts"] = bid, ask, quote_ts
        forwarded.update({
            "kind": "trade",
            "symbol": row.get("symbol") or row.get("contract"),
            "underlying": row.get("ticker") or row.get("underlying"),
            "price": row.get("price"),
            "size": row.get("size"),
            "premium": row.get("money") or row.get("premium"),
            "time": row.get("ns") or row.get("time"),
            "trade_id": row.get("trade_id") or row.get("id"),
            "seq": key,
        })
        collector.on_trade(forwarded)
    try:
        dark_rows = list(tape.dark.all())
    except Exception as exc:
        collector.dark_error = str(exc)[:200]
        dark_rows = []
    for row in dark_rows:
        if not isinstance(row, dict):
            continue
        key = _row_seq(row, "dark") + "|" + _quote_mark(row)
        if key in collector._seen_seq:
            continue
        collector._seen_seq.add(key)
        forwarded = dict(row)
        bid, ask, quote_ts = _quote_fields(row)
        forwarded["bid"], forwarded["ask"], forwarded["quote_ts"] = bid, ask, quote_ts
        forwarded["kind"] = "dark"
        forwarded["seq"] = key
        collector.on_dark(forwarded)


def _log_crash(role: str, root: str, exc: BaseException) -> None:
    import traceback
    folder = data_root(Path(root) if root else None) / "health"
    folder.mkdir(parents=True, exist_ok=True)
    text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    (folder / f"{role}-error.log").write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--day", required=True)
    parser.add_argument("--feed", default="")
    parser.add_argument("--root", default="")
    parser.add_argument("--stop-file", default="")
    parser.add_argument("--kanpan-role", default="collector")
    parser.add_argument("--kanpan-app", default="")
    args = parser.parse_args(argv)
    from quant_lab.kanpan_runtime import watch_parent
    if sys.stdout is None or sys.stderr is None:
        folder = data_root(Path(args.root) if args.root else None) / "health"
        folder.mkdir(parents=True, exist_ok=True)
        sink = open(folder / "collector.log", "a", encoding="utf-8")
        if sys.stdout is None:
            sys.stdout = sink
        if sys.stderr is None:
            sys.stderr = sink
    watch_parent()
    try:
        run_collector(args.day, args.feed, args.root, args.stop_file)
    except Exception as exc:
        _log_crash("collector", args.root, exc)
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
