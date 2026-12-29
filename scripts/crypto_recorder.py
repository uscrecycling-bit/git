"""Supervised Binance BTC/ETH recorder (cryptofeed). Public market data, no key.

Runs beside SQRC看盘 on the Windows home PC. A crash here must never take down
port 8765. Reconnects on feed errors. Runtime files: data/live_window/crypto/.

Windows: cryptofeed 3.0.5 needs Python 3.13 and ships win_amd64 wheels; uvloop is
not installed on Windows. Pass FeedHandler(config={'uvloop': False}).
Python 3.12 can use cryptofeed 2.5.0 if wheels/build tools are available.

python scripts/crypto_recorder.py
python scripts/crypto_recorder.py --seconds 15   # smoke run
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from quant_lab.crypto_feed import (  # noqa: E402
    GEO_BACKOFF_SECONDS,
    GEO_BLOCK_STATUS,
    GeoBlockedError,
    cryptofeed_binance_class,
    is_geo_blocked,
    select_venue,
)
from quant_lab.crypto_live import (  # noqa: E402
    PERP_SYMBOLS,
    PRODUCTION_WEIGHT,
    SPOT_SYMBOLS,
    CryptoRecorder,
    default_crypto_dir,
    pid_path,
    record_futures_enabled,
)

assert PRODUCTION_WEIGHT == 0.0


def configure_windows_event_loop() -> None:
    """cryptofeed supports Windows without uvloop; prefer the selector loop for aiodns."""
    if os.name != "nt":
        return
    try:
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    except Exception:  # noqa: BLE001
        pass


def write_pid(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(os.getpid()), encoding="utf-8")


def clear_pid(path: Path) -> None:
    try:
        if path.is_file() and path.read_text(encoding="utf-8").strip() == str(os.getpid()):
            path.unlink()
    except OSError:
        pass


def _import_cryptofeed():
    from cryptofeed import FeedHandler
    from cryptofeed.defines import L2_BOOK, TRADES
    from cryptofeed.exchanges import BinanceFutures
    return FeedHandler, TRADES, L2_BOOK, BinanceFutures


def feedhandler_config(recorder: CryptoRecorder) -> dict:
    """Full cryptofeed config. A partial dict replaces defaults and breaks logging."""
    log_path = recorder.data_dir / "feedhandler.log"
    return {
        "uvloop": False,  # Windows has no uvloop; POSIX also runs without it
        "log": {"filename": str(log_path), "level": "WARNING"},
    }


async def _run_feed(recorder: CryptoRecorder, stop_at: float | None) -> None:
    FeedHandler, TRADES, L2_BOOK, BinanceFutures = _import_cryptofeed()
    venue = select_venue()
    recorder.status = "starting"
    Binance = cryptofeed_binance_class(venue)

    async def trade_cb(trade, receipt_timestamp):
        try:
            recorder.on_trade(trade, receipt_timestamp)
        except Exception:  # noqa: BLE001
            recorder.last_error = traceback.format_exc(limit=3)

    async def book_cb(book, receipt_timestamp):
        try:
            recorder.on_book(book, receipt_timestamp)
        except Exception:  # noqa: BLE001
            recorder.last_error = traceback.format_exc(limit=3)

    fh = FeedHandler(config=feedhandler_config(recorder))
    logging.getLogger("feedhandler").setLevel(logging.WARNING)
    callbacks = {TRADES: trade_cb, L2_BOOK: book_cb}
    fh.add_feed(Binance(symbols=list(SPOT_SYMBOLS), channels=[TRADES, L2_BOOK], callbacks=callbacks,
                        max_depth=recorder.depth))
    if record_futures_enabled():
        fh.add_feed(BinanceFutures(symbols=list(PERP_SYMBOLS), channels=[TRADES, L2_BOOK], callbacks=callbacks,
                                   max_depth=recorder.depth))

    async def sampler():
        while True:
            recorder.snapshot_books()
            recorder.flush()
            if stop_at is not None and time.time() >= stop_at:
                try:
                    fh.stop()
                except Exception:  # noqa: BLE001
                    pass
                return
            await asyncio.sleep(1.0)

    loop = asyncio.get_running_loop()
    sample_task = loop.create_task(sampler())
    try:
        if hasattr(fh, "run_async"):
            await fh.run_async(install_signal_handlers=False)
        else:
            # cryptofeed 2.x: run() owns the loop. Drive feeds on this loop instead.
            feeds = [item[0] if isinstance(item, tuple) else item for item in fh.feeds]
            for feed in feeds:
                feed.start(loop)
            while stop_at is None or time.time() < stop_at:
                recorder.snapshot_books()
                await asyncio.sleep(0.5)
            if hasattr(fh, "stop_async"):
                await fh.stop_async(loop=loop)
    finally:
        sample_task.cancel()
        recorder.flush()


def run_once(recorder: CryptoRecorder, seconds: float | None = None) -> None:
    configure_windows_event_loop()
    stop_at = None if not seconds else time.time() + float(seconds)
    asyncio.run(_run_feed(recorder, stop_at))


def supervise(recorder: CryptoRecorder, seconds: float | None = None) -> int:
    delay = 1.0
    deadline = None if not seconds else time.time() + float(seconds)
    recorder.status = "starting"
    recorder.flush()
    while True:
        try:
            remain = None if deadline is None else max(0.1, deadline - time.time())
            run_once(recorder, remain)
            if deadline is not None and time.time() >= deadline:
                return 0
            delay = 1.0
        except KeyboardInterrupt:
            return 0
        except Exception as exc:  # noqa: BLE001
            recorder.last_error = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, GeoBlockedError) or is_geo_blocked(exc):
                recorder.status = GEO_BLOCK_STATUS
                wait = GEO_BACKOFF_SECONDS
                delay = 1.0
            else:
                recorder.status = "reconnect"
                wait = delay
                delay = min(delay * 2.0, 30.0)
            recorder.flush()
            print(f"crypto recorder {recorder.status} in {wait:.0f}s: {recorder.last_error}", flush=True)
            time.sleep(wait)
        if deadline is not None and time.time() >= deadline:
            return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=0, help="optional smoke-run limit")
    ap.add_argument("--data-dir", default="", help="override data/live_window/crypto")
    a = ap.parse_args()
    data_dir = Path(a.data_dir) if a.data_dir else default_crypto_dir(ROOT)
    recorder = CryptoRecorder(ROOT, data_dir=data_dir)
    pid = pid_path(ROOT, data_dir)
    write_pid(pid)
    try:
        return supervise(recorder, a.seconds or None)
    finally:
        recorder.close()
        clear_pid(pid)


if __name__ == "__main__":
    sys.exit(main())
