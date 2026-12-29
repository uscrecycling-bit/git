"""KP1 synthetic load smoke. Full target durations are run separately."""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from quant_lab.kp1_io import count_stream_lines, override_now_et
from quant_lab.kp1_recorder import MEMORY_CAP_BYTES, Kp1Recorder, rss_bytes

ET = ZoneInfo("America/New_York")
BASE_NS = int(datetime(2026, 12, 29, 10, 0, tzinfo=ET).timestamp() * 1_000_000_000)
SYMBOL = "SPY270115C00600000"


def setup_function():
    override_now_et(datetime(2026, 12, 29, 10, 30, tzinfo=ET))


def teardown_function():
    override_now_et(None)


def _trade(i: int) -> dict:
    return {
        "symbol": SYMBOL,
        "price": 10.05,
        "size": 20,
        "execution_ts": BASE_NS + i,
        "exchange": "A",
        "trade_id": f"L{i}",
        "source": "synthetic",
        "received_at": BASE_NS + i + 5,
    }


def test_smoke_1000_trades_fixed_work_and_memory(tmp_path):
    rec = Kp1Recorder(tmp_path, quiesce_s=60, fsync_every=32)
    rec.on_quote({
        "symbol": SYMBOL, "bid": 10.0, "ask": 10.1,
        "quote_ts": BASE_NS - 10_000_000, "received_at": BASE_NS - 9_000_000,
    })
    t0 = time.perf_counter()
    for i in range(1000):
        rec.on_trade(_trade(i))
    rec.flush()
    elapsed = time.perf_counter() - t0
    rec.close()
    assert count_stream_lines(tmp_path, "ocim01") == 1000
    assert elapsed < 10.0
    assert rss_bytes() < MEMORY_CAP_BYTES


def test_preload_50k_then_write_more(tmp_path):
    rec = Kp1Recorder(tmp_path, quiesce_s=60, fsync_every=64)
    for i in range(50_000):
        rec.on_trade(_trade(i))
    rec.flush()
    t0 = time.perf_counter()
    n = 3000
    for i in range(50_000, 50_000 + n):
        rec.on_trade(_trade(i))
    rec.flush()
    elapsed = time.perf_counter() - t0
    rec.close()
    assert count_stream_lines(tmp_path, "ocim01") == 53_000
    rate = n / elapsed if elapsed else 0
    assert rate > 500
