"""Free-tier open burst: 09:25-09:45 ET at 3x a heavy day's large-order volume.

Heavy reference day is 2026-12-28, when the watchlist printed 1,166 single-leg
large option orders (shared/交接日志.md). The open replay uses 3x that count
inside the 20-minute window. No raw ticks are stored. Observation only.
PRODUCTION_WEIGHT stays 0.0.
"""
from __future__ import annotations

import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import live_window as lw  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402
from quant_lab.alpaca_rate_budget import AlpacaRateBudget, acquire, reset_budget_for_tests  # noqa: E402
from quant_lab.alpaca_tier import mark_free, option_feed, reset_for_tests, stock_feed  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402
from quant_lab.opra_live_stream import ENTITLEMENT_BACKOFF_MIN_S  # noqa: E402

NY = "America/New_York"
DAY = "2026-12-28"
HEAVY_DAY_LARGE_ORDERS = 1166
VOLUME_MULT = 3
OPEN_LARGE_ORDERS = HEAVY_DAY_LARGE_ORDERS * VOLUME_MULT
WATCH = ["QQQ", "SPY", "IWM", "TSLA", "MU", "GOOGL", "NVDA", "AVGO", "SMH"]


class _Resp:
    def __init__(self, payload):
        self.status_code = 200
        self._payload = payload
        self.text = ""

    def json(self):
        return self._payload

    def raise_for_status(self):
        return None


def test_free_tier_open_burst_keeps_ui_alive_and_under_rate_cap(tmp_path, monkeypatch):
    reset_for_tests()
    mark_free("subscription does not permit querying OPRA data")
    monkeypatch.setenv("SQRC_ALPACA_TIER", "free")
    monkeypatch.setenv("APCA_API_KEY_ID", "test-key")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "test-secret")
    assert option_feed() == "indicative"
    assert stock_feed() == "iex"
    assert PRODUCTION_WEIGHT == 0.0

    http_at: list[float] = []
    lock = threading.Lock()

    def fake_get(self, url, **kw):
        acquire()
        with lock:
            http_at.append(time.time())
        params = kw.get("params") or {}
        if "quotes/latest" in str(url):
            assert params.get("feed") == "indicative"
            return _Resp({"quotes": {}})
        if "snapshots" in str(url):
            assert params.get("feed") in {"indicative", "iex", None}
            return _Resp({"snapshots": {}})
        return _Resp({})

    monkeypatch.setattr("requests.Session.get", fake_get)
    reset_budget_for_tests(AlpacaRateBudget(per_min=180))

    bounds = (pd.Timestamp(f"{DAY} 09:30", tz=NY), pd.Timestamp(f"{DAY} 16:00", tz=NY))
    tape = lt.Tape(WATCH)
    tape.set_watchlist(WATCH)
    tape.reset_stock(DAY, bounds)
    tape.reset_option(DAY, bounds)
    tape.ocim01_dir = tmp_path / "ocim01"
    tape.nbbo_dir = tmp_path / "nbbo"
    tape.dark_dir = tmp_path / "dark"
    tape.multi = set()

    start_ns = int(pd.Timestamp(f"{DAY} 09:25:00", tz=NY).tz_convert("UTC").value)
    end_ns = int(pd.Timestamp(f"{DAY} 09:45:00", tz=NY).tz_convert("UTC").value)
    span = end_ns - start_ns
    trades = []
    for i in range(OPEN_LARGE_ORDERS):
        ns = start_ns + (i * span) // OPEN_LARGE_ORDERS
        root = WATCH[i % len(WATCH)]
        strike = 100 + (i % 40)
        trades.append({
            "symbol": f"{root}270115C{strike * 1000:08d}",
            "price": 5.0,
            "size": 2200,
            "premium": 5.0 * 2200 * 100,
            "codes": ["I"],
            "time": ns,
            "exchange": "C",
            "trade_id": f"open-{i}",
        })
    # Small prints at 3x a heavy open slice; the recorder must drop them without stalling.
    small_n = OPEN_LARGE_ORDERS * 4
    for i in range(small_n):
        ns = start_ns + (i * span) // small_n
        trades.append({
            "symbol": f"SPY270115C00500000",
            "price": 0.4,
            "size": 2,
            "premium": 80.0,
            "codes": ["I"],
            "time": ns,
            "exchange": "C",
            "trade_id": f"small-{i}",
        })

    srv = lw.server(tape, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    stalls: list[float] = []
    ui_errors: list[str] = []
    stop_ui = threading.Event()

    def ui_loop():
        last = time.time()
        while not stop_ui.is_set():
            t0 = time.time()
            try:
                raw = opener.open(f"http://127.0.0.1:{srv.server_port}/data", timeout=2).read()
                json.loads(raw)
                health = json.loads(opener.open(
                    f"http://127.0.0.1:{srv.server_port}/api/stream_health", timeout=2
                ).read())
                if "免费档" not in str(health.get("feed_status") or ""):
                    ui_errors.append("feed_status missing free tier")
            except Exception as exc:  # noqa: BLE001
                ui_errors.append(type(exc).__name__)
            now = time.time()
            stalls.append(now - t0)
            stalls.append(now - last)
            last = now
            time.sleep(0.05)

    ui = threading.Thread(target=ui_loop, daemon=True)
    ui.start()
    began = time.time()
    try:
        for i in range(0, len(trades), 250):
            tape.record_ocim01_trades(trades[i:i + 250], received_at=trades[i]["time"])
            tape.combine()
            for row in trades[i:i + 250:20]:
                tape._on_iex_trade({"S": "SPY", "p": 500.0, "t": row["time"]})
            # Free-tier quote cadence: few contracts, and every REST call goes through the budget.
            if i == 0 or (time.time() - began) >= 0:
                names = [t["symbol"] for t in trades[i:i + 40]]
                tape.snap(names[:40])
        tape.persist_ocim01_sidecar(force=True)
        tape.load_ocim01_sidecar(DAY)
        tape.restore_option_prints_from_ocim01()
        tape.combine()
        tape.refresh_index()
        # A hot loop would fire far more than the budget allows in one second.
        hot_ok = 0
        hot_deadline = time.time() + 1.0
        while time.time() < hot_deadline:
            if acquire(timeout=0):
                hot_ok += 1
            else:
                break
        time.sleep(0.4)
    finally:
        stop_ui.set()
        ui.join(timeout=3)
        srv.shutdown()
        srv.server_close()
        lw.stop_data_publisher()

    elapsed = time.time() - began
    with lock:
        stamps = list(http_at)
    max_in_60 = 0
    for i, t in enumerate(stamps):
        max_in_60 = max(max_in_60, sum(1 for u in stamps[i:] if u - t <= 60.0))
    max_stall = max(stalls) if stalls else 99.0
    numbers = {
        "heavy_day": DAY,
        "heavy_day_large_orders": HEAVY_DAY_LARGE_ORDERS,
        "volume_mult": VOLUME_MULT,
        "replayed_large_orders": OPEN_LARGE_ORDERS,
        "replayed_small_prints": small_n,
        "window": "09:25-09:45 ET",
        "elapsed_s": round(elapsed, 3),
        "http_requests": len(stamps),
        "max_requests_in_60s": max_in_60,
        "max_ui_stall_s": round(max_stall, 3),
        "hot_loop_acquires_in_1s": hot_ok,
        "option_feed": option_feed(),
        "stock_feed": stock_feed(),
        "entitlement_backoff_min_s": ENTITLEMENT_BACKOFF_MIN_S,
        "ui_errors": ui_errors[:5],
    }
    print("OPEN_BURST_NUMBERS", json.dumps(numbers, ensure_ascii=False))
    assert not ui_errors, numbers
    assert max_stall <= 2.0, numbers
    assert max_in_60 <= 180, numbers
    assert hot_ok <= 180, numbers
    assert ENTITLEMENT_BACKOFF_MIN_S >= 5.0
    assert len(tape.orders) >= OPEN_LARGE_ORDERS * 0.9, numbers
    reset_budget_for_tests()
    reset_for_tests()
