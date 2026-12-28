"""GET /data and /api/state must return a ready snapshot without waiting on locks or backfill."""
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
from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402

DAY = "2026-12-23"
BOUNDS = (pd.Timestamp(f"{DAY} 09:30", tz=ad.NY), pd.Timestamp(f"{DAY} 16:00", tz=ad.NY))
AT = "2026-12-23T15:00:00.500000000Z"


def make_tape(tmp_path: Path | None = None) -> lt.Tape:
    t = lt.Tape(["SPY", "QQQ", "NVDA"])
    t.reset_stock(DAY, BOUNDS)
    t.reset_option(DAY, BOUNDS)
    t.paths = {
        "NVDA": pd.Series([200.0], index=[BOUNDS[0]]),
        "SPY": pd.Series([700.0], index=[BOUNDS[0]]),
        "QQQ": pd.Series([500.0], index=[BOUNDS[0]]),
    }
    t.ratio = {"SPX": 10.0}
    t.set_watchlist(["QQQ", "SPY", "IWM", "TSLA", "SPCX", "SPX", "MU", "GOOGL", "NVDA", "AVGO", "VST", "SMH"])
    if tmp_path is not None:
        t.nbbo_dir = tmp_path / "nbbo"
        t.dark_dir = tmp_path / "dark"
        t.ocim01_dir = tmp_path / "ocim01"
    return t


def occ(ticker, right, strike, exp="2027-01-15"):
    return f"{ticker}{exp[2:4]}{exp[5:7]}{exp[8:]}{right}{int(round(strike * 1000)):08d}"


def alpaca_quote(bid, ask, ts_ns):
    return {"bp": bid, "ap": ask, "t": pd.Timestamp(int(ts_ns), tz="UTC").isoformat(), "bs": 12, "as": 15}


def _open(port: int, path: str, timeout: float = 1.0):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    t0 = time.perf_counter()
    raw = opener.open(f"http://127.0.0.1:{port}{path}", timeout=timeout).read()
    return raw, (time.perf_counter() - t0) * 1000


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0


def test_cold_start_returns_valid_json_before_backfill(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_WINDOW_WATCHLIST_PATH", str(tmp_path / "watchlist.json"))
    lw.reset_watchlist_cache()
    tape = make_tape(tmp_path)
    orig = tape.state

    def slow_state():
        time.sleep(2.0)
        return orig()

    tape.state = slow_state
    lw.stop_data_publisher()
    t0 = time.perf_counter()
    lw.start_data_publisher(tape, wait=0)
    body = lw.live_state_bytes(tape)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    payload = json.loads(body)
    try:
        assert elapsed_ms < 200
        assert payload["options"] == [] and payload["dark"] == []
        assert isinstance(payload["errors"], list)
        assert "watchlist" in payload and "flow" in payload and "dark_flow" in payload
        assert payload.get("warming") is True
    finally:
        lw.stop_data_publisher()
        tape.state = orig


def test_data_and_api_state_stay_fast_while_lock_and_backfill_run(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_WINDOW_WATCHLIST_PATH", str(tmp_path / "watchlist.json"))
    lw.reset_watchlist_cache()
    tape = make_tape(tmp_path)
    ns = lt.sides.trade_ns(AT)
    q_ns = ns - 40_000_000
    symbol = occ("NVDA", "C", 200)
    tape.ingest_snapshot_quotes({symbol: {"latestQuote": alpaca_quote(9.90, 10.10, q_ns)}})
    found = tape.option_trade({
        "symbol": symbol, "premium": 10.10 * 1500 * 100, "size": 1500, "multi": False,
        "time": pd.Timestamp(ns, tz="UTC").isoformat(), "price": 10.10, "codes": "",
    })
    tape.options.add([found])
    tape.dark.add([(
        ("NVDA", ns, 200.0, 6000.0),
        {"ns": ns, "time": "15:00:00", "ticker": "NVDA", "price": 200.0, "size": 6000.0,
         "money": 1_200_000.0, "when": "", "side": "bull", "q": [199.9, 200.1], "ultra": False},
    )])

    srv = lw.server(tape, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    held = threading.Event()
    release = threading.Event()
    backfill_started = threading.Event()

    def hold_option_lock():
        with tape.options.lock:
            held.set()
            release.wait(5.0)

    def slow_backfill():
        backfill_started.set()
        time.sleep(2.5)

    orig_state = tape.state

    def slow_state():
        time.sleep(2.0)
        return orig_state()

    try:
        raw, first_ms = _open(srv.server_port, "/data", timeout=2)
        first = json.loads(raw)
        assert first_ms < 200
        assert first["options"]
        assert any(r.get("ocim_direction") in {"BULL", "BEAR", "NEUT", "UNKNOWN"} for r in first["options"])

        tape.state = slow_state
        threading.Thread(target=hold_option_lock, daemon=True).start()
        threading.Thread(target=slow_backfill, daemon=True).start()
        assert held.wait(1.0)
        assert backfill_started.wait(1.0)

        times = []
        for path in ("/data", "/api/state", "/data", "/api/state"):
            raw, elapsed_ms = _open(srv.server_port, path, timeout=1)
            times.append(elapsed_ms)
            payload = json.loads(raw)
            assert "options" in payload and "dark" in payload
            assert payload["options"]
        assert max(times) < 200
    finally:
        release.set()
        tape.state = orig_state
        srv.shutdown()
        srv.server_close()
        lw.stop_data_publisher()


def test_snapshot_refreshes_after_new_prints_arrive(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_WINDOW_WATCHLIST_PATH", str(tmp_path / "watchlist.json"))
    lw.reset_watchlist_cache()
    tape = make_tape(tmp_path)
    srv = lw.server(tape, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        raw, elapsed_ms = _open(srv.server_port, "/data", timeout=2)
        assert elapsed_ms < 200
        before = json.loads(raw)
        ns = lt.sides.trade_ns(AT)
        tape.dark.add([(
            ("NVDA", ns, 200.0, 6000.0),
            {"ns": ns, "time": "15:00:00", "ticker": "NVDA", "price": 200.1, "size": 6000.0,
             "money": 1_200_600.0, "when": "", "side": "bull", "q": [199.9, 200.1], "ultra": False},
        )])
        deadline = time.time() + 2.5
        seen = False
        payload = before
        while time.time() < deadline:
            raw, elapsed_ms = _open(srv.server_port, "/data", timeout=1)
            assert elapsed_ms < 200
            payload = json.loads(raw)
            if payload.get("dark_count", 0) >= 1 and any(
                r.get("ticker") == "NVDA" and r.get("money") >= 1_000_000 for r in payload.get("dark") or []
            ):
                seen = True
                break
            time.sleep(0.1)
        assert seen
        assert before.get("dark_count", 0) < payload.get("dark_count", 0)
    finally:
        srv.shutdown()
        srv.server_close()
        lw.stop_data_publisher()


def test_live_directions_survive_snapshot_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_WINDOW_WATCHLIST_PATH", str(tmp_path / "watchlist.json"))
    lw.reset_watchlist_cache()
    tape = make_tape(tmp_path)
    ns = lt.sides.trade_ns(AT)
    q_ns = ns - 80_000_000
    call, put = occ("NVDA", "C", 200), occ("NVDA", "P", 200)
    tape.ingest_snapshot_quotes({
        call: {"latestQuote": alpaca_quote(9.90, 10.10, q_ns)},
        put: {"latestQuote": alpaca_quote(8.00, 8.20, q_ns)},
    })
    bull = tape.option_trade({
        "symbol": call, "premium": 10.10 * 1500 * 100, "size": 1500, "multi": False,
        "time": pd.Timestamp(ns, tz="UTC").isoformat(), "price": 10.10, "codes": "",
    })
    tape.options.add([bull])
    srv = lw.server(tape, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        raw, elapsed_ms = _open(srv.server_port, "/data", timeout=2)
        assert elapsed_ms < 200
        payload = json.loads(raw)
        rows = [r for r in payload["options"] if r.get("ticker") == "NVDA"]
        assert rows
        assert any(r["ocim_direction"] == "BULL" and r["side"] == "bull" for r in rows)
        assert all(r["ocim_direction"] in {"BULL", "BEAR", "NEUT", "UNKNOWN"} for r in rows)
    finally:
        srv.shutdown()
        srv.server_close()
        lw.stop_data_publisher()
