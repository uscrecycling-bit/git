"""Production fixes: quote quota, /data responsiveness, dark-pool restart, live directions."""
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
from quant_lab import live_nbbo as nbbo  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402
from quant_lab import recorder_nbbo as rec_nbbo  # noqa: E402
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


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0
    assert lt.PRIOR_QUOTE_MAX_MS == 1500


def test_quote_quota_protects_priority_equities_from_spx():
    traded = {
        "SPXW": {f"SPXW270115C{7000000 + i:08d}": 10_000_000 - i for i in range(800)},
        "NVDA": {occ("NVDA", "C", 200 + i): 500_000 - i for i in range(12)},
        "QQQ": {occ("QQQ", "C", 500 + i): 400_000 - i for i in range(12)},
        "SMH": {occ("SMH", "P", 250): 50_000},
    }
    chosen = nbbo.select_quote_contracts(
        traded,
        extra=[],
        watch=[],
        prewarmed=[occ("NVDA", "C", 200), occ("QQQ", "C", 500), occ("SMH", "P", 250)],
        root_of={"SPXW": "SPX", "NVDA": "NVDA", "QQQ": "QQQ", "SMH": "SMH"},
        budget=200,
        per_ticker=10,
        spx_cap=40,
    )
    nvda = [s for s in chosen if s.startswith("NVDA")]
    qqq = [s for s in chosen if s.startswith("QQQ")]
    smh = [s for s in chosen if s.startswith("SMH")]
    spx = [s for s in chosen if s.startswith("SPX")]
    assert len(nvda) >= 10
    assert len(qqq) >= 10
    assert smh
    assert len(spx) <= 40
    assert occ("NVDA", "C", 200) in chosen
    order = nbbo.prewarm_root_order([("SPX", "SPX"), ("SPXW", "SPX"), ("NVDA", "NVDA"), ("QQQ", "QQQ")])
    assert order[0][1] in {"NVDA", "QQQ"}
    assert order[-1][0] in {"SPX", "SPXW"}


def test_causal_integrity_rejects_future_and_stale_quotes():
    tape = make_tape()
    ns = lt.sides.trade_ns(AT)
    symbol = occ("NVDA", "C", 200)
    tape.ingest_snapshot_quotes({symbol: {"latestQuote": alpaca_quote(9.90, 10.10, ns + 20_000_000)}})
    assert tape.quote(symbol, ns, 10.10, 1500) is None
    tape.ingest_snapshot_quotes({symbol: {"latestQuote": alpaca_quote(9.90, 10.10, ns - 2_000_000_000)}})
    assert tape.quote(symbol, ns, 10.10, 1500) is None
    tape.ingest_snapshot_quotes({symbol: {"latestQuote": alpaca_quote(9.90, 10.10, ns - 80_000_000)}})
    got = tape.quote(symbol, ns, 10.10, 1500)
    assert got == [9.90, 10.10, ns - 80_000_000]


def test_nbbo_sidecar_persists_ocim_causal_quotes(tmp_path):
    tape = make_tape(tmp_path)
    ns = lt.sides.trade_ns(AT)
    q_ns = ns - 80_000_000
    symbol = occ("NVDA", "C", 200)
    tape.ingest_snapshot_quotes({symbol: {"latestQuote": alpaca_quote(9.90, 10.10, q_ns)}})
    tape.record_ocim01_trades([{
        "symbol": symbol, "premium": 50_000.0, "size": 50, "multi": True,
        "time": ns, "price": 10.10, "codes": "f", "exchange": "C", "trade_id": "c1",
    }], received_at=ns + 10)
    saved = tape.persist_nbbo_sidecar(force=True)
    assert saved >= 1
    path = tape.nbbo_sidecar_path(DAY)
    assert path.is_file() and path.stat().st_size > 0
    loaded = nbbo.load_records(path)
    rec = loaded[nbbo.trade_key(symbol, ns, 10.10, 50)]
    assert rec["bid"] == 9.90 and rec["quote_ts"] == q_ns


def test_single_and_multi_leg_directions_on_data_with_causal_quotes(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_WINDOW_WATCHLIST_PATH", str(tmp_path / "watchlist.json"))
    lw.reset_watchlist_cache()
    tape = make_tape(tmp_path)
    ns = lt.sides.trade_ns(AT)
    q_ns = ns - 80_000_000
    call = occ("NVDA", "C", 200)
    call2 = occ("NVDA", "C", 210)
    put = occ("NVDA", "P", 200)
    tape.ingest_snapshot_quotes({
        call: {"latestQuote": alpaca_quote(9.90, 10.10, q_ns)},
        call2: {"latestQuote": alpaca_quote(6.00, 6.20, q_ns)},
        put: {"latestQuote": alpaca_quote(8.00, 8.20, q_ns)},
    })
    found = tape.option_trade({
        "symbol": call, "premium": 10.10 * 1500 * 100, "size": 1500, "multi": False,
        "time": pd.Timestamp(ns, tz="UTC").isoformat(), "price": 10.10, "codes": "",
    })
    assert found is not None
    tape.options.add([found])
    tape.made = (-1, 0.0)
    tape.combine()
    single = tape.orders[0]
    assert single["side"] == "bull"
    assert single["ocim_direction"] == "BULL"
    assert single["ocim_tier"] in {"A", "B", "C", "D"}
    slim = tape.state()["options"][0]
    assert slim["ocim_direction"] == "BULL"
    assert slim["bid"] == 9.90 and slim["ask"] == 10.10
    assert slim["legs"][0]["bid"] == 9.90

    tape2 = make_tape(tmp_path)
    tape2.ingest_snapshot_quotes({
        call: {"latestQuote": alpaca_quote(9.90, 10.10, q_ns)},
        call2: {"latestQuote": alpaca_quote(6.00, 6.20, q_ns)},
    })
    a = tape2.option_trade({
        "symbol": call, "premium": 10.10 * 1500 * 100, "size": 1500, "multi": True,
        "time": pd.Timestamp(ns, tz="UTC").isoformat(), "price": 10.10, "codes": "f",
    })
    b = tape2.option_trade({
        "symbol": call2, "premium": 6.00 * 1500 * 100, "size": 1500, "multi": True,
        "time": pd.Timestamp(ns, tz="UTC").isoformat(), "price": 6.00, "codes": "f",
    })
    tape2.options.add([a, b])
    tape2.made = (-1, 0.0)
    tape2.combine()
    vertical = tape2.orders[0]
    assert vertical["ocim_structure"] == "VERTICAL"
    assert vertical["ocim_direction"] == "BULL"
    assert vertical["side"] == "bull"

    tape3 = make_tape(tmp_path)
    tape3.ingest_snapshot_quotes({
        call: {"latestQuote": alpaca_quote(9.90, 10.10, q_ns)},
        put: {"latestQuote": alpaca_quote(8.00, 8.20, q_ns)},
    })
    c = tape3.option_trade({
        "symbol": call, "premium": 10.10 * 1500 * 100, "size": 1500, "multi": True,
        "time": pd.Timestamp(ns, tz="UTC").isoformat(), "price": 10.10, "codes": "f",
    })
    p = tape3.option_trade({
        "symbol": put, "premium": 8.00 * 1500 * 100, "size": 1500, "multi": True,
        "time": pd.Timestamp(ns, tz="UTC").isoformat(), "price": 8.00, "codes": "f",
    })
    tape3.options.add([c, p])
    tape3.made = (-1, 0.0)
    tape3.combine()
    synth = tape3.orders[0]
    assert synth["ocim_structure"] in {"SYNTHETIC", "RISK_REVERSAL"}
    assert synth["ocim_direction"] == "BULL"

    tape_u = make_tape(tmp_path)
    missing = tape_u.option_trade({
        "symbol": call, "premium": 10.10 * 1500 * 100, "size": 1500, "multi": False,
        "time": pd.Timestamp(ns, tz="UTC").isoformat(), "price": 10.10, "codes": "",
    })
    tape_u.options.add([missing])
    tape_u.made = (-1, 0.0)
    tape_u.combine()
    assert tape_u.orders[0]["ocim_direction"] == "UNKNOWN"
    assert tape_u.orders[0]["side"] == "unk"

    srv = lw.server(tape, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        payload = json.loads(opener.open(f"http://127.0.0.1:{srv.server_port}/data", timeout=5).read())
        assert payload["options"]
        rows = [r for r in payload["options"] if r.get("ticker") == "NVDA"]
        assert rows
        assert any(r["ocim_direction"] == "BULL" and r["side"] == "bull" for r in rows)
        assert all(r["ocim_direction"] != "UNKNOWN" or r.get("bid") is None for r in rows)
    finally:
        srv.shutdown()
        srv.server_close()


def test_straddle_stays_neut_with_causal_quotes(tmp_path):
    tape = make_tape(tmp_path)
    ns = lt.sides.trade_ns(AT)
    q_ns = ns - 80_000_000
    call, put = occ("NVDA", "C", 200), occ("NVDA", "P", 200)
    tape.ingest_snapshot_quotes({
        call: {"latestQuote": alpaca_quote(9.90, 10.10, q_ns)},
        put: {"latestQuote": alpaca_quote(8.00, 8.20, q_ns)},
    })
    a = tape.option_trade({
        "symbol": call, "premium": 10.10 * 1500 * 100, "size": 1500, "multi": True,
        "time": pd.Timestamp(ns, tz="UTC").isoformat(), "price": 10.10, "codes": "f",
    })
    b = tape.option_trade({
        "symbol": put, "premium": 8.20 * 1500 * 100, "size": 1500, "multi": True,
        "time": pd.Timestamp(ns, tz="UTC").isoformat(), "price": 8.20, "codes": "f",
    })
    tape.options.add([a, b])
    tape.made = (-1, 0.0)
    tape.combine()
    assert tape.orders[0]["ocim_direction"] == "NEUT"


def test_data_stays_responsive_during_ocim_persist(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_WINDOW_WATCHLIST_PATH", str(tmp_path / "watchlist.json"))
    lw.reset_watchlist_cache()
    tape = make_tape(tmp_path)
    ns = lt.sides.trade_ns(AT)
    q_ns = ns - 40_000_000
    symbol = occ("NVDA", "C", 200)
    tape.ingest_snapshot_quotes({symbol: {"latestQuote": alpaca_quote(9.90, 10.10, q_ns)}})
    trades = []
    for i in range(2500):
        trades.append({
            "symbol": symbol, "premium": 10.10 * 20 * 100, "size": 20 + (i % 3), "multi": True,
            "time": ns + i * 1_000_000, "price": 10.10, "codes": "f", "exchange": "C", "trade_id": f"t{i}",
        })
    tape.record_ocim01_trades(trades, received_at=ns + 10)
    found = tape.option_trade({
        "symbol": symbol, "premium": 10.10 * 1500 * 100, "size": 1500, "multi": False,
        "time": pd.Timestamp(ns, tz="UTC").isoformat(), "price": 10.10, "codes": "",
    })
    tape.options.add([found])

    slow = {"n": 0}

    def slow_persist(*_a, **_k):
        slow["n"] += 1
        time.sleep(0.4)
        return 0

    monkeypatch.setattr(tape, "persist_ocim01_sidecar", slow_persist)
    monkeypatch.setattr(tape, "persist_nbbo_sidecar", slow_persist)

    stop = threading.Event()

    def writer():
        while not stop.is_set():
            tape.persist_sidecars(force=True)
            time.sleep(0.01)

    threading.Thread(target=writer, daemon=True).start()
    srv = lw.server(tape, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    times = []
    try:
        for _ in range(8):
            t0 = time.perf_counter()
            raw = opener.open(f"http://127.0.0.1:{srv.server_port}/data", timeout=5).read()
            times.append((time.perf_counter() - t0) * 1000)
            payload = json.loads(raw)
            assert "options" in payload and "dark" in payload
        assert max(times) < 1500
        assert sorted(times)[len(times) // 2] < 400
        assert tape.ocim01 is not None and len(tape.ocim01.values()) >= 2500
    finally:
        stop.set()
        srv.shutdown()
        srv.server_close()


def test_restart_restores_session_dark_pool_prints(tmp_path):
    tape = make_tape(tmp_path)
    ns = lt.sides.trade_ns("2026-12-23T10:15:00Z")
    key = ("NVDA", ns, 200.0, 6000.0)
    row = {
        "ns": ns, "time": "10:15:00", "ticker": "NVDA", "price": 200.0, "size": 6000.0,
        "money": 1_200_000.0, "when": "", "side": "bull", "q": [199.9, 200.1], "ultra": False,
        "prev": 199.5, "conditions": [],
    }
    tape.dark.add([(key, row)])
    assert tape.persist_dark_sidecar(force=True) == 1

    restarted = make_tape(tmp_path)
    restarted.reset_stock(DAY, BOUNDS)
    assert restarted.dark.all()
    got = restarted.dark.all()[0]
    assert got["ticker"] == "NVDA" and got["money"] == 1_200_000.0
    assert got["side"] == "bull"
    state = restarted.state()
    assert state["dark_count"] >= 1
    assert any(r["ticker"] == "NVDA" and r["money"] >= 1_000_000 for r in state["dark"])


def test_cloud_recorder_quote_stream_and_quota(monkeypatch, tmp_path):
    from scripts import option_side_recorder as rec

    monkeypatch.setenv("APCA_API_SECRET_KEY", "s")
    monkeypatch.setenv("APCA_API_KEY_ID", "k")

    class Sess:
        def get(self, *a, **k):
            raise RuntimeError("offline")

    monkeypatch.setattr(rec.lm, "session", lambda: Sess())
    r = rec.Recorder(tmp_path / "sides.enc")
    ns = lt.sides.trade_ns(AT)
    symbol = occ("NVDA", "C", 200)
    r.handle([{"T": "q", "S": symbol, "bp": 9.9, "ap": 10.1, "bs": 3, "as": 4, "t": pd.Timestamp(ns - 40_000_000, tz="UTC")}])
    causal = rec_nbbo.choose_causal_quote(r.cache, symbol, ns)
    assert causal["quote_quality"] == "CAUSAL_OK"
    assert causal["bid"] == 9.9
    r.top = [f"SPXW270115C{7000000+i:08d}" for i in range(300)] + [occ("NVDA", "C", 200 + i) for i in range(20)]
    watched = r.watched()
    assert any(s.startswith("NVDA") for s in watched)
    r.pool.shutdown(wait=True)


def test_windows_manifest_includes_runtime_files():
    files = (ROOT / "windows" / "window-files.txt").read_text(encoding="utf-8").split()
    assert "quant_lab/live_nbbo.py" in files
    assert "quant_lab/ocim_v3/recording.py" in files
