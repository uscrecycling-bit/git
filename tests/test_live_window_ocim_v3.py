"""OCIM V3 multi-leg classification through live_tape / live_window /data."""
from __future__ import annotations

import importlib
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
from quant_lab import live_flow_view as fv  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402

DAY = "2026-12-23"
BOUNDS = (pd.Timestamp(f"{DAY} 09:30", tz=ad.NY), pd.Timestamp(f"{DAY} 16:00", tz=ad.NY))
AT = "2026-12-23T15:00:00.500000000Z"


def make_tape() -> lt.Tape:
    t = lt.Tape(["SPY"])
    t.reset_stock(DAY, BOUNDS)
    t.reset_option(DAY, BOUNDS)
    t.paths = {
        "NVDA": pd.Series([200.0], index=[BOUNDS[0]]),
        "SPY": pd.Series([700.0], index=[BOUNDS[0]]),
        "TSLA": pd.Series([430.0], index=[BOUNDS[0]]),
    }
    t.ratio = {"SPX": 10.0}
    return t


def add_leg(tape, ticker, right, strike, price, size, bid, ask, ns, multi=True, exp="2027-01-15"):
    root = ticker
    sym = f"{root}{exp[2:4]}{exp[5:7]}{exp[8:]}{right}{int(round(strike * 1000)):08d}"
    tape.volume[sym] = size * 4
    tape.oi[sym] = size * 6
    row = {
        "ns": ns, "time": "10:00:00", "ticker": ticker, "right": right, "strike": float(strike),
        "exp": exp, "price": price, "size": size, "money": price * size * 100, "multi": multi,
        "symbol": sym, "side": "unk", "q": [bid, ask, ns - 80_000_000], "deep": False,
        "how": "", "codes": "f", "ultra": False,
    }
    tape.options.add([((sym, ns, price, size), row)])
    return row


def combine(tape):
    tape.made = (-1, 0.0)
    tape.combine()
    return tape.orders


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0
    assert lt.HAS_OCIM_V3 is True


def test_vertical_call_spread_bull_and_put_spread_bear_on_data():
    tape = make_tape()
    ns = lt.sides.trade_ns(AT)
    # Buy 200C at ask, sell 210C at bid → bull call spread. notionals clear 100万.
    add_leg(tape, "NVDA", "C", 200, 10.10, 1500, 9.90, 10.10, ns)
    add_leg(tape, "NVDA", "C", 210, 6.00, 1500, 6.00, 6.20, ns)
    # Buy 210P at ask, sell 200P at bid → bear put spread.
    ns2 = ns + 2_000_000
    add_leg(tape, "NVDA", "P", 210, 12.10, 1200, 11.90, 12.10, ns2)
    add_leg(tape, "NVDA", "P", 200, 7.00, 1200, 7.00, 7.20, ns2)
    orders = combine(tape)
    by_right = {}
    for o in orders:
        rights = {leg["right"] for leg in o["legs"]}
        by_right[next(iter(rights))] = o
    assert by_right["C"]["ocim_direction"] == "BULL"
    assert by_right["C"]["side"] == "bull"
    assert "Call Spread" in by_right["C"]["ocim_tag"]
    assert by_right["C"]["ocim_tier"] in {"A", "B", "C", "D"}
    assert by_right["P"]["ocim_direction"] == "BEAR"
    assert by_right["P"]["side"] == "bear"
    assert "Put Spread" in by_right["P"]["ocim_tag"]
    state = tape.state()
    rows = {r["ocim_direction"] + r["ocim_tag"]: r for r in state["options"] if r["multi"]}
    assert any(r["ocim_direction"] == "BULL" and r.get("ocim_group_id") for r in state["options"])
    slim = next(r for r in state["options"] if r["ocim_direction"] == "BULL")
    assert slim["ocim_structure"]
    assert slim["ocim_reason"]
    view = fv.flow_view(slim | {"flow": None})
    assert view["tier"] == "bull"
    assert any("Call Spread" in t for t in view["tags"])
    assert "—" not in slim["ocim_tag"] and slim["ocim_tag"]


def test_synthetic_bull_and_bear():
    tape = make_tape()
    ns = lt.sides.trade_ns(AT)
    # Buy call at ask, sell put at bid → synthetic long / BULL
    add_leg(tape, "NVDA", "C", 200, 10.10, 1500, 9.90, 10.10, ns)
    add_leg(tape, "NVDA", "P", 200, 8.00, 1500, 8.00, 8.20, ns)
    ns2 = ns + 20_000_000
    # Sell call at bid, buy put at ask → BEAR
    add_leg(tape, "NVDA", "C", 200, 9.90, 1500, 9.90, 10.10, ns2)
    add_leg(tape, "NVDA", "P", 200, 8.20, 1500, 8.00, 8.20, ns2)
    orders = combine(tape)
    dirs = sorted(o["ocim_direction"] for o in orders)
    assert "BULL" in dirs and "BEAR" in dirs
    assert all("Synthetic" in o["ocim_tag"] or o["ocim_structure"] in {"SYNTHETIC", "RISK_REVERSAL"} for o in orders)


def test_straddle_and_iron_condor_neut():
    tape = make_tape()
    ns = lt.sides.trade_ns(AT)
    add_leg(tape, "NVDA", "C", 200, 10.10, 1500, 9.90, 10.10, ns)
    add_leg(tape, "NVDA", "P", 200, 8.20, 1500, 8.00, 8.20, ns)
    ns2 = ns + 4_000_000
    # Short iron condor: buy wings at ask, sell body at bid. Size keeps ticket >= 100万.
    add_leg(tape, "SPY", "P", 680, 4.10, 800, 3.90, 4.10, ns2)
    add_leg(tape, "SPY", "P", 690, 6.00, 800, 6.00, 6.20, ns2)
    add_leg(tape, "SPY", "C", 710, 6.00, 800, 6.00, 6.20, ns2)
    add_leg(tape, "SPY", "C", 720, 4.10, 800, 3.90, 4.10, ns2)
    orders = combine(tape)
    straddle = next(o for o in orders if o["ticker"] == "NVDA")
    assert straddle["ocim_direction"] == "NEUT"
    assert "Straddle" in straddle["ocim_tag"]
    condor = next(o for o in orders if o["ticker"] == "SPY")
    assert condor["ocim_direction"] == "NEUT"
    assert condor["ocim_structure"] == "IRON_CONDOR"
    assert "Iron Condor" in condor["ocim_tag"]
    slim = tape.state()["options"]
    assert any(r["ocim_direction"] == "NEUT" and fv.flow_view(r)["badge"] == "NEUT" for r in slim)


def test_ambiguous_multileg_stays_unknown():
    tape = make_tape()
    ns = lt.sides.trade_ns(AT)
    # Orphan combo leg: others not seen.
    add_leg(tape, "NVDA", "C", 200, 10.10, 2000, 9.90, 10.10, ns, multi=True)
    # Missing causal quote on a vertical.
    ns2 = ns + 5_000_000
    add_leg(tape, "NVDA", "C", 200, 10.10, 1500, None, None, ns2)
    add_leg(tape, "NVDA", "C", 210, 6.00, 1500, None, None, ns2)
    orders = combine(tape)
    assert orders
    assert all(o["ocim_direction"] == "UNKNOWN" for o in orders)
    assert all(o["side"] == "unk" for o in orders)
    assert all(o["ocim_reason"] for o in orders)
    assert all("?" in o["ocim_tag"] for o in orders)
    for row in tape.state()["options"]:
        if row["multi"]:
            assert row["ocim_direction"] == "UNKNOWN"
            assert fv.flow_view(row)["badge"] == "?"


def test_live_window_data_exposes_ocim_fields():
    demo = lw.Demo()
    srv = lw.server(demo, 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        url = f"http://127.0.0.1:{srv.server_port}/data"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        t0 = time.perf_counter()
        payload = json.loads(opener.open(url, timeout=10).read().decode("utf-8"))
        elapsed_ms = (time.perf_counter() - t0) * 1000
        assert payload["options"]
        row = payload["options"][0]
        for key in ("ocim_direction", "ocim_tier", "ocim_structure", "ocim_reason", "ocim_group_id"):
            assert key in row
        assert elapsed_ms < 1500
        html = opener.open(f"http://127.0.0.1:{srv.server_port}/", timeout=10).read().decode("utf-8")
        assert "Call Spread" in html or "ocim_tag" in html or "Multi-leg" in html
        assert "t-neut" in html and "t-unk" in html
    finally:
        srv.shutdown()


def test_graceful_fallback_when_ocim_v3_missing(monkeypatch):
    monkeypatch.setattr(lt, "HAS_OCIM_V3", False)
    monkeypatch.setattr(lt, "classify_rows", None)
    monkeypatch.setattr(lt, "apply_classification", None)
    tape = make_tape()
    ns = lt.sides.trade_ns(AT)
    add_leg(tape, "NVDA", "C", 200, 10.10, 1500, 9.90, 10.10, ns)
    add_leg(tape, "NVDA", "C", 210, 6.00, 1500, 6.00, 6.20, ns)
    orders = combine(tape)
    assert len(orders) == 1
    assert orders[0]["ocim_tag"]
    assert "ocim_direction" in orders[0]
    # Import failure path must not raise.
    import quant_lab.live_tape as live_mod
    src = Path(live_mod.__file__).read_text(encoding="utf-8")
    assert "except Exception" in src and "HAS_OCIM_V3" in src
    win = (ROOT / "scripts" / "live_window.py").read_text(encoding="utf-8")
    assert "HAS_OCIM_V3" in win and "except Exception" in win


def test_windows_manifest_includes_ocim_v3():
    files = (ROOT / "windows" / "window-files.txt").read_text(encoding="utf-8").split()
    needed = [
        "quant_lab/ocim_v3/__init__.py",
        "quant_lab/ocim_v3/classifier.py",
        "quant_lab/ocim_v3/constants.py",
        "quant_lab/ocim_v3/greeks.py",
        "quant_lab/ocim_v3/live.py",
        "quant_lab/ocim_v3/net_quote.py",
        "quant_lab/ocim_v3/pairing.py",
        "quant_lab/ocim_v3/quotes.py",
        "quant_lab/ocim_v3/risk.py",
        "quant_lab/ocim_v3/sidecar.py",
        "quant_lab/ocim_v3/templates.py",
        "quant_lab/ocim_v3/types.py",
    ]
    for path in needed:
        assert path in files
        assert (ROOT / path).is_file()
    update = (ROOT / "windows" / "window-update.ps1").read_text(encoding="utf-8")
    assert "window-files.txt" in update
    assert "$f.Trim() -replace '/', '\\'" in update


def test_thousand_row_data_path_stays_fast():
    tape = make_tape()
    base = lt.sides.trade_ns(AT)
    for i in range(520):
        ns = base + i * 10_000_000
        add_leg(tape, "NVDA", "C", 200, 10.10, 800, 9.90, 10.10, ns)
        add_leg(tape, "NVDA", "C", 210, 6.00, 800, 6.00, 6.20, ns)
    t0 = time.perf_counter()
    orders = combine(tape)
    state = tape.state()
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert len(orders) >= 500
    assert len(state["options"]) >= 500
    assert elapsed_ms < 4000
