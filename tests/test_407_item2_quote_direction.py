"""#407 item 2: no valid causal quote → UNKNOWN / ?; late processing still finds the receipt-time quote."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import live_flow_view as fv  # noqa: E402
from quant_lab import live_nbbo as nbbo  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402
from quant_lab.ocim_v3.recording import MULTI_LEG_CODES, append_jsonl, build_record  # noqa: E402
from quant_lab.opra_reader_proc import QuoteCoalescer  # noqa: E402

DAY = "2026-12-29"
NEXT = "2026-12-30"
BOUNDS = (pd.Timestamp(f"{DAY} 09:30", tz=ad.NY), pd.Timestamp(f"{DAY} 16:00", tz=ad.NY))
OPEN_NS = pd.Timestamp(f"{DAY} 09:35", tz=ad.NY).value


def make_tape(tmp_path: Path, day: str = DAY) -> lt.Tape:
    bounds = (pd.Timestamp(f"{day} 09:30", tz=ad.NY), pd.Timestamp(f"{day} 16:00", tz=ad.NY))
    t = lt.Tape(["SPY", "NVDA"])
    t.nbbo_dir = tmp_path / "nbbo"
    t.dark_dir = tmp_path / "dark"
    t.ocim01_dir = tmp_path / "ocim01"
    t.reset_stock(day, bounds)
    t.reset_option(day, bounds)
    t.paths = {"NVDA": pd.Series([200.0], index=[bounds[0]]), "SPY": pd.Series([500.0], index=[bounds[0]])}
    t.set_watchlist(["SPY", "NVDA"])
    t.option_live = lambda: True
    t.active = lambda: True
    t.multi = set(MULTI_LEG_CODES)
    return t


def occ(ticker, right, strike, exp="2027-01-15"):
    return f"{ticker}{exp[2:4]}{exp[5:7]}{exp[8:]}{right}{int(round(strike * 1000)):08d}"


def _ingest(tape, symbol, bid, ask, q_ns):
    tape.ingest_snapshot_quotes({symbol: {"latestQuote": {
        "bp": bid, "ap": ask, "t": pd.Timestamp(int(q_ns), tz="UTC").isoformat(), "bs": 4, "as": 5,
    }}})


def _trade(tape, symbol, price, size, ns, trade_id, codes=""):
    found = tape.option_trade({
        "symbol": symbol, "premium": float(price) * float(size) * 100.0, "size": size, "multi": bool(codes),
        "time": pd.Timestamp(int(ns), tz="UTC").isoformat(), "price": price, "codes": codes, "trade_id": trade_id,
    })
    assert found is not None
    tape.options.add([found])
    tape.record_ocim01_trades([{
        "symbol": symbol, "premium": float(price) * float(size) * 100.0, "size": size, "multi": bool(codes),
        "time": ns, "price": price, "codes": codes, "trade_id": trade_id,
    }], received_at=int(ns) + 10)
    return found[1]


def _combine(tape):
    tape.made = (-1, 0.0, -1)
    tape.combine()
    return tape.orders


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0
    assert lt.PRIOR_QUOTE_MAX_MS == 1500


def test_no_quote_is_unknown(tmp_path):
    tape = make_tape(tmp_path)
    symbol = occ("NVDA", "C", 200)
    row = _trade(tape, symbol, 10.10, 1500, OPEN_NS, "nq-1")
    assert row["side"] == "unk"
    orders = _combine(tape)
    assert orders[0]["side"] == "unk"
    slim = tape.state()["options"][0]
    assert slim["ocim_direction"] == "UNKNOWN"
    assert fv.flow_view(slim)["badge"] == "?"
    assert slim["legs"][0]["at"] in ("—", "", None)


def test_stale_quote_is_unknown(tmp_path):
    tape = make_tape(tmp_path)
    symbol = occ("NVDA", "C", 200)
    ns = OPEN_NS
    _ingest(tape, symbol, 9.90, 10.10, ns - 2_000_000_000)
    row = _trade(tape, symbol, 10.10, 1500, ns, "stale-1")
    assert row["side"] == "unk"
    slim = (_combine(tape), tape.state()["options"][0])[1]
    assert slim["ocim_direction"] == "UNKNOWN"
    assert fv.direction_tier(slim) == "unk"


def test_quote_after_trade_is_unknown(tmp_path):
    tape = make_tape(tmp_path)
    symbol = occ("NVDA", "C", 200)
    ns = OPEN_NS
    _ingest(tape, symbol, 9.90, 10.10, ns + 5_000_000)
    row = _trade(tape, symbol, 10.10, 1500, ns, "after-1")
    assert row["q"][0] is None or int(row["q"][2] or 0) > ns or row["side"] == "unk"
    assert row["side"] == "unk"
    slim = (_combine(tape), tape.state()["options"][0])[1]
    assert fv.flow_view(slim)["badge"] == "?"


def test_valid_quote_keeps_prior_direction(tmp_path):
    tape = make_tape(tmp_path)
    symbol = occ("NVDA", "C", 200)
    ns = OPEN_NS
    q_ns = ns - 80_000_000
    _ingest(tape, symbol, 9.90, 10.10, q_ns)
    row = _trade(tape, symbol, 10.10, 1500, ns, "ok-1")
    assert row["side"] == "bull"
    assert row["q"][0] == 9.90 and row["q"][1] == 10.10 and row["q"][2] == q_ns
    orders = _combine(tape)
    assert orders[0]["side"] == "bull"
    slim = tape.state()["options"][0]
    assert slim["ocim_direction"] == "BULL"
    assert slim["bid"] == 9.90 and slim["ask"] == 10.10
    assert slim["quote_ts"] == q_ns
    assert slim["legs"][0]["quote_ts"] == q_ns
    assert fv.flow_view(slim)["badge"] == "BULL"
    assert fv.direction_tier(slim) == "bull"


def test_late_processing_recovers_receipt_quote(tmp_path):
    """25-type: quote was in the ring at receipt, then evicted before late processing."""
    tape = make_tape(tmp_path)
    symbol = occ("NVDA", "C", 200)
    ns = OPEN_NS
    q_ns = ns - 40_000_000
    _ingest(tape, symbol, 9.90, 10.10, q_ns)
    tape.capture_trade_causal_quote(symbol, ns, 10.10, 1500)
    captured = tape.trade_causal_quotes[nbbo.trade_key(symbol, ns, 10.10, 1500)]
    assert captured["bid"] == 9.90 and captured["ask"] == 10.10
    assert captured["quote_ts"] == q_ns and captured["age_ms"] == 40.0
    for i in range(40):
        _ingest(tape, symbol, 9.80, 10.00, ns + 1_000_000 + i)
    got = tape.lookup_causal_quote(symbol, ns)
    assert got is not None and got[0] == 9.90 and got[2] == q_ns
    row = _trade(tape, symbol, 10.10, 1500, ns, "late-1")
    assert row["q"][0] == 9.90 and row["q"][2] == q_ns
    assert row["side"] == "bull"
    slim = (_combine(tape), tape.state()["options"][0])[1]
    assert slim["ocim_direction"] == "BULL"
    assert slim["quote_ts"] == q_ns
    assert slim["bid"] == 9.90 and slim["ask"] == 10.10
    assert fv.flow_view(slim)["badge"] == "BULL"


def test_restart_without_quote_evidence_is_unknown(tmp_path):
    tape = make_tape(tmp_path)
    symbol = occ("NVDA", "C", 200)
    rec = build_record(
        source="live_8765", symbol=symbol, price=10.10, size=1500, execution_ts=OPEN_NS,
        received_at=OPEN_NS + 10, trade_id="old-bull",
    )
    rec["side"] = "bull"
    rec["ocim_direction"] = "BULL"
    path = tmp_path / "ocim01" / f"{DAY}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    append_jsonl(path, [rec])
    before = path.read_text(encoding="utf-8")
    restarted = make_tape(tmp_path)
    _combine(restarted)
    slim = restarted.state()["options"][0]
    assert slim["ocim_direction"] == "UNKNOWN" or fv.flow_view(slim)["badge"] == "?"
    assert fv.direction_tier(slim) == "unk"
    assert path.read_text(encoding="utf-8") == before


def test_restart_with_saved_quote_keeps_direction(tmp_path):
    tape = make_tape(tmp_path)
    symbol = occ("NVDA", "C", 200)
    q_ns = OPEN_NS - 50_000_000
    rec = build_record(
        source="live_8765", symbol=symbol, price=10.10, size=1500, execution_ts=OPEN_NS,
        received_at=OPEN_NS + 10, bid=9.90, ask=10.10, quote_ts=q_ns, trade_id="keep-q",
    )
    path = tmp_path / "ocim01" / f"{DAY}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    append_jsonl(path, [rec])
    restarted = make_tape(tmp_path)
    row = restarted.options.all()[0]
    assert row["q"][0] == 9.90 and row["q"][2] == q_ns
    assert row["side"] == "bull"
    _combine(restarted)
    slim = restarted.state()["options"][0]
    assert slim["ocim_direction"] == "BULL"
    assert slim["bid"] == 9.90 and slim["ask"] == 10.10


def test_day_rollover_without_evidence_is_unknown(tmp_path):
    tape = make_tape(tmp_path)
    symbol = occ("NVDA", "C", 200)
    rec = build_record(
        source="live_8765", symbol=symbol, price=10.10, size=1500, execution_ts=OPEN_NS,
        received_at=OPEN_NS + 10, trade_id="roll-1",
    )
    rec["side"] = "bear"
    path = tmp_path / "ocim01" / f"{DAY}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    append_jsonl(path, [rec])
    before = path.read_bytes()
    tape.reset_option(NEXT, (pd.Timestamp(f"{NEXT} 09:30", tz=ad.NY), pd.Timestamp(f"{NEXT} 16:00", tz=ad.NY)))
    tape.ocim01_dir = tmp_path / "ocim01"
    tape.load_ocim01_sidecar(DAY)
    tape.restore_option_prints_from_ocim01()
    if tape.options.all():
        _combine(tape)
        if tape.orders:
            slim = lt.slim_order(tape.orders[0])
            assert fv.direction_tier(slim) == "unk"
    assert path.read_bytes() == before


def test_combo_without_quote_is_unknown_neut_structure_unchanged(tmp_path):
    tape = make_tape(tmp_path)
    code = sorted(MULTI_LEG_CODES)[0]
    ns = OPEN_NS
    c1, c2 = occ("SPY", "C", 500), occ("SPY", "C", 510)
    for i, (sym, px) in enumerate(((c1, 5.0), (c2, 2.0))):
        tape.option_trade({
            "symbol": sym, "premium": px * 2200 * 100, "size": 2200, "multi": True,
            "time": pd.Timestamp(ns + i, tz="UTC").isoformat(), "price": px, "codes": code, "trade_id": f"cmb-{i}",
        })
        found = tape.option_trade({
            "symbol": sym, "premium": px * 2200 * 100, "size": 2200, "multi": True,
            "time": pd.Timestamp(ns + i, tz="UTC").isoformat(), "price": px, "codes": code, "trade_id": f"cmb-{i}",
        })
        tape.options.add([found])
    orders = _combine(tape)
    assert orders
    combo = orders[0]
    if str(combo.get("lean") or "") not in ("Neutral", "Long vol", "Short vol", "Pin at middle", "Away from middle"):
        assert combo.get("side") not in ("bull", "bear") or fv.direction_tier(lt.slim_order(combo)) == "unk"


def test_open_replay_includes_combo_and_single(tmp_path):
    tape = make_tape(tmp_path)
    code = sorted(MULTI_LEG_CODES)[0]
    start = pd.Timestamp(f"{DAY} 09:30", tz=ad.NY).value
    trades = []
    for i in range(12):
        ns = start + i * 60_000_000_000
        if i % 3 == 0:
            for leg, strike, px in ((0, 500, 5.0), (1, 510, 2.0)):
                sym = occ("SPY", "C", strike)
                _ingest(tape, sym, px - 0.1, px, ns - 30_000_000)
                trades.append({
                    "symbol": sym, "price": px, "size": 2200, "premium": px * 2200 * 100,
                    "codes": code, "time": ns + leg, "trade_id": f"r{i}-{leg}", "multi": True,
                })
        else:
            sym = occ("NVDA", "C", 200)
            _ingest(tape, sym, 9.90, 10.10, ns - 40_000_000)
            trades.append({
                "symbol": sym, "price": 10.10, "size": 1500, "premium": 10.10 * 1500 * 100,
                "codes": "", "time": ns, "trade_id": f"r{i}", "multi": False,
            })
    tape.record_ocim01_trades(trades, received_at=start + 1)
    for t in trades:
        found = tape.option_trade({
            "symbol": t["symbol"], "premium": t["premium"], "size": t["size"], "multi": t["multi"],
            "time": pd.Timestamp(int(t["time"]), tz="UTC").isoformat(), "price": t["price"],
            "codes": t["codes"], "trade_id": t["trade_id"],
        })
        if found:
            tape.options.add([found])
    orders = _combine(tape)
    assert orders
    assert any(o.get("multi") or len(o.get("legs") or []) > 1 for o in orders) or any(
        (o.get("legs") or [{}])[0].get("symbol", "").startswith("SPY") for o in orders
    )
    for o in orders:
        slim = lt.slim_order(o)
        tier = fv.direction_tier(slim)
        if tier in ("bull", "bear"):
            assert lt.order_has_valid_quote_evidence(slim)


def test_zero_bid_single_leg_at_ask_keeps_direction(tmp_path):
    tape = make_tape(tmp_path)
    symbol = occ("NVDA", "C", 200)
    ns = OPEN_NS
    q_ns = ns - 40_000_000
    _ingest(tape, symbol, 0.0, 0.05, q_ns)
    row = _trade(tape, symbol, 0.05, 50_000, ns, "zb-1")
    assert row["q"][0] == 0.0 and row["q"][1] == 0.05
    assert row["side"] == "bull"
    slim = (_combine(tape), tape.state()["options"][0])[1]
    assert slim["ocim_direction"] == "BULL"
    assert fv.flow_view(slim)["badge"] == "BULL"


def test_zero_bid_far_leg_does_not_wipe_call_spread(tmp_path):
    tape = make_tape(tmp_path)
    code = sorted(MULTI_LEG_CODES)[0]
    ns = OPEN_NS
    near, far = occ("SPY", "C", 500), occ("SPY", "C", 510)
    _ingest(tape, near, 4.90, 5.00, ns - 40_000_000)
    _ingest(tape, far, 0.0, 0.05, ns - 40_000_000)
    for i, (sym, px, size) in enumerate(((near, 5.00, 2200), (far, 0.05, 50_000))):
        found = tape.option_trade({
            "symbol": sym, "premium": px * size * 100, "size": size, "multi": True,
            "time": pd.Timestamp(ns + i, tz="UTC").isoformat(), "price": px, "codes": code, "trade_id": f"zs-{i}",
        })
        tape.options.add([found])
        tape.record_ocim01_trades([{
            "symbol": sym, "premium": px * size * 100, "size": size, "multi": True,
            "time": ns + i, "price": px, "codes": code, "trade_id": f"zs-{i}",
        }], received_at=ns + 10)
    orders = _combine(tape)
    assert orders
    combo = orders[0]
    slim = lt.slim_order(combo)
    assert lt.order_has_valid_quote_evidence(slim)
    assert fv.direction_tier(slim) != "unk" or str(combo.get("lean") or "") in (
        "Neutral", "Long vol", "Short vol", "Pin at middle", "Away from middle", "Unclear",
    )
    # 远腿 bid=0 仍是有效报价，不能因为买价为 0 就把整张价差打成没有证据
    assert all(
        nbbo.quote_valid_for_direction(leg.get("bid"), leg.get("ask"), leg.get("quote_ts"), leg.get("ns") or slim.get("ns"))
        for leg in slim["legs"]
    )


def test_missing_bid_is_still_no_quote():
    assert not nbbo.quote_valid_for_direction(None, 0.05, OPEN_NS - 10, OPEN_NS)
    assert nbbo.quote_valid_for_direction(0.0, 0.05, OPEN_NS - 10, OPEN_NS)


def test_coalescer_attaches_causal_quote_on_trade():
    c = QuoteCoalescer(enabled=True, preserve_pre_trade_quote=True)
    t0 = 1_798_550_000_000_000_000
    sym = "NVDA270115C00200000"
    c.feed([
        {"T": "q", "S": sym, "bp": 4.80, "ap": 5.06, "bs": 25, "as": 30, "t": t0 + 2},
        {"T": "t", "S": sym, "p": 5.05, "s": 2200, "t": t0 + 10, "i": "tr1", "c": "I", "x": "C"},
    ])
    rows, _, _ = c.pop_batch(flush_quotes=True)
    trade = next(m for m in rows if m.get("T") == "t")
    assert trade["_causal_bid"] == 4.80 and trade["_causal_ask"] == 5.06
    assert trade["_causal_quote_ts"] == t0 + 2
    assert trade["t"] == t0 + 10


def test_data_row_with_top_level_quote_ts_stays_bull():
    slim = {
        "ticker": "NVDA", "time": "09:35:00", "money": 1_515_000.0, "side": "bull", "lean": "Bullish",
        "multi": False, "name": "Call", "name_en": "Single Call", "ocim_direction": "BULL",
        "ns": OPEN_NS, "bid": 9.90, "ask": 10.10, "quote_ts": OPEN_NS - 40_000_000,
        "legs": [{"symbol": occ("NVDA", "C", 200), "right": "C", "price": 10.10,
                  "bid": 9.90, "ask": 10.10, "ns": OPEN_NS}],
    }
    assert fv.direction_tier(slim) == "bull"
    assert fv.flow_view(slim)["badge"] == "BULL"


def test_compare_script_applies_recovered_quote_and_streams_once(tmp_path):
    import subprocess
    day = tmp_path / "nbbo_quotes" / DAY
    day.mkdir(parents=True)
    symbol = occ("NVDA", "C", 200)
    ns = OPEN_NS
    q_ns = ns - 40_000_000
    (day / "09.jsonl").write_text(json.dumps({
        "symbol": symbol, "bid": 9.90, "ask": 10.10, "quote_ts": q_ns,
    }) + "\n", encoding="utf-8")
    (day / "10.jsonl").write_text(json.dumps({
        "symbol": symbol, "bid": 9.80, "ask": 10.00, "quote_ts": ns + 5_000_000,
    }) + "\n", encoding="utf-8")
    data = {
        "options": [{
            "symbol": symbol, "ns": ns, "price": 10.10, "size": 1500, "right": "C",
            "side": "bull", "ocim_direction": "BULL", "bid": 9.90, "ask": 10.10,
            "legs": [{"symbol": symbol, "right": "C", "price": 10.10, "bid": 9.90, "ask": 10.10}],
        }]
    }
    data_path = tmp_path / "data.json"
    data_path.write_text(json.dumps(data), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "compare_407_item2_quotes.py"),
         "--data-json", str(data_path), "--nbbo-quotes-dir", str(day), "--day", DAY],
        check=False, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "after   BULL 1" in proc.stdout
    assert "recovered with tape/index quote" in proc.stdout
    assert "nbbo_quotes 1/2" in proc.stderr and "nbbo_quotes 2/2" in proc.stderr
    assert "#401 recompute disagree: 0" in proc.stdout


def test_history_keeps_trade_time_quote_after_many_later_quotes(tmp_path):
    tape = make_tape(tmp_path)
    symbol = occ("NVDA", "C", 200)
    ns = OPEN_NS
    q_ns = ns - 40_000_000
    _ingest(tape, symbol, 9.90, 10.10, q_ns)
    for i in range(48):
        _ingest(tape, symbol, 9.50, 9.70, ns + 2_000_000 + i)
    got = tape.lookup_causal_quote(symbol, ns)
    assert got == [9.90, 10.10, q_ns]


def _run_compare(tmp_path, options, name="data.json"):
    import subprocess
    data_path = tmp_path / name
    data_path.write_text(json.dumps({"options": options}), encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "compare_407_item2_quotes.py"),
         "--data-json", str(data_path), "--day", DAY],
        check=False, capture_output=True, text=True,
    )


def test_order_133_put_below_bid_is_bull(tmp_path):
    # SPX put 193.00 vs 193.50/194.30：卖在买价下方，主动卖 Put → BULL
    ns = OPEN_NS
    proc = _run_compare(tmp_path, [{
        "id": 133, "symbol": occ("SPX", "P", 6800), "ns": ns, "price": 193.00, "size": 20, "right": "P",
        "side": "bear", "ocim_direction": "BEAR",
        "bid": 193.50, "ask": 194.30, "quote_ts": ns - 40_000_000,
        "legs": [{"symbol": occ("SPX", "P", 6800), "right": "P", "price": 193.00,
                  "bid": 193.50, "ask": 194.30, "quote_ts": ns - 40_000_000, "ns": ns}],
    }])
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "after   BULL 1  BEAR 0" in proc.stdout


def test_order_5274_put_above_ask_is_bear(tmp_path):
    # SPX put 178.38 vs 177.30/178.10：买在卖价上方，主动买 Put → BEAR
    ns = OPEN_NS
    proc = _run_compare(tmp_path, [{
        "id": 5274, "symbol": occ("SPX", "P", 6800), "ns": ns, "price": 178.38, "size": 20, "right": "P",
        "side": "bull", "ocim_direction": "BULL",
        "bid": 177.30, "ask": 178.10, "quote_ts": ns - 40_000_000,
        "legs": [{"symbol": occ("SPX", "P", 6800), "right": "P", "price": 178.38,
                  "bid": 177.30, "ask": 178.10, "quote_ts": ns - 40_000_000, "ns": ns}],
    }])
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "after   BULL 0  BEAR 1" in proc.stdout


def test_order_6181_put_mid_band_is_unknown(tmp_path):
    # MU put 154.50 vs 152.55/156.45 = 50% → ?
    ns = OPEN_NS
    proc = _run_compare(tmp_path, [{
        "id": 6181, "symbol": occ("MU", "P", 150), "ns": ns, "price": 154.50, "size": 20, "right": "P",
        "side": "bear", "ocim_direction": "BEAR",
        "bid": 152.55, "ask": 156.45, "quote_ts": ns - 40_000_000,
        "legs": [{"symbol": occ("MU", "P", 150), "right": "P", "price": 154.50,
                  "bid": 152.55, "ask": 156.45, "quote_ts": ns - 40_000_000, "ns": ns}],
    }])
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "after   BULL 0  BEAR 0  NEUT 0  ? 1" in proc.stdout


def test_order_302_put_spread_net_price_is_bull(tmp_path):
    ns = OPEN_NS
    q_ns = ns - 20_000_000
    low, high = occ("MU", "P", 100), occ("MU", "P", 110)
    proc = _run_compare(tmp_path, [{
        "id": 302, "multi": True, "ns": ns, "side": "unk", "ocim_direction": "UNKNOWN",
        "name_en": "Put Spread",
        "legs": [
            {"symbol": low, "right": "P", "strike": 100, "price": 2.18, "size": 100,
             "bid": 2.00, "ask": 2.20, "quote_ts": q_ns, "ns": ns},
            {"symbol": high, "right": "P", "strike": 110, "price": 5.02, "size": 100,
             "bid": 5.00, "ask": 5.20, "quote_ts": q_ns, "ns": ns},
        ],
    }])
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "after   BULL 1" in proc.stdout


def test_order_3098_calendar_is_neut(tmp_path):
    ns = OPEN_NS
    q_ns = ns - 20_000_000
    near, far = occ("SPX", "C", 6800, "2027-01-15"), occ("SPX", "C", 6800, "2027-02-19")
    proc = _run_compare(tmp_path, [{
        "id": 3098, "multi": True, "ns": ns, "side": "unk", "ocim_direction": "UNKNOWN",
        "name_en": "Call Calendar",
        "legs": [
            {"symbol": near, "right": "C", "strike": 6800, "exp": "2027-01-15", "price": 10.0, "size": 10,
             "bid": 9.8, "ask": 10.2, "quote_ts": q_ns, "ns": ns},
            {"symbol": far, "right": "C", "strike": 6800, "exp": "2027-02-19", "price": 14.0, "size": 10,
             "bid": 13.8, "ask": 14.2, "quote_ts": q_ns, "ns": ns},
        ],
    }])
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "after   BULL 0  BEAR 0  NEUT 1" in proc.stdout


def test_stock_tied_and_floor_have_no_direction(tmp_path):
    ns = OPEN_NS
    q_ns = ns - 20_000_000
    symbol = occ("NVDA", "C", 200)
    proc = _run_compare(tmp_path, [
        {
            "id": 1446, "symbol": symbol, "ns": ns, "price": 10.10, "size": 1500, "right": "C",
            "side": "bull", "ocim_direction": "BULL", "codes": "n",
            "bid": 9.90, "ask": 10.10, "quote_ts": q_ns,
            "legs": [{"symbol": symbol, "right": "C", "price": 10.10, "bid": 9.90, "ask": 10.10,
                      "quote_ts": q_ns, "ns": ns}],
        },
        {
            "symbol": symbol, "ns": ns + 1, "price": 10.10, "size": 1500, "right": "C",
            "side": "bull", "ocim_direction": "BULL", "condition": "F",
            "bid": 9.90, "ask": 10.10, "quote_ts": q_ns,
            "legs": [{"symbol": symbol, "right": "C", "price": 10.10, "bid": 9.90, "ask": 10.10,
                      "quote_ts": q_ns, "ns": ns + 1}],
        },
    ])
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "after   BULL 1  BEAR 0  NEUT 0  ? 1" in proc.stdout


def test_incomplete_multileg_and_abnormal_quote_are_unknown(tmp_path):
    ns = OPEN_NS
    q_ns = ns - 20_000_000
    symbol = occ("NVDA", "C", 200)
    proc = _run_compare(tmp_path, [
        {
            "multi": True, "symbol": symbol, "ns": ns, "price": 10.10, "size": 100, "right": "C",
            "side": "bull", "ocim_direction": "BULL", "condition_flags": {"multi_leg": True},
            "bid": 9.90, "ask": 10.10, "quote_ts": q_ns,
            "legs": [{"symbol": symbol, "right": "C", "price": 10.10, "bid": 9.90, "ask": 10.10,
                      "quote_ts": q_ns, "ns": ns}],
        },
        {
            "symbol": symbol, "ns": ns + 2, "price": 10.10, "size": 1500, "right": "C",
            "side": "bull", "ocim_direction": "BULL", "quote_quality": "ABNORMAL_QUOTE",
            "bid": 9.90, "ask": 10.10, "quote_ts": q_ns,
            "legs": [{"symbol": symbol, "right": "C", "price": 10.10, "bid": 9.90, "ask": 10.10,
                      "quote_ts": q_ns, "ns": ns + 2, "quote_quality": "ABNORMAL_QUOTE"}],
        },
    ])
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "after   BULL 0  BEAR 0  NEUT 0  ? 2" in proc.stdout


def test_compare_recovers_late_quote_beyond_32_and_reads_sqlite_payload(tmp_path):
    import sqlite3
    import subprocess
    day = tmp_path / "nbbo_quotes" / DAY
    day.mkdir(parents=True)
    symbol = occ("NVDA", "C", 200)
    ns = OPEN_NS
    q_ns = ns - 40_000_000
    lines = [json.dumps({"symbol": symbol, "bid": 9.90, "ask": 10.10, "quote_ts": q_ns})]
    for i in range(40):
        lines.append(json.dumps({
            "symbol": symbol, "bid": 9.10, "ask": 9.30, "quote_ts": ns + 1_000_000 + i,
        }))
    (day / "09.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    ocim = tmp_path / "ocim01"
    ocim.mkdir()
    rec = {
        "symbol": symbol, "execution_ts": ns, "price": 10.10, "size": 1500, "right": "C",
        "premium": 1_515_000.0, "side": "unk", "ocim_direction": "UNKNOWN",
    }
    (ocim / f"{DAY}.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    db = ocim / f"{DAY}.index.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE large_orders (event_key TEXT PRIMARY KEY, trade_key TEXT, payload TEXT)")
    payload = dict(rec)
    payload.update({"bid": 9.90, "ask": 10.10, "quote_ts": q_ns, "ocim_direction": "UNKNOWN"})
    con.execute("INSERT INTO large_orders VALUES (?,?,?)", ("e1", "t1", json.dumps(payload)))
    con.commit()
    con.close()
    data = {
        "options": [{
            "symbol": symbol, "ns": ns, "price": 10.10, "size": 1500, "right": "C",
            "side": "unk", "ocim_direction": "UNKNOWN",
            "legs": [{"symbol": symbol, "right": "C", "price": 10.10, "ns": ns}],
        }]
    }
    data_path = tmp_path / "data.json"
    data_path.write_text(json.dumps(data), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "compare_407_item2_quotes.py"),
         "--data-json", str(data_path), "--ocim-dir", str(ocim),
         "--index-sqlite", str(db), "--nbbo-quotes-dir", str(day), "--day", DAY],
        check=False, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "/data  orders 1" in proc.stdout
    assert "ocim  orders 1" in proc.stdout
    assert proc.stdout.count("after   BULL 1") == 2
    assert "recovered with tape/index quote 0-1.5s before trade: 1" in proc.stdout


def test_compare_script_fails_on_lost_or_flipped_valid_quote(monkeypatch):
    import compare_407_item2_quotes as cmp
    row = {
        "symbol": occ("NVDA", "C", 200), "ns": OPEN_NS, "price": 10.10, "size": 1500, "right": "C",
        "side": "bull", "ocim_direction": "BULL",
        "bid": 9.90, "ask": 10.10, "quote_ts": OPEN_NS - 20_000_000,
        "legs": [{"symbol": occ("NVDA", "C", 200), "right": "C", "price": 10.10,
                  "bid": 9.90, "ask": 10.10, "quote_ts": OPEN_NS - 20_000_000, "ns": OPEN_NS}],
    }
    monkeypatch.setattr(cmp, "apply_after", lambda _row: ("?", False))
    code, stats = cmp.compare_orders([row], "/data", [True])
    assert code == 1 and stats["disagree"] == 1
    monkeypatch.setattr(cmp, "apply_after", lambda _row: ("BEAR", False))
    code, stats = cmp.compare_orders([dict(row)], "/data", [True])
    assert code == 1 and stats["disagree"] == 1


def test_compare_fails_when_valid_quote_loses_direction(tmp_path):
    import subprocess
    symbol = occ("NVDA", "C", 200)
    ns = OPEN_NS
    data = {
        "options": [{
            "symbol": symbol, "ns": ns, "price": 10.10, "size": 1500, "right": "C",
            "side": "bull", "ocim_direction": "BULL",
            "legs": [{"symbol": symbol, "right": "C", "price": 10.10, "ns": ns}],
        }]
    }
    data_path = tmp_path / "data.json"
    data_path.write_text(json.dumps(data), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "compare_407_item2_quotes.py"),
         "--data-json", str(data_path), "--day", DAY],
        check=False, capture_output=True, text=True,
    )
    # No quote: direction becomes ?, but that is not a valid-fresh-quote loss.
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "after   BULL 0" in proc.stdout

    data["options"][0]["bid"] = 9.90
    data["options"][0]["ask"] = 10.10
    data["options"][0]["quote_ts"] = ns - 20_000_000
    data["options"][0]["legs"][0].update({"bid": 9.90, "ask": 10.10, "quote_ts": ns - 20_000_000})
    data_path.write_text(json.dumps(data), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "compare_407_item2_quotes.py"),
         "--data-json", str(data_path), "--day", DAY],
        check=False, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "after   BULL 1" in proc.stdout


def test_401_mid_band_is_unknown_with_valid_quote():
    # 位置 55% 在 40–60 之间：有报价也不标多空
    slim = {
        "ticker": "NVDA", "time": "09:35:00", "money": 1_515_000.0, "side": "unk", "lean": "Unclear",
        "multi": False, "name": "Call", "name_en": "Single Call", "ocim_direction": "UNKNOWN",
        "ns": OPEN_NS, "bid": 9.90, "ask": 10.10, "quote_ts": OPEN_NS - 40_000_000,
        "legs": [{"symbol": occ("NVDA", "C", 200), "right": "C", "price": 10.01,
                  "bid": 9.90, "ask": 10.10, "ns": OPEN_NS, "quote_ts": OPEN_NS - 40_000_000}],
    }
    assert fv.direction_tier(slim) == "unk"
    assert fv.option_aggressor(slim["legs"][0])["aggressor"] is None


def test_hand_fixture_and_day_filter(tmp_path):
    import compare_407_item2_quotes as cmp
    assert cmp.check_hand_fixture() == 0
    day29 = pd.Timestamp("2026-12-29 15:00", tz="America/New_York").tz_convert("UTC").value
    day30 = pd.Timestamp("2026-12-30 10:00", tz="America/New_York").tz_convert("UTC").value
    kept = cmp.filter_day([{"ns": day29, "symbol": "A"}, {"ns": day30, "symbol": "B"}], "2026-12-29")
    assert [r["symbol"] for r in kept] == ["A"]


def test_risk_reversal_uses_leg_sides_not_strangle_label(tmp_path):
    ns = OPEN_NS
    q_ns = ns - 20_000_000
    proc = _run_compare(tmp_path, [{
        "multi": True, "ns": ns, "name_en": "STRANGLE_OR_RISK_REVERSAL", "ocim_direction": "NEUT",
        "legs": [
            {"symbol": occ("SPX", "C", 6800), "right": "C", "strike": 6800, "price": 10.10, "size": 10,
             "act": "买", "bid": 9.90, "ask": 10.10, "quote_ts": q_ns, "ns": ns},
            {"symbol": occ("SPX", "P", 6700), "right": "P", "strike": 6700, "price": 4.00, "size": 10,
             "act": "卖", "bid": 4.00, "ask": 4.20, "quote_ts": q_ns, "ns": ns},
        ],
    }])
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "after   BULL 1" in proc.stdout
    assert "fixture" not in proc.stdout or "PASS: hand-checked fixture labels match" in proc.stdout


def test_empty_hand_fixture_fails(tmp_path, monkeypatch):
    import compare_407_item2_quotes as cmp
    empty = tmp_path / "empty.json"
    empty.write_text('{"orders": []}', encoding="utf-8")
    monkeypatch.setattr(cmp, "ROOT", tmp_path)
    (tmp_path / "tests" / "fixtures").mkdir(parents=True)
    (tmp_path / "tests" / "fixtures" / "compare_407_handcheck.json").write_text('{"orders": []}', encoding="utf-8")
    assert cmp.check_hand_fixture() == 1


def test_quote_watch_expires_on_prune_without_a_new_add(tmp_path):
    from quant_lab import live_quote_engine as lqe
    tape = make_tape(tmp_path)
    now = OPEN_NS
    tape.market_ns = now
    tape.note_quote_watch("SPXW270115C00001000", now - lqe.QUOTE_WATCH_IDLE_NS - 1)
    tape.quote_watch_seen["SPXW270115C00001000"] = now - lqe.QUOTE_WATCH_IDLE_NS - 1
    tape.quote_engine._next_prune_at = 0.0
    tape.quote_engine._bound_quote_rings_unlocked()
    assert "SPXW270115C00001000" not in tape.quote_watch


def test_quote_watch_expires_and_respects_cap(tmp_path):
    from quant_lab import live_quote_engine as lqe
    tape = make_tape(tmp_path)
    now = OPEN_NS
    tape.market_ns = now
    for i in range(lqe.QUOTE_WATCH_MAX + 5):
        tape.note_quote_watch(f"SPXW270115C{i:05d}000", now)
    assert len(tape.quote_watch) == lqe.QUOTE_WATCH_MAX
    old = next(iter(tape.quote_watch))
    tape.quote_watch_seen[old] = now - lqe.QUOTE_WATCH_IDLE_NS - 1
    tape.expire_quote_watch(now)
    assert old not in tape.quote_watch


def test_old_stored_bull_without_quotes_displays_unknown_and_file_untouched(tmp_path):
    path = tmp_path / "ocim01" / f"{DAY}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "schema": "sqrc-ocim-01-v1", "symbol": occ("NVDA", "C", 200), "price": 10.1, "size": 1500,
        "execution_ts": OPEN_NS, "side": "bull", "ocim_direction": "BULL", "trade_id": "hist-1",
        "premium": 1_515_000.0,
    }
    path.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    before = path.read_text(encoding="utf-8")
    slim = {
        "ticker": "NVDA", "time": "09:35:00", "money": 1_515_000.0, "side": "bull", "lean": "Bullish",
        "multi": False, "name": "Call", "name_en": "Single Call", "ocim_direction": "BULL", "ns": OPEN_NS,
        "legs": [{"symbol": rec["symbol"], "right": "C", "price": 10.1, "bid": None, "ask": None, "quote_ts": None, "ns": OPEN_NS}],
    }
    assert fv.direction_tier(slim) == "unk"
    assert path.read_text(encoding="utf-8") == before
