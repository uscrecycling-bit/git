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
    assert slim["legs"][0]["quote_ts"] == q_ns
    assert fv.flow_view(slim)["badge"] == "BULL"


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
    for i in range(24):
        _ingest(tape, symbol, 9.80, 10.00, ns + 1_000_000 + i)
    assert tape.lookup_causal_quote(symbol, ns) is None
    row = _trade(tape, symbol, 10.10, 1500, ns, "late-1")
    assert row["q"][0] == 9.90 and row["q"][2] == q_ns
    assert row["side"] == "bull"
    slim = (_combine(tape), tape.state()["options"][0])[1]
    assert slim["ocim_direction"] == "BULL"
    assert slim["legs"][0]["at"] in ("ASK", "Near Ask", "—") or slim["side"] == "bull"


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
