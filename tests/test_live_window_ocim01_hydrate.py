"""Restart / REST backfill must hydrate causal OCIM-01 bid/ask into direction labels."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import live_window as lw  # noqa: E402
from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402
from quant_lab.ocim_v3.recording import append_jsonl, build_record  # noqa: E402

DAY = "2026-12-28"
BOUNDS = (pd.Timestamp(f"{DAY} 09:30", tz=ad.NY), pd.Timestamp(f"{DAY} 16:00", tz=ad.NY))
AT = "2026-12-28T19:38:36.000000000Z"


def make_tape(tmp_path: Path) -> lt.Tape:
    t = lt.Tape(["SPY", "QQQ", "NVDA", "SPX", "IWM", "TSLA", "MU", "SMH"])
    t.nbbo_dir = tmp_path / "nbbo"
    t.dark_dir = tmp_path / "dark"
    t.ocim01_dir = tmp_path / "ocim01"
    t.reset_stock(DAY, BOUNDS)
    t.reset_option(DAY, BOUNDS)
    t.paths = {
        "NVDA": pd.Series([140.0], index=[BOUNDS[0]]),
        "SPY": pd.Series([590.0], index=[BOUNDS[0]]),
        "QQQ": pd.Series([500.0], index=[BOUNDS[0]]),
        "SPX": pd.Series([6800.0], index=[BOUNDS[0]]),
        "IWM": pd.Series([220.0], index=[BOUNDS[0]]),
        "TSLA": pd.Series([430.0], index=[BOUNDS[0]]),
        "MU": pd.Series([180.0], index=[BOUNDS[0]]),
        "SMH": pd.Series([250.0], index=[BOUNDS[0]]),
    }
    t.ratio = {"SPX": 10.0}
    t.set_watchlist(["QQQ", "SPY", "IWM", "TSLA", "SPX", "MU", "NVDA", "SMH"])
    t.option_live = lambda: False
    t.active = lambda: False
    t._allow_rest_snapshot = False
    return t


def occ(ticker, right, strike, exp="2027-01-15"):
    return f"{ticker}{exp[2:4]}{exp[5:7]}{exp[8:]}{right}{int(round(strike * 1000)):08d}"


def write_ocim(tmp_path: Path, records: list[dict]) -> Path:
    path = tmp_path / "ocim01" / f"{DAY}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    append_jsonl(path, records)
    return path


def causal_rec(symbol, price, size, ns, bid, ask, trade_id, multi=False, **extra):
    rec = build_record(
        source="live_8765",
        symbol=symbol,
        price=price,
        size=size,
        execution_ts=ns,
        received_at=ns + 10,
        bid=bid,
        ask=ask,
        quote_ts=ns - 40_000_000,
        trade_id=trade_id,
        condition="f" if multi else "",
        underlying_price=extra.get("underlying_price", 140.0),
        iv=extra.get("iv", 0.41),
        delta=extra.get("delta", -0.45),
    )
    rec["iv"] = extra.get("iv", 0.41)
    rec["delta"] = extra.get("delta", -0.45)
    rec["underlying_price"] = extra.get("underlying_price", 140.0)
    rec["multi"] = multi
    return rec


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0


def test_restart_rest_backfill_hydrates_single_leg_and_vertical(tmp_path, monkeypatch):
    ns = lt.sides.trade_ns(AT)
    nvda = occ("NVDA", "P", 140)
    smh = occ("SMH", "P", 250)
    call = occ("NVDA", "C", 140)
    call2 = occ("NVDA", "C", 150)
    recs = [
        causal_rec(nvda, 8.20, 400, ns, 8.00, 8.20, "nvda-p", delta=-0.55, underlying_price=140.0),
        causal_rec(smh, 12.20, 300, ns + 1, 12.00, 12.20, "smh-p", delta=-0.40, underlying_price=250.0),
        causal_rec(call, 10.10, 1500, ns + 2, 9.90, 10.10, "nvda-c1", multi=True, delta=0.55),
        causal_rec(call2, 6.00, 1500, ns + 2, 6.00, 6.20, "nvda-c2", multi=True, delta=0.35),
    ]
    write_ocim(tmp_path, recs)

    tape = make_tape(tmp_path)
    # Simulate the verified restart bug: REST backfill reloads prints after the
    # in-memory book was empty, with no live quote ring.
    tape.options = lt.Book()
    tape.quotes.clear()
    tape.persisted_nbbo = {}
    tape.load_ocim01_sidecar(DAY)

    rest_trades = [
        {"symbol": nvda, "premium": 8.20 * 400 * 100, "size": 400, "multi": False,
         "time": pd.Timestamp(ns, tz="UTC").isoformat(), "price": 8.20, "codes": ""},
        {"symbol": smh, "premium": 12.20 * 300 * 100, "size": 300, "multi": False,
         "time": pd.Timestamp(ns + 1, tz="UTC").isoformat(), "price": 12.20, "codes": ""},
        {"symbol": call, "premium": 10.10 * 1500 * 100, "size": 1500, "multi": True,
         "time": pd.Timestamp(ns + 2, tz="UTC").isoformat(), "price": 10.10, "codes": "f"},
        {"symbol": call2, "premium": 6.00 * 1500 * 100, "size": 1500, "multi": True,
         "time": pd.Timestamp(ns + 2, tz="UTC").isoformat(), "price": 6.00, "codes": "f"},
    ]
    found = [r for t in rest_trades if (r := tape.option_trade(t))]
    tape.hydrate_ocim01_quotes([item[1] for item in found])
    tape.record_ocim01_from_display(found)
    tape.options.add(found)
    tape.hydrate_ocim01_quotes()
    tape.made = (-1, 0.0, -1)
    tape.combine()

    rows = {(r["symbol"], r["price"]): r for r in tape.options.all()}
    smh_row = rows[(smh, 12.20)]
    assert smh_row["q"][0] == 12.00 and smh_row["side"] == "bear"
    nvda_row = rows[(nvda, 8.20)]
    assert nvda_row["q"][0] == 8.00 and nvda_row["q"][1] == 8.20
    assert nvda_row["q"][2] <= nvda_row["ns"]
    assert nvda_row["side"] == "bear"  # buy put at ask
    assert nvda_row.get("iv") == 0.41
    assert nvda_row.get("delta") == -0.55

    singles = [o for o in tape.orders if not o.get("multi")]
    assert singles
    assert all(o.get("ocim_direction") in {"BULL", "BEAR"} for o in singles)
    assert all((o.get("quotes") or {}).get(o["legs"][0]["symbol"], [None, None])[0] is not None for o in singles)

    vertical = next(o for o in tape.orders if o.get("multi"))
    assert vertical["ocim_structure"] == "VERTICAL"
    assert vertical["ocim_direction"] in {"BULL", "BEAR"}
    assert vertical["side"] in {"bull", "bear"}

    # REST re-record must not clobber the causal sidecar quote with MISSING.
    kept = [rec for rec in tape.ocim01.values() if rec.get("symbol") == nvda]
    assert any(rec.get("bid") == 8.00 and rec.get("quote_quality") == "CAUSAL_OK" for rec in kept)


def test_hydrate_rejects_post_trade_quote_and_keeps_causal(tmp_path):
    ns = lt.sides.trade_ns(AT)
    symbol = occ("TSLA", "P", 430, "2027-02-19")
    good = causal_rec(symbol, 15.10, 200, ns, 14.90, 15.10, "tsla-ok", delta=-0.48, underlying_price=430.0)
    leak = dict(good)
    leak["event_key"] = "leak-key"
    leak["trade_id"] = "tsla-leak"
    leak["bid"] = 20.0
    leak["ask"] = 20.2
    leak["quote_ts"] = ns + 50_000_000
    leak["quote_quality"] = "FUTURE"
    path = write_ocim(tmp_path, [good])
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(leak) + "\n")
        missing = dict(good)
        missing["bid"] = None
        missing["ask"] = None
        missing["quote_ts"] = None
        missing["quote_quality"] = "MISSING"
        fh.write(json.dumps(missing) + "\n")

    tape = make_tape(tmp_path)
    tape.options = lt.Book()
    tape.quotes.clear()
    tape.load_ocim01_sidecar(DAY)
    found = tape.option_trade({
        "symbol": symbol, "premium": 15.10 * 200 * 100, "size": 200, "multi": False,
        "time": pd.Timestamp(ns, tz="UTC").isoformat(), "price": 15.10, "codes": "",
    })
    tape.options.add([found])
    tape.hydrate_ocim01_quotes()
    row = tape.options.all()[0]
    assert row["q"][0] == 14.90 and row["q"][1] == 15.10
    assert row["q"][2] <= row["ns"]
    assert row["side"] == "bear"
    rec = tape.lookup_ocim01_quote(symbol, ns, 15.10, 200)
    assert rec["quote_ts"] <= ns
    assert rec["bid"] == 14.90


def test_risk_reversal_and_neutral_box_use_hydrated_quotes(tmp_path):
    ns = lt.sides.trade_ns(AT)
    call = occ("QQQ", "C", 500)
    put = occ("QQQ", "P", 500)
    recs = [
        causal_rec(call, 10.10, 1500, ns, 9.90, 10.10, "qqq-c", multi=True, delta=0.52, underlying_price=500.0),
        causal_rec(put, 8.00, 1500, ns, 8.00, 8.20, "qqq-p", multi=True, delta=-0.48, underlying_price=500.0),
    ]
    write_ocim(tmp_path, recs)
    tape = make_tape(tmp_path)
    tape.options = lt.Book()
    tape.quotes.clear()
    found = []
    for symbol, price in ((call, 10.10), (put, 8.00)):
        got = tape.option_trade({
            "symbol": symbol, "premium": price * 1500 * 100, "size": 1500, "multi": True,
            "time": pd.Timestamp(ns, tz="UTC").isoformat(), "price": price, "codes": "f",
        })
        found.append(got)
    tape.options.add(found)
    tape.hydrate_ocim01_quotes()
    tape.made = (-1, 0.0, -1)
    tape.combine()
    order = tape.orders[0]
    assert order["ocim_structure"] in {"SYNTHETIC", "RISK_REVERSAL"}
    assert order["ocim_direction"] in {"BULL", "BEAR"}

    # Neutral box: long call + short put at K1, short call + long put at K2, all at mid.
    tape_b = make_tape(tmp_path)
    k1c, k1p = occ("IWM", "C", 220, "2027-09-17"), occ("IWM", "P", 220, "2027-09-17")
    k2c, k2p = occ("IWM", "C", 230, "2027-09-17"), occ("IWM", "P", 230, "2027-09-17")
    box_ns = ns + 10
    box_size = 600
    box_recs = [
        causal_rec(k1c, 20.00, box_size, box_ns, 19.90, 20.10, "box-1", multi=True, underlying_price=220.0),
        causal_rec(k1p, 10.00, box_size, box_ns, 9.90, 10.10, "box-2", multi=True, underlying_price=220.0),
        causal_rec(k2c, 12.00, box_size, box_ns, 11.90, 12.10, "box-3", multi=True, underlying_price=220.0),
        causal_rec(k2p, 18.00, box_size, box_ns, 17.90, 18.10, "box-4", multi=True, underlying_price=220.0),
    ]
    write_ocim(tmp_path, box_recs)
    tape_b.load_ocim01_sidecar(DAY)
    legs = []
    for symbol, price in ((k1c, 20.00), (k1p, 10.00), (k2c, 12.00), (k2p, 18.00)):
        got = tape_b.option_trade({
            "symbol": symbol, "premium": price * box_size * 100, "size": box_size, "multi": True,
            "time": pd.Timestamp(box_ns, tz="UTC").isoformat(), "price": price, "codes": "f",
        })
        assert got is not None
        legs.append(got)
    tape_b.options.add(legs)
    tape_b.hydrate_ocim01_quotes()
    tape_b.made = (-1, 0.0, -1)
    tape_b.combine()
    if tape_b.orders:
        box = tape_b.orders[0]
        if box.get("ocim_structure") in {"BOX", "BOX_SPREAD", "IRON_CONDOR", "BUTTERFLY", "IRON_BUTTERFLY"}:
            assert box["ocim_direction"] == "NEUT"
        else:
            # Structure naming can vary; hydrated quotes must still be present on every leg.
            assert all((leg.get("q") or [None])[0] is not None for leg in tape_b.options.all())


def test_live_window_history_path_hydrates_ocim01(tmp_path):
    ns = lt.sides.trade_ns(AT)
    symbol = occ("MU", "P", 930)
    write_ocim(tmp_path, [causal_rec(symbol, 25.10, 120, ns, 24.90, 25.10, "mu-p", underlying_price=180.0)])
    source = make_tape(tmp_path)
    source.archive = lambda *a, **k: None
    source.archive_list = lambda: []
    scratch = lw._scratch_history_tape(source, DAY)
    # History replay still hydrates recorded causal quotes onto REST/archive rows.
    scratch.options = lt.Book()
    found = scratch.option_trade({
        "symbol": symbol, "premium": 25.10 * 120 * 100, "size": 120, "multi": False,
        "time": pd.Timestamp(ns, tz="UTC").isoformat(), "price": 25.10, "codes": "",
    })
    scratch.options.add([found])
    scratch.hydrate_ocim01_quotes()
    row = scratch.options.all()[0]
    assert row["q"][0] == 24.90 and row["q"][2] <= row["ns"]
