"""SQRC看盘：重启恢复方向、盘中不回退旧存档、OCIM-01 只追加、单腿有盘口就定向。"""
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

HTML = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")
DAY = "2026-12-28"
PREV = "2026-12-24"
BOUNDS = (pd.Timestamp(f"{DAY} 09:30", tz=ad.NY), pd.Timestamp(f"{DAY} 16:00", tz=ad.NY))
AT = "2026-12-28T19:38:36.000000000Z"


def make_tape(tmp_path: Path) -> lt.Tape:
    t = lt.Tape(["SPY", "QQQ", "NVDA", "SPX"])
    t.nbbo_dir = tmp_path / "nbbo"
    t.dark_dir = tmp_path / "dark"
    t.ocim01_dir = tmp_path / "ocim01"
    t.reset_stock(DAY, BOUNDS)
    t.reset_option(DAY, BOUNDS)
    t.paths = {
        "NVDA": pd.Series([200.0], index=[BOUNDS[0]]),
        "SPY": pd.Series([700.0], index=[BOUNDS[0]]),
        "QQQ": pd.Series([500.0], index=[BOUNDS[0]]),
        "SPX": pd.Series([6800.0], index=[BOUNDS[0]]),
    }
    t.ratio = {"SPX": 10.0}
    t.set_watchlist(["QQQ", "SPY", "IWM", "TSLA", "SPCX", "SPX", "MU", "GOOGL", "NVDA", "AVGO", "VST", "SMH"])
    t.option_live = lambda: True
    t.active = lambda: True
    return t


def occ(ticker, right, strike, exp="2027-01-15"):
    return f"{ticker}{exp[2:4]}{exp[5:7]}{exp[8:]}{right}{int(round(strike * 1000)):08d}"


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0


def test_single_leg_with_causal_bid_ask_is_not_unk(tmp_path):
    tape = make_tape(tmp_path)
    ns = lt.sides.trade_ns(AT)
    q_ns = ns - 80_000_000
    symbol = occ("SPX", "C", 6800)
    tape.ingest_snapshot_quotes({symbol: {"latestQuote": {
        "bp": 196.4, "ap": 197.2, "t": pd.Timestamp(q_ns, tz="UTC").isoformat(), "bs": 4, "as": 5,
    }}})
    found = tape.option_trade({
        "symbol": symbol, "premium": 197.2 * 160 * 100, "size": 160, "multi": False,
        "time": pd.Timestamp(ns, tz="UTC").isoformat(), "price": 197.2, "codes": "",
    })
    assert found is not None
    tape.options.add([found])
    tape.made = (-1, 0.0, -1)
    tape.combine()
    order = tape.orders[0]
    assert order["side"] == "bull"
    assert order["ocim_direction"] == "BULL"
    slim = tape.state()["options"][0]
    assert slim["bid"] == 196.4 and slim["ask"] == 197.2
    assert slim["side"] == "bull"


def test_midpoint_skew_and_tick_rule_classify_single_leg(tmp_path):
    tape = make_tape(tmp_path)
    ns = lt.sides.trade_ns(AT)
    symbol = occ("SPX", "C", 6800)
    row = {
        "symbol": symbol, "right": "C", "price": 196.9, "ns": ns, "size": 160,
        "q": [196.4, 197.2, ns - 50_000_000], "multi": False, "side": "unk",
    }
    assert tape.classify_single_leg(row) == "bull"
    row["price"] = 196.6
    assert tape.classify_single_leg(row) == "bear"
    row["price"] = 196.8
    row["prev"] = 196.5
    assert tape.classify_single_leg(row) == "mid"  # tick 只作备注，中间价不定向
    row["prev"] = None
    tape.opt_prints[symbol] = []
    assert tape.classify_single_leg(row) == "mid"


def test_restart_restores_ocim01_bid_ask_and_direction(tmp_path):
    tape = make_tape(tmp_path)
    ns = lt.sides.trade_ns(AT)
    q_ns = ns - 40_000_000
    symbol = occ("NVDA", "C", 200)
    rec = build_record(
        source="live_8765", symbol=symbol, price=10.10, size=1500, execution_ts=ns,
        received_at=ns + 10, bid=9.90, ask=10.10, quote_ts=q_ns, trade_id="rst-1",
    )
    path = tmp_path / "ocim01" / f"{DAY}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    append_jsonl(path, [rec])
    before = path.stat().st_size

    restarted = make_tape(tmp_path)
    assert restarted.options.all(), "restart should restore today's OCIM-01 display prints"
    row = restarted.options.all()[0]
    assert row["q"][0] == 9.90 and row["q"][1] == 10.10
    assert row["side"] == "bull"
    restarted.persist_ocim01_sidecar(force=True)
    from quant_lab.live_record_io import load_sidecar
    lines = load_sidecar(path)
    assert any(x.get("trade_id") == "rst-1" for x in lines)
    assert path.stat().st_size >= before


def test_ocim01_persist_appends_and_never_truncates(tmp_path):
    tape = make_tape(tmp_path)
    ns = lt.sides.trade_ns(AT)
    symbol = occ("NVDA", "C", 200)
    first = build_record(
        source="live_8765", symbol=symbol, price=10.10, size=1500, execution_ts=ns,
        received_at=ns + 10, bid=9.90, ask=10.10, quote_ts=ns - 20_000_000, trade_id="keep-1",
    )
    path = tmp_path / "ocim01" / f"{DAY}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    append_jsonl(path, [first])
    original = path.read_text(encoding="utf-8")

    tape.ocim01 = lt.RecordBook()
    tape._ocim01_loaded_day = None
    tape._ocim01_persisted_keys = set()
    tape.persist_ocim01_sidecar(force=True)
    assert path.read_text(encoding="utf-8") == original

    tape.load_ocim01_sidecar(DAY)
    tape.record_ocim01_trades([{
        "symbol": symbol, "premium": 10.10 * 1500 * 100, "size": 1500, "multi": False,
        "time": ns + 1_000_000, "price": 10.10, "codes": "", "exchange": "C", "trade_id": "keep-2",
    }], received_at=ns + 20)
    tape.persist_ocim01_sidecar(force=True)
    from quant_lab.live_record_io import load_sidecar
    rows = load_sidecar(path)
    ids = {x.get("trade_id") for x in rows}
    assert "keep-1" in ids and "keep-2" in ids
    assert path.read_text(encoding="utf-8") == original


def test_live_session_does_not_keep_prior_archive_fallback(tmp_path):
    tape = make_tape(tmp_path)
    tape.archive = lambda box, day: b"x" if day == PREV else None
    tape.archive_list = lambda box: [PREV]
    tape.option_fallback_day = PREV
    tape.option_sync = "私库 8015 笔，窗口多 140 笔；显示最近交易日 2026-12-24"
    ns = lt.sides.trade_ns(AT)
    symbol = occ("NVDA", "C", 200)
    found = tape.option_trade({
        "symbol": symbol, "premium": 10.10 * 1500 * 100, "size": 1500, "multi": False,
        "time": pd.Timestamp(ns, tz="UTC").isoformat(), "price": 10.10, "codes": "",
    })
    tape.options.add([found])
    tape.adopt_live_option_session()
    assert tape.option_fallback_day is None
    state = tape.state()
    assert state["option_fallback_day"] in (None, "")
    assert state["option_day"] == DAY
    assert "显示最近交易日" not in str(state.get("option_sync") or "")


def test_closed_hours_can_still_fallback_to_prior_archive():
    tape = lt.Tape(["SPY", "NVDA"])
    tape.set_watchlist(["SPY", "NVDA"])
    tape.reset_stock(DAY, BOUNDS)
    tape.reset_option(PREV, (pd.Timestamp(f"{PREV} 09:30", tz=ad.NY), pd.Timestamp(f"{PREV} 16:00", tz=ad.NY)))
    tape.option_live = lambda: False
    tape.active = lambda: False
    import io
    import option_trades_store as os_
    opt = dict(zip(os_.COLS, [PREV, "10:00:00.123", "NVDA", "NVDA270115C00200000", "2027-01-15", "看涨", 200, 10.0, 2000, 2_000_000, "", "I", 9.8, 10.2, "看多", 5000, "", "", ""], strict=True))
    buf = io.BytesIO()
    pd.DataFrame([opt]).to_csv(buf, index=False)
    tape.archive = lambda box, day: buf.getvalue() if box == "option_trades" and day == PREV else None
    tape.archive_list = lambda box: [PREV]
    tape.fallback_closed()
    assert tape.options.rows
    assert tape.option_fallback_day in (None, PREV)


def test_dark_sidecar_restore_has_at_and_color_dark_survives(tmp_path, monkeypatch):
    tape = make_tape(tmp_path)
    ns = lt.sides.trade_ns("2026-12-28T15:15:00Z")
    tape.dark.add([(("NVDA", ns, 200.0, 6000.0), {
        "ns": ns, "time": "10:15:00", "ticker": "NVDA", "price": 200.0, "size": 6000.0,
        "money": 1_200_000.0, "when": "", "side": "unk", "q": None, "ultra": False, "prev": 199.5,
    })])
    tape.persist_dark_sidecar(force=True)
    restarted = make_tape(tmp_path)
    restarted.reset_stock(DAY, BOUNDS)
    row = restarted.dark.all()[0]
    assert row.get("at") is not None
    restarted.colorless = [row]
    monkeypatch.setattr(lt.db, "prior_quote", lambda *a, **k: {"bp": 199.9, "ap": 200.1})

    class Pool:
        def map(self, fn, rows):
            return [fn(r) for r in rows]

    restarted.color_dark(Pool())
    assert row.get("at") is not None
    assert row["side"] in {"bull", "bear", "unk"}


def test_html_shows_mobile_direction_badge_next_to_symbol():
    assert "tone-inline" in HTML
    assert "TIER[tier]" in HTML
    assert "BULL" in HTML and "BEAR" in HTML and "NEUT" in HTML
    assert "liveToday" in HTML
    assert "function optItem" in HTML
