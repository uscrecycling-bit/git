"""CSP shadow single-leg sides: replay vs simulated-live, causal quotes, parity."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab.csp_option_side import (  # noqa: E402
    HAS_CSP,
    PRODUCTION_WEIGHT,
    SideEngine,
    compare_sides,
    events_from_ocim_rows,
    load_replay_inputs,
    run_replay,
    run_simulated_live,
    shadow_enabled,
    write_shadow,
)
from quant_lab.ocim_v3.archive import write_archive  # noqa: E402
from quant_lab.ocim_v3.recording import build_record  # noqa: E402

csp = pytest.importorskip("csp")

DAY = "2026-12-28"
NS = 1_798_473_600_000_000_000
CALL = "NVDA270115C00200000"
PUT = "NVDA270115P00200000"


def _trade(i, *, symbol=CALL, price=10.10, size=1500, bid=9.90, ask=10.10, quote_lag_ns=40_000_000, **kw):
    ns = NS + i * 1_000_000_000
    rec = build_record(
        source="csp-fixture",
        symbol=symbol,
        price=price,
        size=size,
        execution_ts=ns,
        received_at=ns + 10,
        bid=bid,
        ask=ask,
        quote_ts=None if bid is None else ns - quote_lag_ns,
        trade_id=f"t{i}",
        condition=kw.pop("condition", ""),
    )
    rec.update(kw)
    return rec


def _quote(symbol, bid, ask, quote_ts):
    return {"symbol": symbol, "bid": bid, "ask": ask, "quote_ts": quote_ts, "received_at": quote_ts}


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0
    assert shadow_enabled(False) is False


def test_csp_is_available_on_linux():
    assert HAS_CSP is True
    assert csp.__version__


def test_replay_and_simulated_live_identical_sides(tmp_path):
    trades = [
        _trade(0, price=10.10),  # at ask → bull call
        _trade(1, price=9.90),  # at bid → bear call
        _trade(2, symbol=PUT, price=10.10, bid=9.90, ask=10.10),  # buy put → bear
        _trade(3, price=10.00, bid=9.90, ask=10.10),  # exact mid, no prev → mid
        _trade(4, price=10.00, bid=None, ask=None),  # missing quote, tick vs prior 10.00? prior different is 10.00 mid print
    ]
    # Give trade 4 a previous different print via trade 3 already on the tape (10.00).
    # Use a later distinct price so tick can fire when quote is missing.
    trades[4] = _trade(4, price=10.20, bid=None, ask=None)
    events_t, events_q = events_from_ocim_rows(trades, [])
    replay = run_replay(events_t, events_q)
    live = run_simulated_live(events_t, events_q)
    assert [r["side"] for r in replay] == [r["side"] for r in live]
    assert [r["k"] for r in replay] == [r["k"] for r in live]
    assert replay[0]["side"] == "bull"
    assert replay[1]["side"] == "bear"
    assert replay[2]["side"] == "bear"
    # Exact mid uses tick vs the previous different CALL print (9.90) → uptick → bull.
    assert replay[3]["side"] == "bull"
    assert replay[4]["side"] == "bull"  # missing quote, tick up from 10.00
    out = tmp_path / "shadow.jsonl"
    write_shadow(out, replay)
    assert out.is_file()


def test_future_quote_is_not_used():
    ns = NS
    trades = [_trade(0, price=10.10, bid=9.90, ask=10.10)]
    # Recorded quote is after the trade: must stay unused.
    trades[0]["quote_ts"] = ns + 50_000_000
    trades[0]["bid"] = 9.90
    trades[0]["ask"] = 10.10
    future_only = [_quote(CALL, 1.0, 1.2, ns + 80_000_000)]
    t_ev, q_ev = events_from_ocim_rows(trades, future_only)
    rows = run_replay(t_ev, q_ev)
    assert len(rows) == 1
    assert rows[0]["side"] == "unk"
    assert rows[0]["badge"] == "?"
    assert rows[0]["q_ns"] is None or rows[0]["q_ns"] <= ns


def test_causal_quote_used_and_later_quote_ignored():
    ns = NS
    trade = _trade(0, price=10.10, bid=None, ask=None)
    quotes = [
        _quote(CALL, 9.90, 10.10, ns - 20_000_000),  # causal
        _quote(CALL, 10.50, 10.70, ns + 10_000_000),  # future, must ignore
    ]
    t_ev, q_ev = events_from_ocim_rows([trade], quotes)
    rows = run_replay(t_ev, q_ev)
    assert rows[0]["side"] == "bull"
    assert rows[0]["q_ns"] == ns - 20_000_000
    assert rows[0]["src"] in {"Ask", "Near Ask"}


def test_unresolvable_stays_unknown():
    trade = _trade(0, price=10.00, bid=9.90, ask=10.10)  # exact mid, no previous print
    t_ev, q_ev = events_from_ocim_rows([trade], [])
    rows = run_replay(t_ev, q_ev)
    assert rows[0]["side"] == "mid"
    assert rows[0]["badge"] == "?"


def test_engine_matches_imported_live_classifier():
    trade = _trade(0, price=10.10)
    engine = SideEngine()
    t_ev, q_ev = events_from_ocim_rows([trade], [])
    for q in q_ev:
        engine.on_quote(q)
    got = engine.on_trade(t_ev[0])
    assert got["side"] == "bull"


def test_parquet_replay_roundtrip(tmp_path):
    trades = [_trade(0, price=10.10), _trade(1, price=9.90)]
    quotes = [_quote(CALL, 9.90, 10.10, NS - 40_000_000)]
    write_archive(
        tmp_path,
        DAY,
        trades=trades,
        quotes=quotes,
        matches=[],
        combos=[],
        format="parquet",
    )
    loaded_t, loaded_q = load_replay_inputs(DAY, parquet_root=tmp_path)
    rows = run_replay(loaded_t, loaded_q)
    assert [r["side"] for r in rows] == ["bull", "bear"]


def test_parity_tool_agreement_and_threshold(tmp_path):
    import csp_option_side_parity as parity

    trades = [_trade(0, price=10.10), _trade(1, price=9.90)]
    t_ev, q_ev = events_from_ocim_rows(trades, [])
    shadow = run_replay(t_ev, q_ev)
    shadow_file = tmp_path / "shadow.jsonl"
    write_shadow(shadow_file, shadow)
    live_file = tmp_path / "live.jsonl"
    live_rows = [
        {"event_key": shadow[0]["k"], "symbol": shadow[0]["sym"], "ns": shadow[0]["ns"],
         "price": shadow[0]["px"], "size": shadow[0]["sz"], "side": "bull"},
        {"event_key": shadow[1]["k"], "symbol": shadow[1]["sym"], "ns": shadow[1]["ns"],
         "price": shadow[1]["px"], "size": shadow[1]["sz"], "side": "bear"},
    ]
    live_file.write_text("".join(json.dumps(r) + "\n" for r in live_rows), encoding="utf-8")
    report = compare_sides(shadow, live_rows)
    assert report["agreement"] == 1.0
    assert report["compared"] == 2
    assert report["confusion"]["bull"]["bull"] == 1
    assert report["confusion"]["bear"]["bear"] == 1
    rc = parity.main(["--day", DAY, "--shadow", str(shadow_file), "--live", str(live_file), "--threshold", "1.0"])
    assert rc == 0

    live_rows[1]["side"] = "bull"
    live_file.write_text("".join(json.dumps(r) + "\n" for r in live_rows), encoding="utf-8")
    bad = compare_sides(shadow, live_rows)
    assert bad["agreement"] == 0.5
    assert bad["disagreements"]
    rc = parity.main(["--day", DAY, "--shadow", str(shadow_file), "--live", str(live_file), "--threshold", "0.9"])
    assert rc == 1
    rc = parity.main(["--day", DAY, "--shadow", str(shadow_file), "--live", str(live_file), "--threshold", "0.5"])
    assert rc == 0


def test_shadow_cli_off_by_default(tmp_path):
    import csp_option_side_shadow as cli

    rc = cli.main(["--mode", "replay", "--day", DAY, "--out", str(tmp_path / "x.jsonl")])
    assert rc == 2
    assert not (tmp_path / "x.jsonl").exists()
