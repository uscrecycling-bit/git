"""Single-leg option '?' reasons, tagged fallbacks, quote-cache restart, and replay."""
from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import live_flow_view as fv  # noqa: E402
from quant_lab import live_nbbo as nbbo  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402
from quant_lab import option_dir_resolve as odr  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402
import option_dir_replay as replay  # noqa: E402

DAY = "2026-12-28"
NS = 1_767_000_000_000_000_000


def _print(**kw):
    base = {
        "symbol": "TSLA270116C00420000",
        "ticker": "TSLA",
        "right": "C",
        "price": 5.00,
        "size": 600,
        "money": 300_000.0,
        "ns": NS,
        "multi": False,
        "q": [None, None, None],
        "codes": "",
        "how": "",
    }
    base.update(kw)
    return base


def test_production_weight_and_classifier_signatures_stay_stable():
    assert PRODUCTION_WEIGHT == 0.0
    assert odr.PRODUCTION_WEIGHT == 0.0
    assert list(inspect.signature(fv.option_aggressor).parameters) == ["l"]
    assert list(inspect.signature(fv.direction_tier).parameters) == ["o"]
    assert "row" in inspect.signature(lt.Tape.classify_single_leg).parameters


def test_unknown_reasons_no_quote_stale_at_mid_other():
    assert odr.unknown_reason(_print()) == "no_quote"
    stale = _print(q=[4.90, 5.10, NS - 3_000_000_000], bid=4.90, ask=5.10, quote_ts=NS - 3_000_000_000)
    assert odr.unknown_reason(stale) == "stale_quote"
    mid = _print(price=5.00, q=[4.90, 5.10, NS - 100_000_000], bid=4.90, ask=5.10, quote_ts=NS - 100_000_000)
    assert odr.unknown_reason(mid) == "at_mid"
    future = _print(q=[4.90, 5.10, NS + 100_000_000], bid=4.90, ask=5.10, quote_ts=NS + 100_000_000)
    assert odr.unknown_reason(future) == "other"


def test_causal_nbbo_uw_mapping_and_tick_fallback():
    buy_call = odr.resolve_single_leg(_print(price=5.10, q=[4.90, 5.10, NS - 50_000_000]))
    assert buy_call["side"] == "bull" and buy_call["dir_source"] == "NBBO" and buy_call["dir_confidence"] == "HIGH"
    buy_put = odr.resolve_single_leg(_print(right="P", symbol="TSLA270116P00420000", price=5.10, q=[4.90, 5.10, NS - 50_000_000]))
    assert buy_put["side"] == "bear" and buy_put["dir_source"] == "NBBO"
    tick = odr.resolve_single_leg(_print(price=5.00, prev=4.80))
    assert tick["side"] == "bull" and tick["dir_source"] == "TICK"


def test_snapshot_near_requires_small_window_and_is_tagged():
    near = _print(
        price=5.10,
        q=[4.90, 5.10, NS + 80_000_000],
        quote_source="rest_snapshot_fallback",
    )
    got = odr.resolve_single_leg(near)
    assert got["side"] == "bull"
    assert got["dir_source"] == "SNAPSHOT_NEAR"
    assert got["dir_confidence"] == "LOW"
    far = _print(
        price=5.10,
        q=[4.90, 5.10, NS + 30_000_000_000],
        quote_source="rest_snapshot_fallback",
    )
    missed = odr.resolve_single_leg(far)
    assert missed["side"] == "unk"
    assert missed["dir_source"] == ""


def test_sweep_and_close_ref_resolve_without_quote():
    a = _print(price=5.00, codes="S", exchange="C", how="SWEEP")
    b = _print(price=5.10, codes="S", exchange="N", how="SWEEP", ns=NS + 5_000_000)
    sweep = odr.resolve_single_leg(a, siblings=[a, b])
    assert sweep["side"] == "bull" and sweep["dir_source"] == "SWEEP"
    close = odr.resolve_single_leg(_print(price=5.20, prev_close=4.80))
    assert close["side"] == "bull" and close["dir_source"] == "CLOSE_REF"
    floor = odr.resolve_single_leg(_print(price=5.20, prev_close=4.80, how="FLOOR", codes="F"))
    assert floor["side"] == "unk"


def test_existing_midpoint_without_evidence_stays_unknown():
    o = {
        "ticker": "TSLA", "multi": False, "side": "unk", "lean": "Unclear",
        "legs": [{"symbol": "TSLA270116C00420000", "right": "C", "price": 1.95, "bid": 1.90, "ask": 2.00}],
    }
    assert fv.direction_tier(o) == "unk"
    assert fv.direction_tier({
        "ticker": "TSLA", "multi": False, "side": "bull",
        "legs": [{"right": "C", "price": 5.0, "bid": None, "ask": None, "prev": 4.8}],
    }) == "bull"


def test_multileg_direction_untouched():
    spread = {
        "multi": True, "side": "bear", "lean": "Bearish", "name_en": "Vertical Call Spread",
        "legs": [
            {"right": "C", "price": 2.0, "bid": 1.9, "ask": 2.0, "strike": 420.0},
            {"right": "C", "price": 1.9, "bid": 1.8, "ask": 1.9, "strike": 430.0},
        ],
    }
    assert fv.direction_tier(spread) == "bear"


def test_quote_overrides_tick_and_mid_tick_is_not_nbbo_high():
    # 197.40 vs 197.30/198.00 is below mid → sell Call → BEAR, even if tick is up
    call = odr.resolve_single_leg(_print(
        symbol="SPX270319C05000000", ticker="SPX", right="C", price=197.40,
        q=[197.30, 198.00, NS - 20_000_000], prev=197.00,
    ))
    assert call["side"] == "bear" and call["dir_source"] == "NBBO"
    put = odr.resolve_single_leg(_print(
        symbol="SPX270115P05000000", ticker="SPX", right="P", price=69.75,
        q=[69.40, 69.60, NS - 20_000_000], prev=69.90,
    ))
    assert put["side"] == "bear" and put["dir_source"] == "NBBO"
    mid = odr.resolve_single_leg(_print(
        symbol="NVDA270115C00150000", ticker="NVDA", right="C", price=6.90,
        q=[6.85, 6.95, NS - 20_000_000], prev=6.80,
    ))
    assert mid["side"] == "bull"
    assert mid["dir_source"] == "TICK_AT_MID"
    assert mid["dir_confidence"] == "MEDIUM"


def test_stock_tied_skips_tick():
    got = odr.resolve_single_leg(_print(price=5.20, prev=4.80, codes="n"))
    assert got["side"] == "unk" and got["dir_source"] == ""


def test_replay_merges_later_causal_quote_and_nbbo_asof(tmp_path):
    bare = _print(price=5.10, money=300_000.0)
    quoted = dict(bare, bid=4.90, ask=5.10, quote_ts=NS - 30_000_000, q=[4.90, 5.10, NS - 30_000_000])
    path = tmp_path / f"{DAY}.jsonl"
    path.write_text(json.dumps(bare) + "\n" + json.dumps(quoted) + "\n", encoding="utf-8")
    prints, meta = replay.load_prints(DAY, ocim=path, repo=tmp_path)
    assert meta["normalized"] == 1
    assert prints[0]["bid"] == 4.90 and prints[0]["ask"] == 5.10

    bare2 = _print(price=5.10, ns=NS + 5, money=300_000.0)
    path2 = tmp_path / "ocim2" / f"{DAY}.jsonl"
    path2.parent.mkdir()
    path2.write_text(json.dumps(bare2) + "\n", encoding="utf-8")
    nbbo_dir = tmp_path / "data" / "live_window" / "nbbo"
    nbbo_dir.mkdir(parents=True)
    (nbbo_dir / f"{DAY}.jsonl").write_text(json.dumps({
        "symbol": bare2["symbol"], "ns": bare2["ns"], "price": 5.10, "size": 600,
        "bid": 4.90, "ask": 5.10, "quote_ts": NS,
    }) + "\n", encoding="utf-8")
    prints2, meta2 = replay.load_prints(DAY, ocim=path2, repo=tmp_path)
    assert meta2["nbbo_filled"] == 1
    assert prints2[0]["ask"] == 5.10


def test_replay_fixture_reports_before_after(tmp_path):
    rows = [
        _print(price=5.10, q=[4.90, 5.10, NS - 40_000_000], bid=4.90, ask=5.10, quote_ts=NS - 40_000_000),
        _print(price=5.00, ns=NS + 1, money=300_000.0),  # no quote, no prev → baseline ?
        _print(price=5.20, ns=NS + 2, prev_close=4.70, money=300_000.0),  # close ref helps improved
        _print(right="P", symbol="TSLA270116P00420000", price=6.00, ns=NS + 3, money=360_000.0,
               codes="S", exchange="C", how="SWEEP"),
        _print(right="P", symbol="TSLA270116P00420000", price=5.80, ns=NS + 3 + 4_000_000, money=348_000.0,
               codes="S", exchange="Q", how="SWEEP"),
        _print(price=5.00, ns=NS + 10, q=[4.90, 5.10, NS + 10 - 4_000_000_000], bid=4.90, ask=5.10,
               quote_ts=NS + 10 - 4_000_000_000),  # stale
    ]
    path = tmp_path / f"{DAY}.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    report = replay.replay_day(DAY, ocim=path, repo=tmp_path)
    assert report["baseline"]["tiers"]["?"] >= 3
    assert report["improved"]["tiers"]["?"] < report["baseline"]["tiers"]["?"]
    assert report["improved"]["unk_reasons"]["no_quote"] <= report["baseline"]["unk_reasons"]["no_quote"]
    assert "C" in report["improved"]["by_right"] and "P" in report["improved"]["by_right"]
    assert report["production_weight"] == 0.0


def test_quote_cache_survives_restart(tmp_path):
    tape = lt.Tape(["TSLA"])
    tape.nbbo_dir = tmp_path / "nbbo"
    tape.reset_option(DAY, (pd.Timestamp(f"{DAY} 09:30", tz="America/New_York"),
                            pd.Timestamp(f"{DAY} 16:00", tz="America/New_York")))
    symbol = "TSLA270116C00420000"
    q_ns = NS - 20_000_000
    tape.ingest_snapshot_quotes({symbol: {"latestQuote": {
        "bp": 4.90, "ap": 5.10, "t": pd.Timestamp(q_ns, tz="UTC").isoformat(), "bs": 4, "as": 5,
    }}})
    assert tape.persist_quote_cache(force=True) >= 1
    restarted = lt.Tape(["TSLA"])
    restarted.nbbo_dir = tmp_path / "nbbo"
    restarted.reset_option(DAY, (pd.Timestamp(f"{DAY} 09:30", tz="America/New_York"),
                                 pd.Timestamp(f"{DAY} 16:00", tz="America/New_York")))
    got = restarted.lookup_causal_quote(symbol, NS, max_age_ms=5000)
    assert got == [4.90, 5.10, q_ns]


def test_prewarm_seeds_high_oi_and_prior_day_strikes(tmp_path):
    tape = lt.Tape(["TSLA"])
    tape.nbbo_dir = tmp_path / "nbbo"
    tape.ocim01_dir = tmp_path / "ocim01"
    tape.ocim01_dir.mkdir()
    prior = "2026-12-27"
    (tape.ocim01_dir / f"{prior}.jsonl").write_text(json.dumps({
        "symbol": "TSLA280121C00500000", "money": 400_000, "price": 20.0, "size": 200,
    }) + "\n", encoding="utf-8")
    tape.reset_option(DAY, (pd.Timestamp(f"{DAY} 09:30", tz="America/New_York"),
                            pd.Timestamp(f"{DAY} 16:00", tz="America/New_York")))
    tape.oi = {"TSLA270116C00400000": 12_000.0}
    added = tape.seed_prewarm_contracts()
    assert added >= 1
    assert "TSLA270116C00400000" in tape.quote_watch
    assert "TSLA280121C00500000" in tape.quote_watch
    assert "TSLA280121C00500000" in tape.prewarmed_leaps
    chosen = nbbo.select_quote_contracts(
        {}, watch=tape.quote_watch, prewarmed=tape.prewarmed, leaps=tape.prewarmed_leaps,
        hot=[], budget=10, day=DAY,
    )
    assert "TSLA270116C00400000" in chosen
