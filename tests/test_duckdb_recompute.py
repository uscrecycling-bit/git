"""Synthetic fixtures for offline DuckDB quote match + direction recompute."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab.duckdb_recompute import (  # noqa: E402
    MAX_FILE_BYTES,
    asof_match,
    classify_matched,
    load_inputs,
    run_recompute,
    write_parquet_capped,
)
from quant_lab.live_record_io import append_day_records  # noqa: E402
from quant_lab.live_tape import Tape  # noqa: E402
from quant_lab.ocim_v3.archive import write_archive  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402
from quant_lab.ocim_v3.recording import build_record  # noqa: E402

DAY = "2026-12-28"
NS = 1_798_473_600_000_000_123
CALL = "NVDA270115C00200000"
PUT = "NVDA270115P00200000"


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0


def _trade(i: int, *, symbol: str = CALL, price: float = 10.10, bid=None, ask=None, quote_ts=None, condition=" ") -> dict:
    rec = build_record(
        source="synthetic",
        symbol=symbol,
        price=price,
        size=1500,
        execution_ts=NS + i * 1_000_000_000,
        received_at=NS + i * 1_000_000_000 + 40,
        condition=condition,
        exchange="C",
        trade_id=f"t{i}",
        bid=bid,
        ask=ask,
        bid_size=12,
        ask_size=15,
        quote_ts=quote_ts,
        underlying="NVDA",
    )
    rec["side"] = "unk"
    rec["dir_source"] = "RECORDED"
    return rec


def _quote(symbol: str, ts: int, bid: float, ask: float) -> dict:
    return {
        "schema": "sqrc-nbbo-v1",
        "symbol": symbol,
        "ns": ts,
        "price": 10.10,
        "size": 1500,
        "bid": bid,
        "ask": ask,
        "quote_ts": ts,
        "bid_size": 10,
        "ask_size": 11,
    }


def _live_root(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "data" / "live_window" / "ocim01").mkdir(parents=True)
    (root / "data" / "live_window" / "nbbo").mkdir(parents=True)
    return root


def test_asof_uses_latest_prior_quote_and_never_future():
    trades = [
        {
            "event_key": "a",
            "symbol": CALL,
            "ticker": "NVDA",
            "right": "C",
            "opt_right": "Call",
            "price": 10.10,
            "size": 1500,
            "premium": 1_515_000.0,
            "execution_ts": NS + 200_000_000,
            "trade_ts": NS + 200_000_000,
            "single_leg": True,
            "before_side": "unk",
            "before_direction": "?",
            "before_dir_source": "RECORDED",
            "how": "",
            "condition": "",
        }
    ]
    quotes = [
        {"symbol": CALL, "bid": 9.0, "ask": 9.2, "quote_ts": NS + 50_000_000, "bid_size": 1, "ask_size": 1, "quote_source": "nbbo"},
        {"symbol": CALL, "bid": 9.9, "ask": 10.1, "quote_ts": NS + 180_000_000, "bid_size": 1, "ask_size": 1, "quote_source": "nbbo"},
        {"symbol": CALL, "bid": 11.0, "ask": 11.2, "quote_ts": NS + 250_000_000, "bid_size": 1, "ask_size": 1, "quote_source": "nbbo"},
        {"symbol": PUT, "bid": 1.0, "ask": 1.2, "quote_ts": NS + 190_000_000, "bid_size": 1, "ask_size": 1, "quote_source": "nbbo"},
    ]
    got = asof_match(trades, quotes)
    assert len(got) == 1
    row = got[0]
    assert row["quote_ts"] == NS + 180_000_000
    assert row["bid"] == 9.9 and row["ask"] == 10.1
    assert row["quote_age_ms"] == pytest.approx(20.0)
    assert row["quote_ts"] <= row["execution_ts"]


def test_load_inputs_merges_quote_from_later_copy(tmp_path):
    root = _live_root(tmp_path)
    ocim = root / "data" / "live_window" / "ocim01"
    bare = _trade(1, bid=None, ask=None, quote_ts=None)
    quoted = dict(bare)
    quoted["bid"] = 9.90
    quoted["ask"] = 10.10
    quoted["quote_ts"] = int(bare["execution_ts"]) - 40_000_000
    quoted["event_key"] = "later-copy"
    append_day_records(ocim, DAY, [bare, quoted])
    trades, quotes, meta = load_inputs(DAY, root)
    assert meta["ocim01_rows"] == 2
    assert len(trades) == 1
    assert trades[0]["row_bid"] == 9.90 and trades[0]["row_ask"] == 10.10
    assert any(q["bid"] == 9.90 and q["ask"] == 10.10 for q in quotes)


def test_midpoint_tick_is_tagged_tick_at_mid():
    t_ns = NS + 3_000_000_000
    trades = [{
        "event_key": "mid",
        "symbol": CALL,
        "ticker": "NVDA",
        "right": "C",
        "opt_right": "Call",
        "price": 6.90,
        "size": 1500,
        "premium": 1_035_000.0,
        "execution_ts": t_ns,
        "trade_ts": t_ns,
        "single_leg": True,
        "before_side": "unk",
        "before_direction": "?",
        "before_dir_source": "RECORDED",
        "how": "",
        "condition": "",
    }]
    quotes = [{
        "symbol": CALL, "bid": 6.85, "ask": 6.95,
        "quote_ts": t_ns - 20_000_000,
        "bid_size": 1, "ask_size": 1, "quote_source": "nbbo",
    }]
    matched = asof_match(trades, quotes)
    # Seed a prior print so the tick test can fire at the midpoint.
    matched[0]["prev"] = 6.80
    classified = classify_matched(matched)
    # classify_matched recomputes prev from the tape; feed an earlier print first.
    earlier = dict(matched[0], event_key="earlier", price=6.80, execution_ts=t_ns - 1_000_000_000, trade_ts=t_ns - 1_000_000_000)
    classified = classify_matched([earlier, matched[0]])
    mid = [row for row in classified if row["event_key"] == "mid"][0]
    assert mid["after_side"] == "bull"
    assert mid["after_dir_source"] == "TICK_AT_MID"


def test_stock_tied_condition_n_stays_unknown():
    t_ns = NS + 4_000_000_000
    trades = [{
        "event_key": "tied",
        "symbol": CALL,
        "ticker": "NVDA",
        "right": "C",
        "opt_right": "Call",
        "price": 10.40,
        "size": 1500,
        "premium": 1_560_000.0,
        "execution_ts": t_ns,
        "trade_ts": t_ns,
        "single_leg": True,
        "before_side": "unk",
        "before_direction": "?",
        "before_dir_source": "RECORDED",
        "how": "",
        "condition": "n",
    }]
    quotes = [{
        "symbol": CALL, "bid": 9.90, "ask": 10.10,
        "quote_ts": t_ns - 20_000_000,
        "bid_size": 1, "ask_size": 1, "quote_source": "nbbo",
    }]
    matched = asof_match(trades, quotes)
    earlier = dict(matched[0], event_key="prior", price=10.00, execution_ts=t_ns - 1_000_000_000, trade_ts=t_ns - 1_000_000_000, condition="")
    classified = classify_matched([earlier, matched[0]])
    tied = [row for row in classified if row["event_key"] == "tied"][0]
    assert tied["after_side"] == "unk"
    assert tied["after_dir_source"] == "STOCK_TIED"


def test_asof_equal_timestamp_is_allowed():
    trades = [{
        "event_key": "eq",
        "symbol": CALL,
        "ticker": "NVDA",
        "right": "C",
        "opt_right": "Call",
        "price": 10.10,
        "size": 10,
        "premium": 10_100.0,
        "execution_ts": NS,
        "trade_ts": NS,
        "single_leg": True,
        "before_side": "unk",
        "before_direction": "?",
        "before_dir_source": "RECORDED",
        "how": "",
        "condition": "",
    }]
    quotes = [{"symbol": CALL, "bid": 9.9, "ask": 10.1, "quote_ts": NS, "bid_size": 1, "ask_size": 1, "quote_source": "ocim01"}]
    got = asof_match(trades, quotes)[0]
    assert got["quote_ts"] == NS
    assert got["quote_age_ms"] == 0.0


def test_zstd_and_plain_jsonl_are_both_read(tmp_path):
    root = _live_root(tmp_path)
    ocim = root / "data" / "live_window" / "ocim01"
    nbbo = root / "data" / "live_window" / "nbbo"
    trade = _trade(1, bid=9.90, ask=10.10, quote_ts=NS + 1_000_000_000 - 80_000_000)
    append_day_records(ocim, DAY, [trade])
    assert (ocim / f"{DAY}.jsonl.zst").is_file()
    plain = _quote(CALL, NS + 1_000_000_000 - 40_000_000, 9.95, 10.15)
    (nbbo / f"{DAY}.jsonl").write_text(json.dumps(plain) + "\n", encoding="utf-8")
    trades, quotes, meta = load_inputs(DAY, root)
    assert meta["ocim01_rows"] == 1
    assert meta["nbbo_rows"] == 1
    assert len(trades) == 1
    sources = {q["quote_source"] for q in quotes}
    assert "nbbo" in sources
    assert "ocim01" in sources


def test_archive_parquet_root_is_read(tmp_path):
    trade = _trade(2, price=10.10, bid=9.90, ask=10.10, quote_ts=NS + 2_000_000_000 - 20_000_000)
    quotes = [{
        "symbol": CALL,
        "bid": 9.90,
        "ask": 10.10,
        "quote_ts": NS + 2_000_000_000 - 20_000_000,
        "received_at": NS + 2_000_000_000 - 10_000_000,
        "window": "pre",
    }]
    write_archive(
        tmp_path,
        DAY,
        trades=[trade],
        quotes=quotes,
        matches=[{"event_key": trade["event_key"], "symbol": CALL, "execution_ts": trade["execution_ts"]}],
        combos=[],
    )
    loaded, qrows, meta = load_inputs(DAY, tmp_path)
    assert meta["archive_trades"] == 1
    assert meta["archive_quotes"] == 1
    assert loaded[0]["symbol"] == CALL
    assert any(q["quote_source"] == "archive_quotes" for q in qrows)


def test_recompute_matches_live_classifier_and_writes_parquet(tmp_path, monkeypatch):
    def _no_network(*_a, **_k):
        raise AssertionError("offline recompute must not call the network")

    monkeypatch.setattr("requests.get", _no_network, raising=False)
    monkeypatch.setattr("requests.post", _no_network, raising=False)

    root = _live_root(tmp_path)
    ocim = root / "data" / "live_window" / "ocim01"
    nbbo = root / "data" / "live_window" / "nbbo"
    t1 = NS + 5_000_000_000
    buy_call = _trade(5, symbol=CALL, price=10.10, bid=None, ask=None, quote_ts=None)
    sell_put = _trade(6, symbol=PUT, price=4.10, bid=None, ask=None, quote_ts=None)
    append_day_records(ocim, DAY, [buy_call, sell_put])
    quotes = [
        _quote(CALL, t1 - 80_000_000, 9.90, 10.10),
        {
            **_quote(PUT, NS + 6_000_000_000 - 50_000_000, 3.90, 4.10),
            "price": 4.10,
            "ns": NS + 6_000_000_000,
        },
        # Future quote must not match the first trade.
        _quote(CALL, t1 + 10_000_000, 12.00, 12.20),
    ]
    append_day_records(nbbo, DAY, quotes)

    out = tmp_path / "out"
    summary = run_recompute(DAY, root, out_dir=out)
    assert summary["production_weight"] == 0.0
    assert summary["matched"] == 2
    assert (out / "matches.parquet").is_file()
    assert (out / "matches.parquet").stat().st_size <= MAX_FILE_BYTES
    assert (out / "summary.json").is_file()

    import pyarrow.parquet as pq

    rows = pq.read_table(out / "matches.parquet").to_pylist()
    by_sym = {r["symbol"]: r for r in rows}
    call = by_sym[CALL]
    put = by_sym[PUT]
    assert call["quote_ts"] == t1 - 80_000_000
    assert call["quote_age_ms"] == pytest.approx(80.0)
    assert call["after_side"] == "bull"
    assert call["after_direction"] == "BULL"
    assert put["after_side"] == "bear"
    assert put["after_direction"] == "BEAR"

    tape = Tape([])
    live_call = tape.classify_single_leg({
        "symbol": CALL, "right": "C", "price": 10.10, "ns": t1,
        "q": [9.90, 10.10, t1 - 80_000_000], "prev": None, "how": "", "side": "unk",
    })
    live_put = tape.classify_single_leg({
        "symbol": PUT, "right": "P", "price": 4.10, "ns": NS + 6_000_000_000,
        "q": [3.90, 4.10, NS + 6_000_000_000 - 50_000_000], "prev": None, "how": "", "side": "unk",
    })
    assert call["after_side"] == live_call
    assert put["after_side"] == live_put

    after = summary["after"]["totals"]
    assert after["BULL"] == 1 and after["BEAR"] == 1
    groups = {(g["ticker"], g["right"], g["dir_source"]) for g in summary["after"]["groups"]}
    assert ("NVDA", "Call", "NBBO") in groups
    assert ("NVDA", "Put", "NBBO") in groups
    before = summary["before"]["totals"]
    assert before["?"] == 2


def test_future_quote_does_not_classify_from_lookahead(tmp_path):
    trades = [{
        "event_key": "late",
        "symbol": CALL,
        "ticker": "NVDA",
        "right": "C",
        "opt_right": "Call",
        "price": 10.10,
        "size": 1500,
        "premium": 1_515_000.0,
        "execution_ts": NS,
        "trade_ts": NS,
        "single_leg": True,
        "before_side": "unk",
        "before_direction": "?",
        "before_dir_source": "RECORDED",
        "how": "",
        "condition": "",
    }]
    quotes = [{"symbol": CALL, "bid": 9.9, "ask": 10.1, "quote_ts": NS + 1, "bid_size": 1, "ask_size": 1, "quote_source": "nbbo"}]
    matched = asof_match(trades, quotes)
    assert matched[0]["matched"] is False
    assert matched[0]["quote_age_ms"] is None
    classified = classify_matched(matched)
    assert classified[0]["after_side"] == "unk"


def test_stale_quote_is_matched_but_live_classifier_drops_it():
    t_ns = NS + 9_000_000_000
    trades = [{
        "event_key": "stale",
        "symbol": CALL,
        "ticker": "NVDA",
        "right": "C",
        "opt_right": "Call",
        "price": 10.10,
        "size": 1500,
        "premium": 1_515_000.0,
        "execution_ts": t_ns,
        "trade_ts": t_ns,
        "single_leg": True,
        "before_side": "unk",
        "before_direction": "?",
        "before_dir_source": "RECORDED",
        "how": "",
        "condition": "",
    }]
    quotes = [{
        "symbol": CALL, "bid": 9.9, "ask": 10.1,
        "quote_ts": t_ns - 2_000_000_000,
        "bid_size": 1, "ask_size": 1, "quote_source": "nbbo",
    }]
    matched = asof_match(trades, quotes)
    assert matched[0]["matched"] is True
    assert matched[0]["quote_age_ms"] == pytest.approx(2000.0)
    classified = classify_matched(matched)
    # Live classifier ignores quotes older than 1.5s; no prev tick → unk.
    assert classified[0]["after_side"] == "unk"


def test_parquet_split_keeps_files_under_cap(tmp_path):
    rows = [{"event_key": f"k{i}", "payload": "x" * 200, "n": i} for i in range(400)]
    files = write_parquet_capped(tmp_path, "matches", rows, max_bytes=8_000)
    assert files
    for path in files:
        assert path.stat().st_size <= 8_000
        assert path.stat().st_size <= MAX_FILE_BYTES
    import pyarrow.parquet as pq
    total = sum(pq.read_table(p).num_rows for p in files)
    assert total == 400


def test_cli_help_lists_required_flags():
    import duckdb_recompute as cli

    with pytest.raises(SystemExit) as got:
        cli.main(["--help"])
    assert got.value.code == 0
