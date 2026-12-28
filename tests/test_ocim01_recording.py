"""OCIM-01 detailed recording: fields, quote_quality, sub-threshold legs, PIT greeks."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import alpaca_data as ad
from quant_lab import live_tape as lt
from quant_lab import option_sides as sides
from quant_lab import recorder_nbbo as rec_nbbo
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT
from quant_lab.ocim_v3.recording import (
    RECORD_FIELDS,
    build_record,
    is_subthreshold_candidate,
    parse_condition_flags,
    quote_quality,
)

DAY = "2026-12-23"
NS = sides.trade_ns("2026-12-23T15:00:00.000000000Z")
SYM = "NVDA270115C00200000"
BOUNDS = (pd.Timestamp(f"{DAY} 09:30", tz=ad.NY), pd.Timestamp(f"{DAY} 16:00", tz=ad.NY))


def _base(**kw):
    args = dict(
        source="test",
        symbol=SYM,
        price=10.10,
        size=1500,
        execution_ts=NS,
        received_at=NS + 50_000_000,
        condition="f",
        exchange="C",
        trade_id="t-1",
        bid=9.90,
        ask=10.10,
        bid_size=12,
        ask_size=15,
        quote_ts=NS - 80_000_000,
        underlying="NVDA",
        underlying_price=200.0,
        iv=0.42,
        delta=0.51,
        gamma=0.02,
        vega=0.18,
        theta=-0.04,
        greeks_asof=NS - 80_000_000,
        oi=1200,
        oi_asof="2026-12-22",
        oi_available_at=NS - 3_600_000_000_000,
        structure_confidence=0.7,
        aggressor_confidence=0.6,
        position_confidence=0.1,
        residual=0,
    )
    args.update(kw)
    return build_record(**args)


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0
    rec = _base()
    assert rec["production_weight"] == 0.0


def test_every_ocim01_field_is_persisted():
    rec = _base()
    for field in RECORD_FIELDS:
        assert field in rec, field
    assert rec["source"] == "test"
    assert rec["underlying"] == "NVDA"
    assert rec["root"] == "NVDA"
    assert rec["expiry"] == "2027-01-15"
    assert rec["strike"] == 200.0
    assert rec["right"] == "C"
    assert rec["multiplier"] == 100.0
    assert rec["exchange"] == "C"
    assert rec["trade_id"] == "t-1"
    assert rec["native_complex_id"] is None
    assert rec["native_complex_id_available"] is False
    assert rec["condition"] == "f"
    assert rec["condition_flags"]["multi_leg"] is True
    assert rec["size"] == 1500
    assert rec["price"] == 10.10
    assert rec["execution_ts"] == NS
    assert rec["report_ts"] is None
    assert rec["received_at"] == NS + 50_000_000
    assert rec["decision_time"] is not None
    assert rec["available_at"] is not None
    assert rec["record_status"] == "preliminary"
    assert rec["is_cancel"] is False
    assert rec["is_correction"] is False
    assert rec["is_duplicate"] is False
    assert rec["is_late_report"] is False
    assert rec["quote_quality"] == "CAUSAL_OK"
    assert rec["iv"] == 0.42 and rec["delta"] == 0.51
    assert rec["oi"] == 1200 and rec["oi_asof"] == "2026-12-22"
    assert rec["structure_confidence"] == 0.7
    assert rec["aggressor_confidence"] == 0.6
    assert rec["position_confidence"] == 0.1
    assert rec["residual"] == 0
    assert "NATIVE_COMPLEX_ID_UNAVAILABLE" in rec["data_quality"]
    assert "REPORT_TS_UNAVAILABLE" in rec["data_quality"]


@pytest.mark.parametrize(
    "bid,ask,quote_ts,want",
    [
        (9.9, 10.1, NS - 80_000_000, "CAUSAL_OK"),
        (None, None, None, "MISSING"),
        (9.9, 10.1, NS + 5_000_000, "FUTURE"),
        (9.9, 10.1, NS - 2_000_000_000, "STALE"),
        (10.2, 10.1, NS - 10_000_000, "CROSSED"),
        (10.1, 10.1, NS - 10_000_000, "LOCKED"),
    ],
)
def test_quote_quality_states(bid, ask, quote_ts, want):
    assert quote_quality(NS, bid, ask, quote_ts) == want
    rec = _base(bid=bid, ask=ask, quote_ts=quote_ts)
    assert rec["quote_quality"] == want
    if want != "CAUSAL_OK":
        assert rec["block_reason"]


def test_missing_iv_greeks_are_null_never_fabricated():
    rec = _base(iv=None, delta=None, gamma=None, vega=None, theta=None, underlying_price=None)
    assert rec["iv"] is None and rec["delta"] is None and rec["gamma"] is None
    assert rec["vega"] is None and rec["theta"] is None
    assert rec["underlying_price"] is None
    assert "IV_UNAVAILABLE" in rec["data_quality"]
    assert "GREEKS_UNAVAILABLE" in rec["data_quality"]


def test_future_greeks_are_dropped():
    rec = _base(greeks_asof=NS + 10_000_000, quote_ts=NS - 10_000_000)
    assert rec["iv"] is None and rec["delta"] is None
    assert "GREEKS_FUTURE" in rec["data_quality"]


def test_oi_available_after_trade_is_not_leaked():
    rec = _base(oi=999, oi_available_at=NS + 1)
    assert rec["oi"] is None
    assert "OI_NOT_YET_AVAILABLE" in rec["data_quality"]


def test_condition_flags_and_lifecycle():
    flags = parse_condition_flags("fkS")
    assert flags["multi_leg"] and flags["stock_tied"] and flags["sweep"]
    cancel = _base(condition="C")
    assert cancel["is_cancel"] is True
    late = _base(received_at=NS + 5_000_000_000)
    assert late["is_late_report"] is True
    corr = _base(condition="E")
    assert corr["is_correction"] is True


def test_subthreshold_multileg_kept_single_leg_dropped():
    assert is_subthreshold_candidate(50_000, "f", watched=True, display_min=200_000)
    assert is_subthreshold_candidate(50_000, "k", watched=True, display_min=200_000)
    assert not is_subthreshold_candidate(50_000, "", watched=True, display_min=200_000)
    assert is_subthreshold_candidate(250_000, "", watched=True, display_min=200_000)
    rec = _base(price=1.0, size=10, condition="f")
    assert rec["below_display_threshold"] is True
    assert rec["premium"] == 1000.0


def test_live_tape_keeps_subthreshold_leg_out_of_display_book(tmp_path):
    tape = lt.Tape(["NVDA"])
    tape.reset_stock(DAY, BOUNDS)
    tape.reset_option(DAY, BOUNDS)
    tape.set_watchlist(["NVDA"])
    tape.ocim01_dir = tmp_path
    small = {
        "symbol": SYM,
        "premium": 50_000.0,
        "size": 50,
        "multi": True,
        "time": pd.Timestamp(NS, tz="UTC").isoformat(),
        "price": 10.0,
        "codes": "f",
        "exchange": "C",
        "trade_id": "small-1",
    }
    assert tape.option_trade({**small, "how": ""}) is None
    n = tape.record_ocim01_trades([small], received_at=NS + 10)
    assert n == 1
    assert tape.options.all() == []
    rec = tape.ocim01.values()[0]
    assert rec["below_display_threshold"] is True
    assert rec["condition_flags"]["multi_leg"] is True
    tape.persist_ocim01_sidecar(force=True)
    rows = [json.loads(x) for x in (tmp_path / f"{DAY}.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows and rows[0]["trade_id"] == "small-1"


def test_cloud_recorder_writes_ocim01_sidecar_and_marks_future(monkeypatch, tmp_path):
    from scripts import option_side_recorder as rec

    monkeypatch.setenv("APCA_API_SECRET_KEY", "s")
    monkeypatch.setenv("APCA_API_KEY_ID", "k")
    class Sess:
        def get(self, *a, **k):
            raise RuntimeError("offline")

    monkeypatch.setattr(rec.lm, "session", lambda: Sess())
    r = rec.Recorder(tmp_path / "sides.enc")
    r.cache.update(SYM, 9.9, 10.1, NS - 40_000_000, 3, 4)
    r.cache.update_pit(SYM, {"iv": 0.33, "delta": 0.4, "gamma": 0.01, "vega": 0.2, "theta": -0.03,
                             "underlying_price": 201.0, "greeks_asof": NS - 40_000_000})
    r.oi.oi = {SYM: 800}
    r.oi.asof = {SYM: "2026-12-22"}
    r.oi.available_at = NS - 10
    r.oi.loaded_day = DAY
    t = type("T", (), {"to_unix_nano": lambda self: NS})()
    r.handle([
        {"T": "t", "S": SYM, "p": 1.0, "s": 10, "t": t, "c": ["f"], "x": "C", "i": "ml-small"},
        {"T": "t", "S": SYM, "p": 10.1, "s": 300, "t": t, "c": ["f"], "x": "C", "i": "ml-big"},
    ])
    r.pool.shutdown(wait=True)
    rows = {row["trade_id"]: row for row in r.ocim01.values()}
    assert "ml-small" in rows and rows["ml-small"]["below_display_threshold"] is True
    assert rows["ml-small"]["iv"] == 0.33 and rows["ml-small"]["delta"] == 0.4
    assert rows["ml-big"]["quote_quality"] == "CAUSAL_OK"
    r.save()
    assert (tmp_path / "sides.ocim01.jsonl").is_file()

    future = rec_nbbo.choose_causal_quote(
        r.cache, SYM, NS, snapshot={"bid": 11.0, "ask": 11.2, "quote_ns": NS + 20_000_000, "quote_source": "snapshot"}
    )
    assert future["quote_quality"] == "CAUSAL_OK"
    only_future = rec_nbbo.QuoteCache()
    missed = rec_nbbo.choose_causal_quote(
        only_future, SYM, NS, snapshot={"bid": 11.0, "ask": 11.2, "quote_ns": NS + 20_000_000}
    )
    assert missed["quote_quality"] == "MISSING"
    assert missed["future_snapshot"]["quote_quality"] == "FUTURE"


def test_existing_csv_schemas_untouched():
    import option_trades_store as trades
    import option_tickets_store as tickets

    assert trades.COLS == ["日期", "时间", "代码", "合约", "到期", "类型", "行权价", "价格", "张数", "成交额",
                           "组合单", "条件码", "买价", "卖价", "推断方向", "当日总量", "成交方式", "报价时间", "报价延迟ms"]
    assert tickets.COLS == ["日期", "时间", "代码", "单子", "标注", "合计金额", "现价", "腿数", "合约", "完整单子"]
    text = (ROOT / ".github/workflows/option-sides.yml").read_text(encoding="utf-8")
    assert 'cron: "7,27,47 12-13 * * 1-5"' in text
