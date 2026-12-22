import pandas as pd
import pytest

from quant_lab import alpaca_data as ad
from quant_lab import option_flow as of

DAY = "2026-12-22"
C, P = "MU270219C00850000", "MU270219P00630000"
BOUNDS = tuple(pd.Timestamp(f"{DAY} {t}", tz=ad.NY) for t in ("09:30", "16:00"))


def test_parse_only_standard_contracts():
    assert of.parse(C) == {"expiration": "2027-02-19", "right": "C", "strike": 850.0}
    assert of.parse("MU1270219C00850000") is None


def test_condition_sets_read_official_text():
    multi, void = of.condition_sets({"f": "MLET - Multi Leg autoelectronic trade", "n": "TLET - Stock Options autoelectronic trade",
                                      "I": "AUTO - Transaction was executed electronically", "A": "CANC - Transaction previously reported",
                                      "C": "CNCL - Transaction is the last reported and is now cancelled"})
    assert multi == {"f", "n"} and void == {"A", "C"}


def test_chain_keeps_only_target_day(monkeypatch):
    snaps = {C: {"dailyBar": {"t": "2026-12-22T05:00:00Z", "v": 10, "vw": 2.0, "c": 3}},
             P: {"dailyBar": {"t": "2026-12-21T05:00:00Z", "v": 10, "vw": 2.0, "c": 3}},
             "MU1270219C00850000": {"dailyBar": {"t": "2026-12-22T05:00:00Z", "v": 10, "vw": 2.0, "c": 3}}}
    monkeypatch.setattr(ad, "_paged", lambda *a, **k: iter([snaps]))
    assert of.chain("MU", DAY) == {C: {"volume": 10, "premium": 2000.0}}


def test_big_trades_threshold_void_and_multileg(monkeypatch):
    rows = [{"p": 20.0, "s": 100, "c": "f"}, {"p": 19.99, "s": 100, "c": "I"}, {"p": 50.0, "s": 100, "c": "A"}, {"p": 200.0, "s": 100, "c": ["I"]}]
    monkeypatch.setattr(ad, "_paged", lambda *a, **k: iter([{C: rows}]))
    got = of.big_trades([C], BOUNDS, {"f"}, {"A"})
    assert [(t["premium"], t["multi"]) for t in got] == [(200_000, True), (2_000_000, False)]


def test_summary_conserves_and_contract_table():
    contracts = {C: {"volume": 400, "premium": 4e6}, P: {"volume": 100, "premium": 1e6}}
    trades = [{"symbol": C, "premium": 2e6, "size": 100, "multi": True}, {"symbol": C, "premium": 1e6, "size": 50, "multi": False},
              {"symbol": P, "premium": 5e5, "size": 10, "multi": False}]
    r = of.summarize("MU", DAY, contracts, trades)
    assert list(r) == of.DAILY
    assert r["big_call_premium"] + r["big_put_premium"] == r["big_premium"] == 3_500_000
    assert r["multileg_premium"] + r["single_call_premium"] + r["single_put_premium"] == r["big_premium"]
    assert r["pc_volume"] == 0.25 and r["ultra_trades"] == 1
    top = of.by_contract("MU", DAY, trades, contracts)
    assert top[0]["symbol"] == C and top[0]["big_trades"] == 2 and top[0]["multileg_share"] == pytest.approx(0.6667)


def test_no_big_trades_is_zero_not_error():
    r = of.summarize("X", DAY, {C: {"volume": 1, "premium": 100.0}}, [])
    assert r["big_trades"] == 0 and r["multileg_share"] is None and r["pc_volume"] == 0
    assert of.by_contract("X", DAY, [], {}) == []


def test_missing_target_day_fails(monkeypatch):
    monkeypatch.setattr(of, "chain", lambda *a: {})
    with pytest.raises(ValueError):
        of.build("X", DAY, BOUNDS, set(), set())
