import pandas as pd
import pytest

from quant_lab import alpaca_data as ad
from quant_lab import darkpool_board as db

DAY = "2026-12-22"


def ts(s):
    return pd.Timestamp(f"{DAY} {s}", tz=ad.NY)


BOUNDS = (ts("09:30"), ts("16:00"))


def raw(t, p, s, x="D", c=None, **kw):
    return {"t": ts(t).tz_convert("UTC").isoformat(), "p": p, "s": s, "x": x, "c": c or ["@"], **kw}


def test_big_prints_filters(monkeypatch):
    page = [raw("10:00", 100, 50_000), raw("10:01", 100, 49_999), raw("10:02", 100, 60_000, x="Q"),
            raw("10:03", 100, 60_000, u="canceled")]
    monkeypatch.setattr(ad, "_paged", lambda *a, **k: iter([page]))
    got = db.big_prints("X", BOUNDS)
    assert [(p["notional"], p["void"]) for p in got] == [(5_000_000, False), (6_000_000, True)]


def test_prior_quote_is_strictly_before_trade(monkeypatch):
    t = ts("10:00:00.500")
    seen = {}

    def get(url, params, session=None):
        seen.update(params)
        return {"quotes": [{"t": t.isoformat(), "bp": 9, "ap": 10},
                           {"t": ts("10:00:00.4").isoformat(), "bp": 1, "ap": 2}]}
    monkeypatch.setattr(ad, "_get", get)
    assert db.prior_quote("X", t)["bp"] == 1
    assert seen["sort"] == "desc" and seen["end"] == "2026-12-22T15:00:00.500000000Z"


@pytest.mark.parametrize("price,q,side", [
    (10.1, {"bp": 10, "ap": 10.1}, "buy"), (10, {"bp": 10, "ap": 10.1}, "sell"),
    (10.05, {"bp": 10, "ap": 10.1}, "unknown"), (10, None, "unknown"), (10, {"bp": 10, "ap": 10}, "unknown")])
def test_side(price, q, side):
    assert db.side_of(price, q) == side


def test_summary_conserves_and_keeps_after_close_and_special_unknown():
    def p(t, n, c=()):
        return {"time": ts(t), "price": 10.1, "size": n / 10.1, "notional": float(n), "conditions": list(c)}
    q = {"bp": 10, "ap": 10.1}
    tagged = db.tag([p("10:00", 60e6), p("11:00", 6e6, ["4"]), p("16:00", 70e6), p("16:05", 8e6)], BOUNDS[1], lambda t: q)
    r = db.summarize("X", DAY, tagged)
    assert r["ultra_buy"] == 1 and r["big_unknown"] == 1 and r["after_trades"] == 2
    assert r["buy_notional"] + r["sell_notional"] + r["unknown_notional"] + r["after_notional"] == pytest.approx(r["notional"])
    assert r["lean"] == "偏买" and r["latest"] == "16:05:00"


def test_mostly_unknown_has_no_lean():
    p = {"price": 10.05, "size": 1e6, "conditions": []}
    rows = [{**p, "time": ts("10:00"), "notional": 20e6}, {**p, "time": ts("10:01"), "notional": 6e6, "price": 10.1}]
    r = db.summarize("X", DAY, db.tag(rows, BOUNDS[1], lambda t: {"bp": 10, "ap": 10.1}))
    assert r["lean"] == "不明" and r["classified_fraction"] == pytest.approx(6 / 26, abs=1e-4)
    assert db.summarize("X", DAY, [])["lean"] == "不明"


def test_premarket_is_separate_from_total(monkeypatch):
    page = [raw("08:00", 100, 60_000), raw("10:00", 100, 60_000, c=["@", "4"]), raw("16:01", 100, 600_000),
            raw("11:00", 100, 1_000_000, u="canceled")]
    monkeypatch.setattr(ad, "_paged", lambda *a, **k: iter([page]))
    monkeypatch.setattr(db, "prior_quote", lambda *a: None)
    monkeypatch.setattr(db, "day_bar", lambda *a: {"open": 99.0, "close": 101.0, "vwap": 100.0})
    r = db.build("X", DAY, BOUNDS, prev_after_cost=100.0)
    assert (r["void_trades"], r["void_notional"], r["after_cost"]) == (1, 100e6, 100.0)
    assert (r["open_vs_prev_after"], r["close_vs_prev_after"]) == ("跌破", "站上")
    assert (r["pre_trades"], r["pre_notional"], r["trades"], r["notional"]) == (1, 6e6, 2, 66e6)
    assert r["after_ultra"] == 1 and r["special_codes"] == "4:6M"


def unknown(price, n, codes=("7", "V"), after=False, side="unknown"):
    return {"price": price, "size": n / price, "notional": float(n), "conditions": list(codes), "after": after, "side": side}


@pytest.mark.parametrize("close,view", [(101, "承接"), (99, "派发"), (100.1, "贴近"), (None, "样本少")])
def test_cost_view_uses_only_market_priced_unknown_prints(close, view):
    rows = [unknown(100, 15e6), unknown(100, 15e6, codes=()), unknown(50, 90e6, codes=("W",)), unknown(50, 90e6, codes=("7", "4")),
            unknown(50, 90e6, after=True), unknown(50, 90e6, side="buy")]
    r = db.cost_view(rows, close, 100.0)
    assert r["unknown_cost"] == pytest.approx(100) and r["cost_trades"] == 2 and r["cost_view"] == view


def test_cost_is_share_weighted_and_needs_sample():
    r = db.cost_view([unknown(100, 10e6), unknown(200, 10e6)], 150, None)
    assert r["unknown_cost"] == pytest.approx(20e6 / 150_000)
    assert db.cost_view([unknown(100, 60e6)], 150, None)["cost_view"] == "样本少"


def test_follow_up_missing_or_split_is_blank():
    assert db.follow_up(None, 10, 10)["open_vs_prev_after"] == ""
    assert db.follow_up(100.0, 25.0, 25.0)["prev_after_cost"] is None


@pytest.mark.parametrize("price,q,prev,side", [
    (10.06, {"bp": 10, "ap": 10.1}, 11, "buy"), (10.04, {"bp": 10, "ap": 10.1}, 9, "sell"),
    (10.05, {"bp": 10, "ap": 10.1}, 10.0, "buy"), (10.05, {"bp": 10, "ap": 10.1}, 10.1, "sell"),
    (10.0, None, 9.9, "buy"), (10.0, None, None, "unknown"), (10.0, {"bp": 11, "ap": 10}, 10.1, "sell")])
def test_ref_side_is_lee_ready(price, q, prev, side):
    assert db.ref_side(price, q, prev) == side


def test_previous_distinct_price_uses_whole_tape(monkeypatch):
    page = [raw("10:00", 100, 10, x="Q"), raw("10:01", 101, 10, x="Q"), raw("10:02", 101, 60_000), raw("10:03", 100, 60_000)]
    monkeypatch.setattr(ad, "_paged", lambda *a, **k: iter([page]))
    assert [p["prev_price"] for p in db.big_prints("X", BOUNDS)] == [100, 101]


def test_ref_covers_contingent_and_after_close():
    def p(t, price, n, c=()):
        return {"time": ts(t), "price": price, "size": n / price, "notional": float(n), "conditions": list(c), "prev_price": 10.0}
    r = db.summarize("X", DAY, db.tag([p("10:00", 10.055, 60e6, ["7", "V"]), p("16:05", 10.01, 20e6)], BOUNDS[1], lambda t: {"bp": 10, "ap": 10.1}))
    assert (r["ref_buy_trades"], r["ref_sell_trades"], r["ref_ultra_buy"], r["ref_big_sell"]) == (1, 1, 1, 1)
    assert r["ref_buy_share"] == 0.75 and r["ref_lean"] == "买" and r["unsignable_share"] == 1.0
    assert r["buy_notional"] == r["sell_notional"] == 0


def test_day_bar_never_asks_past_the_close(monkeypatch):
    seen = {}

    def get(url, params, session=None):
        seen.update(params)
        return {"bars": [{"t": "2026-12-22T05:00:00Z", "o": 1.0, "c": 2.0, "vw": 1.5}]}
    monkeypatch.setattr(ad, "_get", get)
    assert db.day_bar("X", DAY, BOUNDS[1]) == {"open": 1.0, "close": 2.0, "vwap": 1.5}
    assert (seen["start"], seen["end"]) == ("2026-12-22T05:00:00Z", "2026-12-22T21:00:00Z")


def test_pre_priced_contingent_is_not_a_buy():
    """2026-12-22 SPY：21 笔都是 731.6632，当时市价 725–728。"""
    def p(t, price, n, c=()):
        return {"time": ts(t), "price": price, "size": n / price, "notional": float(n), "conditions": list(c), "prev_price": 727.0}
    quote = {"bp": 727.27, "ap": 727.29}
    got = [p("10:00", 731.6632, 92.9e6, ["7", "V"]), p("10:01", 731.6632, 9e6, ["7", "V"]), p("10:02", 727.40, 60e6, ["7", "V"]), p("10:03", 731.6632, 7e6)]
    r = db.summarize("SPY", DAY, db.tag(got, BOUNDS[1], lambda t: quote))
    assert (r["ref_priced_trades"], r["ref_ultra_priced"], r["ref_big_priced"], r["ref_buy_trades"], r["trades"]) == (2, 1, 1, 2, 4)
