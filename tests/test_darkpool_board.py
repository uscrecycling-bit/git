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
    assert [p["notional"] for p in got] == [5_000_000]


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
    page = [raw("08:00", 100, 60_000), raw("10:00", 100, 60_000, c=["@", "4"]), raw("16:01", 100, 600_000)]
    monkeypatch.setattr(ad, "_paged", lambda *a, **k: iter([page]))
    monkeypatch.setattr(db, "prior_quote", lambda *a: None)
    r = db.build("X", DAY, BOUNDS)
    assert (r["pre_trades"], r["pre_notional"], r["trades"], r["notional"]) == (1, 6e6, 2, 66e6)
    assert r["after_ultra"] == 1 and r["special_codes"] == "4:6M"
