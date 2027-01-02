"""DPIM V2.0 shadow classification: causal quotes, five grades, mocked SIP only."""
from __future__ import annotations

import sys
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import dpim_resolve as dp  # noqa: E402

NY = "America/New_York"
DAY = "2026-12-28"
BID, ASK = "99.90", "100.10"


def ns_at(clock: str) -> int:
    return int(pd.Timestamp(f"{DAY} {clock}", tz=NY).tz_convert("UTC").value)


def quote(clock, bid=BID, ask=ASK, **kw):
    t = pd.Timestamp(f"{DAY} {clock}", tz=NY).tz_convert("UTC")
    row = {"t": t.isoformat(), "bp": float(bid) if not isinstance(bid, str) else bid,
           "ap": float(ask) if not isinstance(ask, str) else ask, "bs": 10, "as": 12}
    # keep original string precision when given as str via Decimal path
    if isinstance(bid, str):
        row["bp"] = bid
    if isinstance(ask, str):
        row["ap"] = ask
    row.update(kw)
    return row


def trade(clock, price, cond=None, update=None, symbol="SPY"):
    t = pd.Timestamp(f"{DAY} {clock}", tz=NY).tz_convert("UTC")
    return {"t": t.isoformat(), "p": price, "s": 100, "c": cond if cond is not None else ["@"],
            "u": update, "x": "D", "symbol": symbol}


def base(**kw):
    row = dict(price="100.10", bid=BID, ask=ASK, trade_ns=ns_at("10:00:00.500"),
               quote_ts=pd.Timestamp(f"{DAY} 10:00:00.200", tz=NY).isoformat(),
               conditions=["@"], when="")
    row.update(kw)
    return row


def test_production_weight_stays_zero():
    assert dp.PRODUCTION_WEIGHT == 0.0
    got = dp.classify_print(**base())
    assert got["weight"] == 0.0


@pytest.mark.parametrize("price,position,grade,side", [
    ("100.10", "ASK", "A", 1),
    ("99.90", "BID", "A", -1),
    ("100.05", "NEAR_ASK", "B", 1),
    ("99.95", "NEAR_BID", "B", -1),
    ("100.20", "ABOVE_ASK", "X", 0),
    ("99.80", "BELOW_BID", "X", 0),
])
def test_five_grade_quote_positions(price, position, grade, side):
    got = dp.classify_print(**base(price=price))
    assert got["position"] == position
    assert got["grade"] == grade
    assert got["side"] == side


def test_mid_is_c_only_with_complete_prior_sequence_side_stays_zero():
    trades = [trade("09:59:50.000", "99.98"), trade("09:59:59.000", "100.00")]
    got = dp.classify_print(**base(price="100.00"), prev_trades=trades)
    assert (got["position"], got["grade"], got["side"], got["tick_side"]) == ("MID", "C", 0, 1)
    down = dp.classify_print(**base(price="100.00"), prev_trades=[trade("09:59:50.000", "100.04")])
    assert (down["grade"], down["side"], down["tick_side"]) == ("C", 0, -1)


def test_mid_without_prior_is_unknown():
    got = dp.classify_print(**base(price="100.00"), prev_trades=[])
    assert got["grade"] == "U" and got["side"] == 0 and got["front"] == "MID"
    assert got["tick_mark"] == "—"
    assert "no_prior" in got["reason"] or "mid" in got["reason"]


def test_zero_tick_walks_back_to_distinct_price():
    trades = [trade("09:59:40.000", "99.97"), trade("09:59:50.000", "100.00"), trade("09:59:55.000", "100.00")]
    got = dp.classify_print(**base(price="100.00"), prev_trades=trades)
    assert got["grade"] == "C" and got["tick_side"] == 1 and got["side"] == 0


def test_zero_tick_without_distinct_prior_stays_unknown():
    trades = [trade("09:59:50.000", "100.00"), trade("09:59:55.000", "100.00")]
    got = dp.classify_print(**base(price="100.00"), prev_trades=trades)
    assert got["grade"] == "U" and got["tick_side"] == 0


def test_incomplete_dark_only_prev_does_not_open_c():
    got = dp.classify_print(**base(price="100.00"), prev_price="99.90", prev_ns=ns_at("09:59:50"),
                            sequence_complete=False)
    assert got["grade"] == "U" and got["side"] == 0


def test_missing_quote_and_missing_timestamps():
    no_q = dp.classify_print(**base(bid=None, ask=None, quote_ts=None))
    assert no_q["grade"] == "U" and no_q["side"] == 0
    assert "missing_quote" in no_q["reason"]
    no_ts = dp.classify_print(**base(quote_ts=None))
    assert no_ts["position"] == "ASK"  # geometry kept
    assert no_ts["grade"] == "U" and "missing_quote_ts" in no_ts["reason"]
    no_trade = dp.classify_print(**base(trade_ns=None))
    assert no_trade["grade"] == "U" and "missing_trade_ts" in no_trade["reason"]


def test_equal_time_future_stale_locked_crossed():
    trade_ns = ns_at("10:00:00.500")
    eq = dp.classify_print(**base(trade_ns=trade_ns, quote_ts=pd.Timestamp(trade_ns, tz="UTC").isoformat()))
    assert eq["grade"] == "U" and "equal_time" in eq["reason"]
    fut = dp.classify_print(**base(quote_ts=pd.Timestamp(f"{DAY} 10:00:00.800", tz=NY).isoformat()))
    assert fut["grade"] == "U" and "future_quote" in fut["reason"]
    stale = dp.classify_print(**base(quote_ts=pd.Timestamp(f"{DAY} 09:59:58.999", tz=NY).isoformat()))
    assert stale["grade"] == "U" and "stale_quote" in stale["reason"]
    locked = dp.classify_print(**base(bid="100.00", ask="100.00", price="100.00"))
    assert locked["grade"] == "U" and "locked" in locked["reason"]
    crossed = dp.classify_print(**base(bid="100.20", ask="100.00", price="100.10"))
    assert crossed["grade"] == "U" and "crossed" in crossed["reason"]


def test_quote_older_than_cert_window_is_stale_not_missing():
    trade_ns = ns_at("10:00:01.000")
    quote_ts = pd.Timestamp(trade_ns - 2_000_000_000, tz="UTC").isoformat()
    got = dp.classify_print(**base(trade_ns=trade_ns, quote_ts=quote_ts))
    assert got["grade"] == "U" and "stale_quote" in got["reason"]
    assert "missing_quote" not in got["reason"]
    assert dp.QUOTE_FETCH_LOOKBACK_S >= 2.5


def test_age_1500ms_boundary_matches_rule_401():
    assert dp.SHADOW_MAX_AGE_MS == 1500.0
    trade_ns = ns_at("10:00:01.000")
    for age_ns in (1_000_000_000, 1_001_000_000, 1_250_000_000, 1_500_000_000):
        ok = dp.classify_print(**base(trade_ns=trade_ns, quote_ts=pd.Timestamp(trade_ns - age_ns, tz="UTC").isoformat()))
        assert ok["grade"] == "A", age_ns
    bad = dp.classify_print(**base(trade_ns=trade_ns, quote_ts=pd.Timestamp(trade_ns - 1_501_000_000, tz="UTC").isoformat()))
    assert bad["grade"] == "U" and "stale_quote" in bad["reason"]


def test_special_after_hours_cancel_correct_not_certified():
    special = dp.classify_print(**base(conditions=["@", "7"]))
    assert special["grade"] == "U" and "special_condition" in special["reason"]
    empty_ok = dp.classify_print(**base(conditions=[]))
    assert empty_ok["grade"] == "A"
    after = dp.classify_print(**base(trade_ns=ns_at("16:05:00.000"),
                                     quote_ts=pd.Timestamp(f"{DAY} 16:04:59.700", tz=NY).isoformat(),
                                     when="盘后"))
    assert after["grade"] == "U" and "after_hours" in after["reason"]
    voided = dp.classify_print(**base(void=True))
    assert voided["excluded"] and voided["front"] == "" and "cancel_correct" in voided["reason"]
    corrected = dp.classify_print(**base(update="corrected"))
    assert corrected["excluded"]


def test_sub_penny_decimal_boundaries():
    got = dp.classify_print(**base(price="100.1000", bid="99.9000", ask="100.1000"))
    assert got["position"] == "ASK" and got["grade"] == "A"
    mid = dp.classify_print(**base(price="100.0000", bid="99.9000", ask="100.1000"),
                            prev_trades=[trade("09:59:50.000", "99.9900")])
    assert mid["position"] == "MID"
    # 2P == A+B exactly with Decimal, not float
    assert dp.quote_position("100.00", "99.90", "100.10") == "MID"
    assert Decimal("100.00") * 2 == Decimal("99.90") + Decimal("100.10")


def test_latest_prior_quote_does_not_skip_locked_to_favour_side():
    trade_ns = ns_at("10:00:00.500")
    quotes = [
        quote("10:00:00.100", bid="99.90", ask="100.10"),
        quote("10:00:00.400", bid="100.00", ask="100.00"),  # latest is locked
        quote("10:00:00.600", bid="99.90", ask="100.10"),  # future, ignored
    ]
    picked = dp.latest_prior_quote(quotes, trade_ns)
    assert picked["bp"] in (100.00, "100.00") or float(picked["bp"]) == 100.00
    row = {"price": "100.10", "ns": trade_ns, "conditions": ["@"], "when": ""}
    got = dp.classify_row(row, quotes=quotes)
    assert got["grade"] == "U" and "locked" in got["reason"]


def test_same_second_reverse_order_queries_do_not_share_bucket_quote():
    cache = dp.DpimCache()
    t1 = ns_at("10:00:00.100")
    t2 = ns_at("10:00:00.800")
    quotes = [
        quote("10:00:00.050", bid="99.90", ask="100.10"),
        quote("10:00:00.400", bid="100.00", ask="100.20"),
    ]
    later = {"ticker": "SPY", "ns": t2, "price": "100.20", "conditions": ["@"], "when": "",
             "trade_time_basis": "unknown"}
    earlier = {"ticker": "SPY", "ns": t1, "price": "100.10", "conditions": ["@"], "when": "",
               "trade_time_basis": "unknown"}
    # reverse-order: later print first
    out = dp.resolve_prints([later, earlier], quotes_by_symbol={"SPY": quotes}, cache=cache)
    by_ns = {r["ns"]: r["dpim"] for r in out}
    assert by_ns[t2]["grade"] == "A" and by_ns[t2]["side"] == 1
    assert by_ns[t1]["grade"] == "A" and by_ns[t1]["side"] == 1
    # earlier print must not inherit the later quote at 10:00:00.400
    assert by_ns[t1]["quote_age_ms"] == pytest.approx(50.0)
    assert by_ns[t2]["quote_age_ms"] == pytest.approx(400.0)


def test_different_target_prices_do_not_share_tick_cache():
    cache = dp.DpimCache()
    ns = ns_at("10:00:00.500")
    trades = [trade("09:59:50.000", "99.90"), trade("09:59:55.000", "100.05")]
    quotes = [quote("10:00:00.200")]
    a = {"ticker": "SPY", "ns": ns, "price": "100.00", "conditions": ["@"], "when": "", "trade_time_basis": "unknown"}
    b = {"ticker": "SPY", "ns": ns, "price": "100.10", "conditions": ["@"], "when": "", "trade_time_basis": "unknown"}
    # same ns different price: cache key includes price for resolve as well
    out = dp.resolve_prints([a, b], quotes_by_symbol={"SPY": quotes}, trades_by_symbol={"SPY": trades}, cache=cache)
    assert out[0]["dpim"]["position"] == "MID"
    assert out[1]["dpim"]["position"] == "ASK"
    k1 = dp.cache_key("tick", "SPY", ns, 300, "100.00", "unknown")
    k2 = dp.cache_key("tick", "SPY", ns, 300, "100.10", "unknown")
    assert k1 != k2
    assert dp.CACHE_VERSION in k1


def test_cross_symbol_and_cross_session_prior_ignored():
    trades = [trade("09:59:50.000", "99.90", symbol="QQQ")]
    # nearest_distinct does not itself check symbol; resolve_prints isolates by symbol dict
    spy_trades = []
    got = dp.classify_print(**base(price="100.00"), prev_trades=spy_trades)
    assert got["grade"] == "U"
    overnight = [trade("09:00:00.000", "99.80")]
    got2 = dp.classify_print(**base(price="100.00"), prev_trades=overnight)
    assert got2["grade"] == "U"


def test_cache_does_not_reuse_old_bucket_keys():
    cache = dp.DpimCache()
    ns = ns_at("10:00:00.500")
    cache.put("resolve", "SPY", ns, 1000.0, "100.10", "unknown", {"grade": "A", "side": 1})
    other = cache.get("resolve", "SPY", ns + 1, 1000.0, "100.10", "unknown")
    assert other is None
    same = cache.get("resolve", "SPY", ns, 1000.0, "100.10", "unknown")
    assert same["grade"] == "A"


def test_mocked_historical_fetch_batches_by_symbol(monkeypatch):
    calls = []

    def paged(url, params, key, session=None):
        calls.append((url, params.get("feed"), key))
        if key == "quotes":
            yield [quote("10:00:00.200")]
        else:
            yield [trade("09:59:50.000", "99.98")]

    monkeypatch.setattr(ad, "_paged", paged)
    monkeypatch.setattr(ad, "has_keys", lambda: True)
    rows = [{"ticker": "SPY", "ns": ns_at("10:00:00.500"), "price": "100.10", "conditions": ["@"], "when": ""}]
    out = dp.resolve_prints(rows, allow_network=True)
    assert out[0]["dpim"]["grade"] == "A"
    assert any("/quotes" in u and feed == "sip" for u, feed, key in calls)
    assert any("/trades" in u and feed == "sip" for u, feed, key in calls)


def test_missing_history_marks_unknown_never_forces_side():
    row = {"ticker": "SPY", "ns": ns_at("10:00:00.500"), "price": "100.10", "conditions": ["@"]}
    out = dp.resolve_prints([row], allow_network=False)
    assert out[0]["dpim"]["grade"] == "U"
    assert out[0]["dpim"]["side"] == 0


def test_old_and_new_csv_and_empty(tmp_path):
    old = tmp_path / "2026-12-28.csv"
    old.write_text("日期,时间,代码,时段,价格,股数,成交额,条件码,作废,买价,卖价,推断方向,方向来源\n"
                   "2026-12-28,10:00:00.500,SPY,盘中,100.10,20000,2002000,@,,99.90,100.10,偏买,quote\n",
                   encoding="utf-8")
    rows = dp.load_archive_csv(old)
    assert len(rows) == 1
    got = dp.classify_row(rows[0])
    # old archive has bid/ask but no quote_ts → geometry only, not certified
    assert got["position"] == "ASK"
    assert got["grade"] == "U" and "missing_quote_ts" in got["reason"]
    new = tmp_path / "new.csv"
    new.write_text(old.read_text(encoding="utf-8").rstrip() + ",quote_ts\n", encoding="utf-8")
    # rewrite properly
    new.write_text("日期,时间,代码,时段,价格,股数,成交额,条件码,作废,买价,卖价,推断方向,方向来源,quote_ts,provider_trade_ts\n"
                   f"2026-12-28,10:00:00.500,SPY,盘中,100.10,20000,2002000,@,,99.90,100.10,偏买,quote,"
                   f"{pd.Timestamp(f'{DAY} 10:00:00.200', tz=NY).isoformat()},2026-12-28T15:00:00.500000000Z\n",
                   encoding="utf-8")
    rows2 = dp.load_archive_csv(new)
    got2 = dp.classify_row(rows2[0])
    assert got2["grade"] == "A" and got2["side"] == 1
    empty = tmp_path / "empty.csv"
    empty.write_text("日期,时间,代码,时段,价格,股数,成交额,条件码,作废,买价,卖价,推断方向,方向来源\n", encoding="utf-8")
    assert dp.load_archive_csv(empty) == []


def test_count_and_notional_conservation():
    prints = [
        {"price": "100.10", "bid": BID, "ask": ASK, "ns": ns_at("10:00:00.500"),
         "quote_ts": pd.Timestamp(f"{DAY} 10:00:00.200", tz=NY).isoformat(), "conditions": ["@"], "money": 2e6, "ticker": "SPY"},
        {"price": "100.00", "bid": BID, "ask": ASK, "ns": ns_at("10:00:01.500"),
         "quote_ts": pd.Timestamp(f"{DAY} 10:00:01.200", tz=NY).isoformat(), "conditions": ["@"], "money": 3e6, "ticker": "SPY"},
        {"price": "100.20", "bid": BID, "ask": ASK, "ns": ns_at("10:00:02.500"),
         "quote_ts": pd.Timestamp(f"{DAY} 10:00:02.200", tz=NY).isoformat(), "conditions": ["@"], "money": 4e6, "ticker": "SPY"},
    ]
    resolved = dp.resolve_prints(prints)
    grades = [r["dpim"]["grade"] for r in resolved]
    assert set(grades) <= {"A", "B", "C", "U", "X"}
    assert len(resolved) == 3
    assert sum(float(r["money"]) for r in resolved) == 9e6
    assert sum(1 for g in grades) == 3


def test_front_labels_follow_owner_example_bid_ask():
    qts = pd.Timestamp(f"{DAY} 10:00:00.200", tz=NY).isoformat()
    common = dict(bid="100.00", ask="100.10", trade_ns=ns_at("10:00:00.500"), quote_ts=qts,
                  conditions=["@"], when="")
    cases = [
        ("100.15", "?", "X", "超价差"),
        ("100.10", "BUY", "A", "卖一价"),
        ("100.07", "BUY", "B", "靠近卖一"),
        ("100.05", "MID", "C", "中间价"),
        ("99.90", "?", "X", "超价差"),
        ("100.00", "SELL", "A", "买一价"),
        ("100.03", "SELL", "B", "靠近买一"),
    ]
    trades = [trade("09:59:50.000", "100.00")]
    for price, front, grade, mark in cases:
        got = dp.classify_print(price=price, prev_trades=trades, **common)
        assert (got["front"], got["grade"], got["position_zh"]) == (front, grade, mark)
        if grade == "C":
            assert got["side"] == 0
        if front in ("BUY", "SELL"):
            assert got["side"] in (1, -1)


def test_delayed_with_causal_quote_keeps_candidate_and_report_only_refuses():
    delayed = dp.classify_print(**base(conditions=["@", "Z"], delayed=True))
    assert delayed["grade"] == "A" and delayed["front"] == "BUY"
    assert "DELAYED" in delayed["attributes"]
    refused = dp.classify_print(**base(report_only=True))
    assert refused["grade"] == "U" and refused["front"] == "?"
    assert "report_time_only" in refused["reason"]


def test_outside_and_missing_quote_attributes():
    outside = dp.classify_print(**base(price="100.20"))
    assert outside["front"] == "?" and outside["grade"] == "X"
    assert "OUTSIDE" in outside["attributes"]
    missing = dp.classify_print(**base(bid=None, ask=None, quote_ts=None))
    assert missing["front"] == "?" and missing["grade"] == "U"
    assert "NO QUOTE" in missing["attributes"]
    assert missing["position"] == "NO_QUOTE_OR_INVALID"


def test_quote_index_matches_linear_scan_including_ties_and_shuffle():
    import random
    rng = random.Random(453)
    for _ in range(6000):
        n = rng.randint(0, 40)
        quotes = []
        base = ns_at("10:00:00.000")
        for i in range(n):
            stamp = base + rng.randint(0, 20) * 1_000_000
            quotes.append({"t": pd.Timestamp(stamp, tz="UTC").isoformat(), "bp": 100 + i, "ap": 101 + i, "i": i})
        if rng.random() < 0.5:
            rng.shuffle(quotes)
        index = dp.QuoteIndex(quotes)
        for trade in (base - 1, base, base + 5_000_000, base + 20_000_000, base + 21_000_000):
            old = dp.latest_prior_quote_linear(quotes, trade)
            new = index.latest_before(trade)
            assert (old is None and new is None) or (old is new) or (old == new)


def test_quote_price_time_size_stay_paired():
    q = quote("10:00:00.200", bid="99.91", ask="100.11")
    picked = dp.latest_prior_quote([q], ns_at("10:00:00.500"))
    assert picked["bp"] == "99.91" and picked["ap"] == "100.11"
    assert picked["t"] == q["t"] and picked["bs"] == 10 and picked["as"] == 12
