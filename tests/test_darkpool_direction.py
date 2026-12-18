import pandas as pd
import pytest

from quant_lab import darkpool_direction as dd

NY = "America/New_York"


def ts(s):
    return pd.Timestamp(f"2026-12-18 {s}", tz=NY)


def trades(rows):
    d = pd.DataFrame(rows, columns=["time", "price", "size"])
    d.index = pd.DatetimeIndex([ts(x) for x in d.pop("time")])
    return d


def quotes(rows):
    d = pd.DataFrame(rows, columns=["time", "bid", "ask"])
    d.index = pd.DatetimeIndex([ts(x) for x in d.pop("time")])
    return d


def test_buy_sell_inside_and_conservation():
    q = quotes([("10:00:00", 100.0, 100.1)])
    t = trades([("10:00:00.5", 100.1, 100), ("10:00:00.6", 100.0, 200), ("10:00:00.7", 100.05, 300)])
    m = dd.match_quotes(t, q)
    assert list(m["side"]) == ["buy", "sell", "unknown"]
    s = dd.daily_summary(m, "2026-12-18", "X")
    total = s["estimated_buy_notional"] + s["estimated_sell_notional"] + s["unknown_notional"]
    assert total == pytest.approx(s["off_notional"])
    assert s["inside_spread_notional"] == pytest.approx(100.05 * 300)


def test_never_uses_future_quote():
    q = quotes([("10:00:00", 99.0, 99.1), ("10:00:02", 100.0, 100.1)])
    t = trades([("10:00:01.9", 100.1, 10)])
    m = dd.match_quotes(t, q, max_age_s=5)
    assert m["bid"].iloc[0] == 99.0  # 用之前的报价，不偷看 10:00:02
    assert m["side"].iloc[0] == "buy"  # 100.1 >= 旧 ask 99.1


def test_stale_crossed_and_missing_quotes_are_unknown():
    q = quotes([("10:00:00", 100.0, 100.1), ("10:00:10", 100.2, 100.2)])
    t = trades([("09:59:59", 100.1, 1), ("10:00:05", 100.1, 1), ("10:00:10.1", 100.2, 1)])
    m = dd.match_quotes(t, q, max_age_s=1)
    assert list(m["side"]) == ["unknown", "unknown", "unknown"]  # 无报价 / 陈旧 / 锁盘
    assert m["invalid_quote"].all()


def test_empty_inputs():
    m = dd.match_quotes(trades([]), quotes([]))
    s = dd.daily_summary(m, "2026-12-18", "X")
    assert s["off_notional"] == 0 and s["quality_status"] == "low_coverage"
    m2 = dd.match_quotes(trades([("10:00:00", 1.0, 1)]), quotes([]))
    assert m2["side"].iloc[0] == "unknown"


def test_price_levels_sum_matches():
    q = quotes([("10:00:00", 100.0, 100.1)])
    t = trades([("10:00:00.5", 100.1, 100), ("10:00:00.6", 100.0, 200)])
    m = dd.match_quotes(t, q)
    lv = dd.price_levels(m, "2026-12-18", "X")
    assert lv[["buy", "sell", "unknown"]].to_numpy().sum() == pytest.approx(100.1 * 100 + 100.0 * 200)
