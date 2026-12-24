import pandas as pd
import pytest

from quant_lab import alpaca_data as ad
from quant_lab.aggressor_calibration import day_row, quote_sides, render


def _book(prices, stamp="2026-12-23 10:00:00"):
    index = pd.date_range(stamp, periods=len(prices), freq="s", tz="America/New_York")
    raw = pd.DataFrame({
        "price": prices,
        "size": [100] * len(prices),
        "exchange": ["Q"] * len(prices),
        "conditions": [[] for _ in prices],
    }, index=index)
    return ad.classify(raw, bounds=(index[0].normalize() + pd.Timedelta(hours=9, minutes=30),
                                    index[0].normalize() + pd.Timedelta(hours=16)))


def _quotes(index, bid, ask, shift="-1s"):
    return pd.DataFrame({"bid": bid, "ask": ask}, index=index + pd.Timedelta(shift))


def test_quote_uses_only_the_quote_before_the_trade():
    book = _book([10.10])
    same_time = _quotes(book.index, [10.0], [10.10], "0s")
    later = _quotes(book.index, [10.0], [10.10], "1s")
    earlier = _quotes(book.index, [10.0], [10.10], "-1s")
    assert quote_sides(book, same_time).iloc[0] == 0
    assert quote_sides(book, later).iloc[0] == 0
    assert quote_sides(book, earlier).iloc[0] == 1


def test_midpoint_uses_tick_rule_and_inside_spread_stays_blank():
    book = _book([10.20, 10.05, 10.04])
    quotes = _quotes(book.index, [10.0, 10.0, 10.0], [10.10, 10.10, 10.10])
    sides = quote_sides(book, quotes).tolist()
    assert sides[1] == -1  # 中间价，成交价往下，沿用涨跌规则
    assert sides[2] == 0   # 在买卖价之间，但不是中间价


def test_disagreement_delta_and_missing_quote_are_not_invented():
    book = _book([10.00, 10.20, 10.10, 10.05])
    quotes = _quotes(book.index, [10.0] * 4, [10.10] * 4)
    row = day_row("AAPL", "2026-12-23", book, quotes)
    assert row["两边都分出"] == 3
    assert row["分类一致率"] == 2 / 3
    assert row["日Delta差"] == pytest.approx(2020)
    assert row["大单净买差"] == 0
    missing = day_row("AAPL", "2026-12-23", book, pd.DataFrame(columns=["bid", "ask"]))
    assert missing["分类一致率"] is None and missing["日Delta差"] is None
    later = pd.concat([quotes, pd.DataFrame({"bid": [1.0], "ask": [1.1]}, index=book.index[-1:] + pd.Timedelta(seconds=5))])
    assert quote_sides(book, later).tolist() == quote_sides(book, quotes).tolist()
    assert "没有钥匙" in render([], "没有钥匙")


def test_off_exchange_print_does_not_change_the_day():
    book = _book([10.00, 10.20, 10.10])
    extra = book.iloc[[-1]].copy()
    extra["off_exchange"] = True
    extra["price"] = 50
    extra["dollars"] = 5_000_000
    both = pd.concat([book, extra])
    quotes = _quotes(book.index, [10.0] * 3, [10.10] * 3)
    assert day_row("AAPL", "2026-12-23", book, quotes) == day_row("AAPL", "2026-12-23", both, quotes)
