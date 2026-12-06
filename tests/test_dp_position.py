import pandas as pd

from quant_lab import dp_position as dpp


def test_net_short_and_position():
    d = pd.date_range("2026-01-01", periods=25, freq="B")
    fs = pd.DataFrame({"date": d, "ticker": "X", "short": 60.0, "total": 100.0})
    fs.loc[24, ["short", "total"]] = [10.0, 100.0]
    close = pd.DataFrame({"date": d, "ticker": "X", "收盘": 2.0})
    dp = dpp.compute(fs, close)
    assert dp["净卖空"].iloc[0] == 20  # 60 - 40
    assert dp["暗池仓位"].iloc[19] == 400
    assert dp["暗池仓位"].iloc[24] == 19 * 20 - 80
    assert dp["暗池仓位$"].iloc[19] == 800
    assert dp["W3方向"].iloc[24] == "Bearish" and dp["W3方向"].iloc[20] == "Bullish"
    assert dp["净卖空方向"].iloc[24] == "Bearish"
    last = dpp.latest(dp)
    assert len(last) == 1 and last["date"].iloc[0] == d[-1]


def test_googl_example():
    # 用户核对用例：GOOGL 2026-12-04 卖空 2.76M / 总 10.84M → 净卖空约 −5.31M（W3Data 显示 Bearish）
    fs = pd.DataFrame({"date": ["2026-12-04"], "ticker": ["GOOGL"], "short": [2761998.8], "total": [10835400.1]})
    dp = dpp.compute(fs)
    assert round(dp["净卖空"].iloc[0] / 1e6, 2) == -5.31
    assert dp["净卖空方向"].iloc[0] == "Bearish"
