import pandas as pd

from quant_lab import alpaca_data as ad


def test_daily_panel_infers_dividend(monkeypatch):
    idx = pd.date_range("2020-01-02", periods=4, freq="B", tz=ad.NY)
    split = pd.DataFrame({"Open": 100.0, "High": 101.0, "Low": 99.0, "Close": [100.0, 100.0, 99.0, 99.0],
                          "Volume": 1e6, "VWAP": 100.0, "Trades": 10}, index=idx)
    allx = split.copy()
    allx.loc[idx[:2], ["Open", "High", "Low", "Close"]] *= 0.99   # $1 分红，除息日 idx[2]

    def fake_bars(symbols, start, end=None, timeframe="1Day", adjustment="all", session=None):
        assert symbols == ["BRK.B"]
        return {"BRK.B": allx if adjustment == "all" else split}

    monkeypatch.setattr(ad, "bars", fake_bars)
    p = ad.daily_panel(["BRK-B"], "2020-01-01")
    assert list(p["Close"].columns) == ["BRK-B"]
    div = p["Dividends"]["BRK-B"]
    assert abs(div.iloc[2] - 1.0) < 1e-9 and div.drop(div.index[2]).abs().sum() == 0
    assert p["RawClose"]["BRK-B"].iloc[0] == 100.0
