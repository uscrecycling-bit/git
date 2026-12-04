import pandas as pd
import pytest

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


def test_price_cache_offline(tmp_path, monkeypatch):
    import pandas as pd
    from quant_lab.pro_model import download_prices
    idx = pd.bdate_range("2020-01-01", periods=10)
    panel = {k: pd.DataFrame({"AAA": range(10), "BBB": range(10)}, index=idx, dtype=float)
             for k in ["Open", "Close", "RawClose", "Volume", "Dividends"]}
    p = tmp_path / "prices.pkl"
    pd.to_pickle(panel, p)
    monkeypatch.setenv("PRICE_CACHE", str(p))
    monkeypatch.delenv("PRICE_SOURCE", raising=False)
    monkeypatch.setattr(ad, "has_keys", lambda: False)
    out = download_prices(["AAA", "ZZZ"], "2020-01-05", "2020-01-10")
    assert list(out["Close"].columns) == ["AAA"]
    assert out["Close"].index.min() >= pd.Timestamp("2020-01-05")
    assert out["Close"].index.max() <= pd.Timestamp("2020-01-10")


def test_alpaca_source_rejects_unknown_and_mixed_cache(tmp_path, monkeypatch):
    from quant_lab import pro_model as pm

    dates = pd.DatetimeIndex(["2021-01-04"])
    cached = {"Close": pd.DataFrame({"SPY": [999.0]}, index=dates)}
    alpaca = {"Close": pd.DataFrame({"SPY": [100.0]}, index=dates)}
    path = tmp_path / "prices.pkl"
    monkeypatch.setenv("PRICE_CACHE", str(path))
    monkeypatch.setenv("PRICE_SOURCE", "alpaca")
    monkeypatch.setattr(ad, "has_keys", lambda: True)
    monkeypatch.setattr(ad, "daily_panel", lambda *args: alpaca)

    pd.to_pickle(cached, path)
    assert pm.download_prices(["SPY"], "2021-01-04")["Close"].iloc[0, 0] == 100.0
    path.with_suffix(".meta.json").write_text('{"source": "alpaca"}', encoding="utf-8")
    assert pm.download_prices(["SPY"], "2021-01-04")["Close"].iloc[0, 0] == 100.0
    monkeypatch.setenv("PRICE_SOURCE", "alpaca_spliced")
    pd.testing.assert_frame_equal(pm.download_prices(["SPY"], "2021-01-04")["Close"], cached["Close"])
    monkeypatch.setenv("PRICE_SOURCE", "alpaca")
    pd.to_pickle({"metadata": {"source": "alpaca_spliced", "version": 1}, "prices": cached}, path)
    assert pm.download_prices(["SPY"], "2021-01-04")["Close"].iloc[0, 0] == 100.0
    monkeypatch.setattr(ad, "has_keys", lambda: False)
    with pytest.raises(ValueError, match="alpaca_spliced"):
        pm.download_prices(["SPY"], "2021-01-04")


def test_alpaca_source_accepts_verified_offline_cache(tmp_path, monkeypatch):
    from quant_lab.pro_model import download_prices

    dates = pd.DatetimeIndex(["2021-01-04"])
    panel = {"Close": pd.DataFrame({"SPY": [100.0]}, index=dates)}
    metadata = {"source": "alpaca", "version": 1, "feed": "SIP", "adjustment": "splits_and_dividends"}
    path = tmp_path / "prices.pkl"
    pd.to_pickle({"metadata": metadata, "prices": panel}, path)
    monkeypatch.setenv("PRICE_SOURCE", "alpaca")
    monkeypatch.setenv("PRICE_CACHE", str(path))
    monkeypatch.setattr(ad, "has_keys", lambda: False)

    pd.testing.assert_frame_equal(download_prices(["SPY"], "2021-01-04")["Close"], panel["Close"])
