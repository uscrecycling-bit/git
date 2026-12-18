import pandas as pd

from scripts import w3_panel


def test_finra_bootstrap_is_per_ticker_and_fills_short_or_missing_files(monkeypatch, tmp_path):
    idx = pd.date_range("2026-12-10", periods=5, freq="B")
    kline = tmp_path / "data" / "kline"
    kline.mkdir(parents=True)
    pd.DataFrame({"Close": [100] * len(idx)}, index=idx).to_csv(kline / "SPY.csv")
    monkeypatch.setattr(w3_panel, "ROOT", tmp_path)
    finra = tmp_path / "data" / "finra_short"
    monkeypatch.setattr(w3_panel, "FINRA", finra)
    finra.mkdir(parents=True)
    # AAPL has only the newest day; MSFT has no file. Both need all missing sessions.
    pd.DataFrame({"date": [idx[-1]], "short": [10], "total": [20]}).to_csv(finra / "AAPL.csv", index=False)

    calls = []

    def finra_day(day):
        calls.append(pd.Timestamp(day).normalize())
        return pd.DataFrame({"Symbol": ["AAPL", "MSFT"], "ShortVolume": [11, 12], "TotalVolume": [21, 22]})

    from quant_lab import popular
    monkeypatch.setattr(popular, "finra_day", finra_day)
    w3_panel.update_finra(["AAPL", "MSFT"], bootstrap_days=5)

    aapl = pd.read_csv(finra / "AAPL.csv", parse_dates=["date"])
    msft = pd.read_csv(finra / "MSFT.csv", parse_dates=["date"])
    assert len(aapl) == 5
    assert len(msft) == 5
    assert calls == list(idx)


def test_expected_sessions_uses_spy_trading_calendar(monkeypatch, tmp_path):
    idx = pd.to_datetime(["2026-12-14", "2026-12-15", "2026-12-17"])
    kline = tmp_path / "data" / "kline"
    kline.mkdir(parents=True)
    pd.DataFrame({"Close": [1, 1, 1]}, index=idx).to_csv(kline / "SPY.csv")
    monkeypatch.setattr(w3_panel, "ROOT", tmp_path)
    assert w3_panel._expected_sessions(pd.Timestamp("2026-12-17"), 2).tolist() == list(idx[-2:])

