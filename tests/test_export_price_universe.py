import pandas as pd
import pytest

from scripts.export_price_universe import export


def test_exports_complete_universe_and_real_historical_sessions(tmp_path):
    alpaca = tmp_path / "alpaca.pkl"
    alpaca_close = pd.DataFrame({"DEAD": [1.0, 2.0], "AAA": [3.0, 4.0]}, index=pd.to_datetime(["2016-01-04", "2016-01-05"]))
    pd.to_pickle({"metadata": {"source": "alpaca"}, "prices": {"Close": alpaca_close}}, alpaca)

    calendar = [{"date": d} for d in ["2009-04-15", "2016-01-04", "2016-01-05"]]
    tickers_file, sessions_file = export(alpaca, tmp_path / "out", calendar)
    assert pd.read_csv(tickers_file)["ticker"].tolist() == ["AAA", "DEAD"]
    assert pd.read_csv(sessions_file, parse_dates=["session"])["session"].dt.strftime("%Y-%m-%d").tolist() == [
        "2009-04-15", "2016-01-04", "2016-01-05"
    ]


def test_rejects_non_alpaca_universe(tmp_path):
    alpaca = tmp_path / "prices.pkl"
    close = pd.DataFrame({"SPY": [1.0]}, index=pd.to_datetime(["2020-01-02"]))
    pd.to_pickle({"metadata": {"source": "yahoo"}, "prices": {"Close": close}}, alpaca)
    with pytest.raises(ValueError, match="Alpaca-only"):
        export(alpaca, tmp_path / "out", [{"date": "2020-01-02"}])

