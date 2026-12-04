from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_lab import model_arena as arena


def test_breakout_filters_and_exit_exclude_current_bar_from_thresholds():
    dates = pd.bdate_range("2021-01-01", periods=90)
    close = pd.DataFrame({"A": 10.0, "B": 10.0}, index=dates)
    high, low, volume = close + 1, close - 1, close * 10
    spy = close["B"].copy()
    members = close.notna()
    close.loc[dates[70], "A"] = 12
    high.loc[dates[70], "A"] = 13
    volume.loc[dates[70], "A"] = 150
    close.loc[dates[71], "A"] = 8
    low.loc[dates[71], "A"] = 7
    result = arena.technical_signals(close, high, low, volume, spy, members)
    assert result["breakout"].loc[dates[70], "A"]
    assert result["relative"].loc[dates[70], "A"]
    assert result["volume"].loc[dates[70], "A"]
    assert result["exit"].loc[dates[71], "A"]

    disrupted = [table.copy() for table in (close, high, low, volume)]
    for table in disrupted:
        table.loc[dates[71]:] *= 500
    altered = arena.technical_signals(*disrupted, spy, members)
    for name, original in result.items():
        pd.testing.assert_frame_equal(original.loc[:dates[70]], altered[name].loc[:dates[70]])


def test_events_use_next_open_pair_exits_and_keep_missing_symbols():
    dates = pd.bdate_range("2021-01-01", periods=65)
    open_ = pd.DataFrame(100.0, index=dates, columns=["A", "B", "C"])
    close = open_.copy()
    signals = {name: open_.isna() for name in ("breakout", "relative", "volume", "exit")}
    signals["eligible"] = open_.notna()
    signals["breakout"].loc[dates[[0, 1]], ["A", "B"]] = True
    signals["relative"].loc[dates[0], "A"] = True
    signals["volume"].loc[dates[0], "A"] = True
    signals["exit"].loc[dates[2], "A"] = True
    open_.loc[dates[0], "A"] = 2
    open_.loc[dates[1], ["A", "B"]] = [110, np.nan]
    open_.loc[dates[3], "A"] = np.nan
    close.loc[dates[2], "A"] = 90
    close.loc[dates[3], "A"] = 500
    open_.loc[dates[21], "A"] = 121
    out = arena.event_returns(open_, close, signals)
    assert out["stock"].tolist() == ["A", "B"]
    assert out["filled"].tolist() == [True, False]
    row = out.iloc[0]
    assert row["fixed"] == pytest.approx(arena.net_return(110, 121))
    assert row["turtle"] == pytest.approx(arena.net_return(110, 90))
    assert row["turtle_proxy"]
    assert row["random"] == pytest.approx((row["fixed"] + arena.net_return(100, 100)) / 2)

    groups = {name: delta for name, _, _, delta in arena.event_comparisons(out[out["filled"]])}
    assert groups[arena.TURTLE].iloc[0] == pytest.approx(row["turtle"] - row["fixed"])
    assert groups[arena.FIXED_EXIT[3]].iloc[0] == pytest.approx(0)


def test_event_crossing_split_is_excluded_and_holdout_starts_at_next_open():
    dates = pd.bdate_range("2020-12-01", periods=65)
    prices = pd.DataFrame({"A": 100.0, "B": 100.0}, index=dates)
    signals = {name: prices.isna() for name in ("breakout", "relative", "volume", "exit")}
    signals["eligible"] = prices.notna()
    signals["breakout"].loc["2020-12-22", "A"] = True
    signals["breakout"].loc["2020-12-31", ["A", "B"]] = True
    result = arena.event_returns(prices, prices, signals)
    assert result["date"].tolist() == [pd.Timestamp("2020-12-31")]
    assert result["period"].tolist() == ["validation"]
    assert result["stock"].tolist() == ["B"]


def test_cohorts_use_common_point_in_time_pool_and_no_future_exit_filter():
    dates = pd.bdate_range("2020-01-01", "2023-03-31")
    signal = pd.Timestamp("2021-12-31")
    stocks = ["A", "B", "C", "D", "E", "OUT", "NOFACTOR"]
    close = pd.DataFrame(100.0, index=dates, columns=stocks)
    open_ = close.copy()
    members = close.notna()
    members.loc[signal, "OUT"] = False
    value = pd.DataFrame([[10, 5, 4, 3, 2, 99, 100]], index=[signal], columns=stocks)
    quality = pd.DataFrame([[3, 10, 4, 2, 1, 99, np.nan]], index=[signal], columns=stocks)
    entry = pd.Timestamp("2022-01-03")
    planned_exit = pd.Timestamp("2023-01-02")
    open_.loc[entry, "B"] = np.nan
    open_.loc[planned_exit, "A"] = np.nan
    close.loc[entry:, "A"] = np.nan
    result = arena.cohort_returns(open_, close, members, value, quality).loc[signal]

    assert result["pool"] == 5
    assert result["picked"] == 1
    assert result["unfilled"] == 1
    assert result["zero_recovery"] == 1
    assert result["价值"] == pytest.approx(-1)
    assert result["质量"] == pytest.approx(0)
    assert result["价值加质量"] == pytest.approx(0)
    assert result["同池等权"] == pytest.approx((-1 + 3 * arena.net_return(100, 100)) / 5)


def test_quarter_dates_exclude_incomplete_or_uncovered_roster_quarter():
    dates = pd.bdate_range("2021-01-01", "2021-10-01")
    result = arena.quarterly_dates(dates, pd.Timestamp("2021-08-19"))
    assert result.tolist() == [pd.Timestamp("2021-03-31"), pd.Timestamp("2021-06-30")]


def test_research_requires_sip_without_yahoo_fallback(monkeypatch):
    from importlib import import_module

    script = import_module("examples.44_model_arena")
    monkeypatch.delenv("PRICE_CACHE", raising=False)
    monkeypatch.setenv("PRICE_SOURCE", "yahoo")
    monkeypatch.setattr(script.ad, "has_keys", lambda: False)
    monkeypatch.setattr(script.pm, "download_prices", lambda *a, **kw: pytest.fail("unexpected download"))
    with pytest.raises(SystemExit, match="Alpaca SIP"):
        script.prepare_market()
    assert script.os.environ["PRICE_SOURCE"] == "alpaca"


def test_quarterly_factors_use_raw_signal_close_and_previous_filing_session(monkeypatch):
    from importlib import import_module

    script = import_module("examples.44_model_arena")
    sessions = pd.DatetimeIndex(["2021-03-30", "2021-03-31", "2021-04-01"])
    close = pd.DataFrame({"A": [50.0, 51.0, 52.0]}, index=sessions)

    def raw_bars(symbols, start, end, adjustment):
        assert symbols == ["A"] and start == sessions[1] and end == sessions[2]
        assert adjustment == "raw"
        raw = pd.DataFrame({"Close": [102.0]}, index=sessions[[1]].tz_localize("America/New_York"))
        return {"A": raw}

    def fundamentals(b):
        assert b["rebal"].equals(sessions[[0]])
        assert b["raw_close"].loc[sessions[0], "A"] == 102
        return {}, {"盈利收益率": b["raw_close"] / 102, "盈利能力": b["raw_close"] / 51}

    monkeypatch.setattr(script.ad, "bars", raw_bars)
    monkeypatch.syspath_prepend(str(script.ROOT / "examples"))
    factor_module = import_module("19_fundamental_factors")
    monkeypatch.setattr(factor_module, "fundamental_panels", fundamentals)
    value, quality = script.quarterly_factors({"Close": close}, sessions[[1]])
    assert value.loc[sessions[1], "A"] == 1
    assert quality.loc[sessions[1], "A"] == 2
