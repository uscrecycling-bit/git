"""Codex v3 复核（2026-12-03，PR #3）的合成反例，修复后作为回归测试保留。"""

from copy import deepcopy

import pandas as pd
import pytest

from quant_lab import alpaca_data, free_data, fundamentals_pit, pro_model


def test_explicit_alpaca_source_is_not_silently_overridden_by_unverified_cache(tmp_path, monkeypatch):
    dates = pd.DatetimeIndex(["2021-01-04"])
    cached = {"Close": pd.DataFrame({"SPY": [999.0]}, index=dates)}
    alpaca = {"Close": pd.DataFrame({"SPY": [100.0]}, index=dates)}
    path = tmp_path / "prices.pkl"
    pd.to_pickle(cached, path)
    monkeypatch.setenv("PRICE_CACHE", str(path))
    monkeypatch.setenv("PRICE_SOURCE", "alpaca")
    monkeypatch.setattr(alpaca_data, "has_keys", lambda: True)
    monkeypatch.setattr(alpaca_data, "daily_panel", lambda *args: alpaca)

    result = pro_model.download_prices(["SPY"], "2021-01-04")
    assert result["Close"].iloc[0, 0] == 100.0


def test_cot_holiday_week_waits_until_the_actual_release():
    rows = [{"report_date_as_yyyy_mm_dd": "2026-06-16", "open_interest_all": "100"}]
    actual_release = pd.Timestamp("2026-06-22")  # CFTC official 2026 release schedule
    assert free_data.cot_parse(rows)["可用日"].iloc[0] == actual_release


def test_late_direct_q4_does_not_erase_a_previously_available_inferred_q4():
    data = [
        ("2020-01-01", "2020-03-31", "2020-05-01", 1.0),
        ("2020-04-01", "2020-06-30", "2020-08-01", 1.0),
        ("2020-07-01", "2020-09-30", "2020-11-01", 1.0),
        ("2020-01-01", "2020-12-31", "2021-02-01", 4.5),
    ]
    rows = [dict(start=a, end=b, filed=c, val=d, form="10-K") for a, b, c, d in data]
    historical = {"facts": {"us-gaap": {"EarningsPerShareDiluted": {"units": {"USD/shares": rows}}}}}
    updated = deepcopy(historical)
    series = updated["facts"]["us-gaap"]["EarningsPerShareDiluted"]["units"]["USD/shares"]
    series.append(dict(start="2020-10-01", end="2020-12-31", filed="2021-04-01", val=1.6, form="10-K/A"))
    cutoff = pd.Timestamp("2021-03-01")

    def available(facts):
        q = fundamentals_pit.quarterly_eps(facts)
        return q[q["filed"] <= cutoff].reset_index(drop=True)

    pd.testing.assert_frame_equal(available(historical), available(updated))


def test_liquidating_stock_pays_fee_on_the_existing_position():
    dates = pd.bdate_range("2024-01-02", periods=4)
    opens = pd.DataFrame({"A": [100.0] * len(dates)}, index=dates)
    targets = pd.DataFrame({"A": [1.0, 0.0]}, index=dates[:2])
    costs = pd.DataFrame({"A": [10.0, 10.0]}, index=dates[:2])
    returns, *_ = pro_model.simulate(opens, targets, costs)
    assert returns.iloc[1] == pytest.approx(-0.001)
