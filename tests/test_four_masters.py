from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import importlib.util
from pathlib import Path

from quant_lab import four_masters as fm

_SPEC = importlib.util.spec_from_file_location(
    "four_masters_example", Path(__file__).parents[1] / "examples" / "63_four_masters.py"
)
_EXAMPLE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_EXAMPLE)


def test_master_votes_follow_frozen_rules_and_preserve_missing_as_false():
    rows = pd.DataFrame({
        "威科夫信号": [False, True, False],
        "量价比": [1.2, 0.5, np.nan],
        "威科夫派发": [False, False, False],
        "RS评级": [80, 70, 90],
        "离52周高": [-0.15, -0.1, -0.05],
        "价值前20": [True, False, True],
        "beta": [0.99, 0.9, np.nan],
        "趋势模板": [True, True, False],
    }, index=["a", "b", "c"])
    got = fm.master_votes(rows)
    assert got.loc["a", list(fm.MASTER_COLUMNS)].tolist() == [True, True, True, True]
    assert got.loc["a", "大师数"] == 4
    assert got.loc["b", "大师3+"] == False
    assert got.loc["c", "巴菲特"] == False


def test_technical_count_requires_all_eight_fields_and_counts_only_positive():
    frame = pd.DataFrame([{name: 1 for name in fm.TECH_COLUMNS},
                          {name: 0 for name in fm.TECH_COLUMNS}])
    assert fm.technical_count(frame).tolist() == [8, 0]
    with pytest.raises(ValueError, match="ADX"):
        fm.technical_count(frame.drop(columns=["ADX"]))


def test_cooldown_keeps_first_signal_per_ticker_by_trading_sessions():
    sessions = pd.bdate_range("2024-01-01", periods=45)
    signals = pd.DataFrame({"date": [sessions[0], sessions[19], sessions[20], sessions[21]],
                            "ticker": ["A", "A", "A", "B"]})
    got = fm.first_after_cooldown(signals, sessions, cooldown=20)
    assert got[["date", "ticker"]].values.tolist() == [
        [sessions[0].to_datetime64(), "A"],
        [sessions[20].to_datetime64(), "A"],
        [sessions[21].to_datetime64(), "B"],
    ]


def test_forward_returns_are_next_open_and_charge_both_sides():
    dates = pd.bdate_range("2024-01-01", periods=5)
    op = pd.Series([100, 101, 103, 104, 106], index=dates)
    result = fm.forward_open_returns(op, 2)
    assert result.iloc[0] == pytest.approx((104 / 101) * 0.999**2 - 1)
    assert result.iloc[-2:].isna().all()


def test_event_cohorts_split_by_real_exit_session():
    sessions = pd.bdate_range("2020-12-01", periods=50)
    opens = pd.DataFrame({"A": np.arange(100, 150, dtype=float),
                          "B": np.arange(200, 250, dtype=float)}, index=sessions)
    events = pd.DataFrame({"date": [sessions[14], sessions[40]], "ticker": ["A", "A"],
                           "universe": [["A", "B"], ["A", "B"]]})
    got = fm.event_returns(events, opens, 5, split=pd.Timestamp("2021-01-01"))
    assert set(got["phase"]) == {"发现期", "验证期"}
    assert (got["exit_date"] > got["date"]).all()


def test_equal_weight_cohort_portfolio_charges_entry_exit_cost_and_holds_exact_horizon():
    sessions = pd.bdate_range("2024-01-01", periods=6)
    opens = pd.DataFrame({"A": [100, 110, 120, 130, 140, 150]}, index=sessions)
    events = pd.DataFrame({"date": [sessions[0]], "ticker": ["A"]})
    got = fm.simulate_equal_weight_cohorts(events, opens, horizon=2)
    budget = (1 - fm.ONE_WAY_COST) / 2
    expected = budget * (130 / 110 * (1 - fm.ONE_WAY_COST) - (1 + fm.ONE_WAY_COST))
    assert got["signals"] == 1
    assert got["cohorts"] == 1
    assert got["holding_sessions"] == 2
    assert got["return"] == pytest.approx(expected)


def test_liquidity_state_uses_prior_week_only_and_marks_missing():
    weekly = pd.DataFrame({"日期": pd.to_datetime(["2024-01-03", "2024-01-10", "2024-01-17"]),
                           "4周变化": [100, -1, -2], "13周变化": [200, -1, 2]})
    dates = pd.DatetimeIndex(pd.to_datetime(["2024-01-03", "2024-01-10", "2024-01-17", "2024-01-24"]))
    assert fm.liquidity_state(weekly, dates).tolist() == ["缺失", "上升", "下降", "震荡"]


def test_tepper_credit_confirmation_uses_trailing_window_only():
    spread = pd.Series([1.0] * 252 + [5.0, 4.6])
    result = fm.tepper_credit_confirmation(spread)
    assert not result.iloc[250]
    assert not result.iloc[252]
    assert result.iloc[253]
    changed_future = spread.copy()
    changed_future.iloc[-1] = 0.5
    assert fm.tepper_credit_confirmation(changed_future).iloc[252] == result.iloc[252]


def test_master_rules_reject_unavailable_columns_instead_of_silently_falling_back():
    with pytest.raises(ValueError, match="价值前20"):
        fm.master_votes(pd.DataFrame(columns=["威科夫信号", "量价比", "威科夫派发",
            "RS评级", "离52周高", "beta", "趋势模板"]))


def test_pit_field_uses_latest_filed_value_and_stale_values_expire():
    sessions = pd.bdate_range("2020-01-01", periods=330)
    fund = pd.DataFrame({"ticker": ["A", "A", "A"], "filed": pd.to_datetime(
        ["2020-01-03", "2020-01-03", "2021-01-04"]),
        "field": ["净利润"] * 3, "value": [10.0, 11.0, 20.0]})
    got = _EXAMPLE.pit_field(fund, "净利润", sessions, ["A"], max_age_days=450)
    assert got.loc[pd.Timestamp("2020-01-02"), "A"] != got.loc[pd.Timestamp("2020-01-02"), "A"]
    assert got.loc[pd.Timestamp("2020-01-06"), "A"] == 11.0
    assert got.loc[pd.Timestamp("2021-01-05"), "A"] == 20.0


def test_membership_asof_does_not_use_future_changes():
    members = pd.DataFrame({"members": [frozenset({"A"}), frozenset({"B"})]},
                           index=pd.to_datetime(["2020-01-01", "2020-02-01"]))
    assert _EXAMPLE.members_at(members, pd.Timestamp("2020-01-31")) == frozenset({"A"})
    assert _EXAMPLE.members_at(members, pd.Timestamp("2020-02-01")) == frozenset({"B"})


def test_price_rules_use_only_the_passed_history_window():
    dates = pd.bdate_range("2020-01-01", periods=280)
    close = pd.Series(50 + np.arange(len(dates)) * .2 + np.sin(np.arange(len(dates))), index=dates)
    hist = pd.DataFrame({"Open": close * .999, "High": close * 1.01, "Low": close * .99,
                         "Close": close, "Volume": np.linspace(1e6, 2e6, len(dates))}, index=dates)
    spy = pd.Series(100 + np.arange(len(dates)) * .1, index=dates)
    first = fm.price_signal_row(hist.iloc[:270], spy.iloc[:270])
    changed_future = hist.copy()
    changed_future.iloc[270:, :] = 10000
    second = fm.price_signal_row(changed_future.iloc[:270], spy.iloc[:270])
    assert first == second
    assert set(fm.TECH_COLUMNS).issubset(first)


def test_newey_west_sample_count_is_signal_days_not_cross_section_rows():
    frame = pd.DataFrame({
        "date": [pd.Timestamp("2020-01-02")] * 40 + [pd.Timestamp("2020-01-03")] * 40,
        "asset": [.01] * 80, "pool": [0.0] * 80, "excess": [.01] * 80,
    })
    result = fm.summarize(frame, 5)
    assert result["n"] == 80
    assert result["signal_days"] == 2
    assert np.isnan(result["nw_t"])
    assert np.isnan(result["dsr"])


def test_vectorized_technical_panels_match_frozen_single_series_rules():
    sessions = pd.bdate_range("2020-01-01", periods=360)
    x = np.arange(len(sessions), dtype=float)
    close_a = pd.Series(40 + x * .08 + np.sin(x / 5), index=sessions)
    close_spy = pd.Series(300 + x * .25 + np.cos(x / 8), index=sessions)
    close = pd.DataFrame({"A": close_a, "SPY": close_spy})
    panel = {
        "Open": close * .999, "High": close * 1.01, "Low": close * .99,
        "Close": close, "Volume": pd.DataFrame({"A": 1e6 + x * 100,
                                                "SPY": 1e8 + x * 1000}, index=sessions),
    }
    panels, _ = fm.technical_signal_panels(panel)
    history = pd.DataFrame({"Open": panel["Open"]["A"], "High": panel["High"]["A"],
        "Low": panel["Low"]["A"], "Close": close_a, "Volume": panel["Volume"]["A"]})
    for pos in (260, 300, 359):
        row = sessions[pos]
        legacy = fm.price_signal_row(history.iloc[:pos + 1], close_spy.iloc[:pos + 1])
        for column in ("均线", "RSI", "MACD", "趋势线", "成交量", "相对强度", "ADX"):
            assert int(panels[column].at[row, "A"]) == legacy[column]
        level = fm.institution_wyckoff_row(history.iloc[:pos + 1])
        assert level["机构支撑阻力"] == legacy["机构支撑阻力"]


def test_report_includes_zero_event_rules_and_deflated_sharpe_column():
    sessions = pd.bdate_range("2020-01-01", periods=90)
    opens = pd.DataFrame({"A": 100 + np.arange(90), "B": 50 + np.arange(90) * .5,
                          "SPY": 300 + np.arange(90)}, index=sessions)
    events = pd.DataFrame({"date": [sessions[1], sessions[1]], "ticker": ["A", "SPY"],
                           "universe": [("A", "B"), ("SPY",)],
                           "strategy": ["威科夫", "SPY-流动性-上升"]})
    report = _EXAMPLE.make_report(events, opens, {"first_session": sessions[0],
        "last_session": sessions[-1], "version": 1}, {"PIT覆盖率均值": 1.0,
        "PIT覆盖率最低": 1.0, "价格股票数量": 2})
    assert "| 规则 | 持有日 | 阶段 | 样本事件" in report and "| p | DSR |" in report
    assert "| 大师4 | 5 | 发现期 | 0 |" in report
    assert "多重检验次数：" in report
    market_row = next(line for line in report.splitlines()
                      if line.startswith("| SPY-流动性-上升 | 5 | 发现期 |"))
    cells = market_row.strip("|").split("|")
    assert cells[5:7] == [" — ", " — "]
    assert cells[10:13] == [" — ", " — ", " — "]

