import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from quant_lab import options_smart_money as osm


SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "64_options_smart_money.py"
SPEC = importlib.util.spec_from_file_location("options_smart_money_study", SCRIPT)
study = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(study)


def test_oi_is_available_only_on_next_market_session():
    sessions = pd.bdate_range("2026-01-02", periods=4)
    raw = pd.DataFrame({"date": [sessions[0], sessions[-1]], "ticker": ["AAA", "AAA"], "put_oi": [10, 20]})
    got = osm.available_on_next_session(raw, sessions)
    assert got["available_date"].tolist() == [sessions[1]]
    assert got["put_oi"].tolist() == [10]


def test_put_oi_unwind_uses_past_year_threshold_and_next_session_availability():
    sessions = pd.bdate_range("2025-01-02", periods=280)
    oi = pd.DataFrame({"date": sessions, "ticker": "AAA", "put_oi": 100.0})
    oi.loc[265, "put_oi"] = 50.0
    close = pd.DataFrame({"AAA": 100.0}, index=sessions)
    got = osm.put_hedge_unwind_signal(oi, close, sessions)
    events = got.loc[got.signal, "date"].tolist()
    assert events == [sessions[266]]
    assert got.loc[got.date.eq(sessions[266]), "put_oi_drop_5d"].iloc[0] == .5
    assert got.loc[got.date.eq(sessions[266]), "threshold_1y_p80"].notna().all()


def test_future_oi_cannot_change_earlier_signal_history():
    sessions = pd.bdate_range("2025-01-02", periods=300)
    oi = pd.DataFrame({"date": sessions, "ticker": "AAA", "put_oi": 100.0})
    oi.loc[270, "put_oi"] = 40.0
    close = pd.DataFrame({"AAA": 100 + np.arange(300) * .01}, index=sessions)
    before = osm.put_hedge_unwind_signal(oi, close, sessions)
    changed = oi.copy()
    changed.loc[280:, "put_oi"] = np.arange(20, 40)
    after = osm.put_hedge_unwind_signal(changed, close, sessions)
    pd.testing.assert_frame_equal(before.loc[before.date.le(sessions[275])].reset_index(drop=True),
                                  after.loc[after.date.le(sessions[275])].reset_index(drop=True))


def test_put_oi_requires_full_lookback_instead_of_falling_back_to_short_sample():
    sessions = pd.bdate_range("2026-01-02", periods=80)
    oi = pd.DataFrame({"date": sessions, "ticker": "AAA", "put_oi": np.linspace(100, 50, len(sessions))})
    close = pd.DataFrame({"AAA": 100.0}, index=sessions)
    got = osm.put_hedge_unwind_signal(oi, close, sessions)
    assert not got.signal.any()
    assert got.threshold_1y_p80.isna().all()


def test_long_dated_calls_only_use_180_plus_contracts_and_prior_20_day_volume():
    sessions = pd.bdate_range("2026-01-02", periods=30)
    contracts = pd.DataFrame({"date": sessions, "ticker": "AAA", "dte": 220, "call_volume": 10.0})
    contracts.loc[25, "call_volume"] = 31.0
    short = pd.DataFrame({"date": sessions, "ticker": "AAA", "dte": 30, "call_volume": 1000.0})
    got = osm.long_dated_call_signal(pd.concat([contracts, short], ignore_index=True), sessions)
    assert got.loc[got.signal, "date"].tolist() == [sessions[25]]
    assert got.loc[got.date.eq(sessions[25]), "prior_20d_mean"].iloc[0] == 10.0


def test_aggregate_option_summaries_cannot_masquerade_as_long_dated_contract_volume():
    sessions = pd.bdate_range("2026-01-02", periods=30)
    total_volume = pd.DataFrame({"date": sessions, "ticker": "AAA", "call_volume": 1000.0})
    got = osm.long_dated_call_signal(total_volume, sessions)
    assert got.empty
    assert "dte" not in got.columns


def test_same_direction_flow_is_past_five_day_large_order_net_buy_only():
    sessions = pd.bdate_range("2026-01-02", periods=7)
    flow = pd.DataFrame({"date": sessions[:6], "ticker": "AAA", "大单净买": [1, 1, 1, 1, 1, -10]})
    events = pd.DataFrame({"date": [sessions[3], sessions[4], sessions[5], sessions[6]],
                           "ticker": ["AAA"] * 4})
    got = osm.same_direction_flow(flow, events)
    assert pd.isna(got.flow_same_direction.iloc[0])
    assert got.flow_same_direction.iloc[1:3].tolist() == [True, False]
    assert pd.isna(got.flow_5d_net_buy.iloc[-1])


def test_forward_open_return_uses_next_open_exit_and_two_sided_cost():
    sessions = pd.bdate_range("2026-01-02", periods=10)
    opens = pd.DataFrame({"AAA": 100 + np.arange(10)}, index=sessions)
    got = osm.forward_open_return(opens, "AAA", sessions[1], 3)
    expected = (opens.iloc[5, 0] / opens.iloc[2, 0]) * (1 - .001) ** 2 - 1
    assert np.isclose(got, expected)


def test_cohorts_use_actual_entry_and_exit_sessions_and_drop_crossovers():
    sessions = pd.bdate_range("2026-01-02", periods=20)
    dates = pd.DatetimeIndex([sessions[1], sessions[7], sessions[9]])
    got = osm.classify_cohorts(dates, sessions, sessions[10], horizon=5)
    assert got.tolist() == ["发现期", "跨界/不可用", "验证期"]


def test_source_coverage_tracks_per_ticker_history_and_required_columns():
    frame = pd.DataFrame({"date": ["2026-01-02", "2026-01-05", "2026-01-05"],
                          "ticker": ["AAA", "AAA", "BBB"], "put_oi": [10, np.nan, 2]})
    got = osm.source_coverage(frame, date_col="date", ticker_col="ticker", required_value_cols=("put_oi",))
    assert got["rows"] == 3
    assert got["tickers"] == 2
    assert got["max_rows_per_ticker"] == 2
    assert got["eligible_rows"] == 2


def test_report_marks_no_sample_as_insufficient_not_invalid():
    audit = {"OI source": {"rows": 12, "tickers": 2, "first": "2026-01-01", "last": "2026-01-16",
                            "sessions": 8, "max_rows_per_ticker": 5}}
    report = study.build_report(audit, {"test.parquet": "abc"}, latest_price_date="2026-01-16",
                                event_counts={"A": 0, "B": 0, "A+flow": 0, "B+flow": 0})
    assert "数据不足以检验" in report
    assert "零事件不是零收益，也不是策略无效" in report
    assert "正式 0 票" in report
    assert "test.parquet" in report


