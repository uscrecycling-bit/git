from __future__ import annotations

import pandas as pd

from quant_lab.darkpool_signals import evaluate_events, finra_signals, split_flow_events


def test_finra_signals_use_trailing_observations_and_start_only_once():
    dates = pd.bdate_range("2020-01-01", periods=300)
    frame = pd.DataFrame({"date": dates, "ticker": "AAA", "short": 100., "total": 200.})
    frame.loc[270:274, "short"] = 150.
    signals = finra_signals(frame)
    high = signals.loc[signals.signal.eq("position20_high")]
    assert len(high) >= 1
    before = finra_signals(frame.iloc[:271])
    left = signals.loc[signals.date.lt(dates[271])].sort_values(["date", "signal"]).reset_index(drop=True)
    right = before.sort_values(["date", "signal"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right, check_dtype=False)
    assert high.groupby("ticker").size().max() < 5


def test_finra_duplicate_keys_fail_closed():
    row = pd.DataFrame({"date": ["2024-01-02", "2024-01-02"], "ticker": ["AAA", "AAA"],
                        "short": [2, 2], "total": [3, 3]})
    try:
        finra_signals(row)
    except ValueError as exc:
        assert "unique" in str(exc)
    else:
        raise AssertionError("duplicate source rows must not be silently aggregated")


def test_split_flow_event_keeps_only_first_day_of_each_contiguous_signal():
    dates = pd.bdate_range("2025-01-01", periods=9)
    flow = pd.DataFrame({"date": dates, "ticker": "AAA", "主动净流入": [100.] * 9,
                         "大单净买": [0.] * 9, "成交额": [1000.] * 9, "收盘": [100.] * 9})
    events = split_flow_events(flow)
    assert not events.empty
    assert events.signal.eq("拆单吸筹").sum() == 1
    assert events.date.iloc[0] == dates[5]


def test_evaluation_uses_next_open_and_pit_roster_and_drops_split_straddlers():
    sessions = pd.bdate_range("2020-12-15", periods=30)
    opens = pd.DataFrame({"AAA": range(100, 130), "BBB": range(100, 130)}, index=sessions, dtype=float)
    members = pd.DataFrame({"members": [frozenset({"AAA"})]}, index=pd.DatetimeIndex([sessions[0]]))
    events = pd.DataFrame({"date": [sessions[0], sessions[0], sessions[10]],
                           "ticker": ["AAA", "BBB", "AAA"], "signal": ["x"] * 3,
                           "direction": [1, 1, 1]})
    result = evaluate_events(events, opens, members, split=pd.Timestamp("2021-01-04"), horizons=(5,))
    assert result.ticker.tolist() == ["AAA"]
    first = result.iloc[0]
    assert first.entry == sessions[1] and first.exit == sessions[6]
    assert first.phase == "发现期"


def test_short_return_uses_inverse_price_ratio_and_stale_roster_is_excluded():
    sessions = pd.bdate_range("2020-12-15", periods=30)
    opens = pd.DataFrame({"AAA": range(100, 130)}, index=sessions, dtype=float)
    full_members = pd.DataFrame({"members": [frozenset({"AAA"}), frozenset({"AAA"})]},
                                index=pd.DatetimeIndex([sessions[0], sessions[20]]))
    members = full_members.iloc[:1]
    events = pd.DataFrame({"date": [sessions[20]], "ticker": ["AAA"], "signal": ["short"], "direction": [-1]})
    result = evaluate_events(events, opens, members, split=sessions[15], horizons=(5,))
    assert result.empty  # the PIT roster snapshot is stale by the event date

    members = full_members
    result = evaluate_events(events, opens, members, split=sessions[15], horizons=(5,))
    assert len(result) == 1
    assert result.iloc[0].asset_return < 0  # monotonically rising prices lose for a short


