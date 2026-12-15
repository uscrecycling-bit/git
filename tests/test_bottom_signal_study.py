from __future__ import annotations

import json

import pandas as pd

from quant_lab.bottom_signal_study import archived_events, event_returns, master_bottom_baseline


def test_archive_maps_frozen_label_and_deduplicates_by_trading_sessions():
    sessions = pd.bdate_range("2026-01-01", periods=40)
    members = pd.DataFrame({"members": [frozenset({"AAA"}), frozenset({"AAA"})]},
                           index=pd.DatetimeIndex([sessions[0], sessions[-1]]))
    archived = pd.DataFrame({"日期": [sessions[0], sessions[3], sessions[0], sessions[1]],
                             "代码": ["AAA", "AAA", "AAA", "BBB"],
                             "强度": [60, 60, 50, 50]})
    events, audit = archived_events(archived, members, sessions=sessions, cooldown_sessions=20)
    assert len(events) == 2
    assert set(events.label) == {"✅", "🟡"}
    assert audit["excluded_non_pit"] == 1
    assert audit["pit_events_before_cooldown"] == 3


def test_stale_membership_is_not_extrapolated():
    sessions = pd.bdate_range("2026-01-01", periods=30)
    members = pd.DataFrame({"members": [frozenset({"AAA"})]}, index=pd.DatetimeIndex([sessions[10]]))
    archived = pd.DataFrame({"日期": [sessions[11]], "代码": ["AAA"], "强度": [60]})
    events, audit = archived_events(archived, members, sessions=sessions)
    assert events.empty
    assert audit["excluded_after_members_snapshot"] == 1


def test_returns_enter_next_open_and_drop_cohort_straddlers():
    sessions = pd.bdate_range("2020-12-01", periods=40)
    opens = pd.DataFrame({"AAA": range(100, 140), "BBB": range(100, 140)}, index=sessions, dtype=float)
    members = pd.DataFrame({"members": [frozenset({"AAA", "BBB"}), frozenset({"AAA", "BBB"})]},
                           index=pd.DatetimeIndex([sessions[0], sessions[-1]]))
    events = pd.DataFrame({"date": [sessions[0], sessions[15], sessions[20]],
                           "ticker": ["AAA", "AAA", "BBB"], "label": ["✅", "✅", "🟡"]})
    results, coverage = event_returns(events, opens, members, horizons=(5,), split=sessions[18])
    assert len(results) == 2
    first = results.loc[results.date.eq(sessions[0])].iloc[0]
    assert first.entry == sessions[1] and first.exit == sessions[6]
    assert first.phase == "发现期"
    assert set(results.phase) == {"发现期", "验证期"}
    assert coverage[5]["✅"]["straddler"] == 1


def test_master_plus_bottom_parser_reads_only_reference_rows(tmp_path):
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps({"M|大师+底部|1": {"版本": "大师+底部"}, "M|大师|1": {"版本": "大师"}}),
                    encoding="utf-8")
    result = master_bottom_baseline(path)
    assert list(result) == ["M|大师+底部|1"]


