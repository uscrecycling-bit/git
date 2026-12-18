from __future__ import annotations

import json

import pandas as pd
import numpy as np

from quant_lab.bottom_signal_study import archived_events, event_returns, master_bottom_baseline, rebuild_daily_events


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


def test_daily_rebuild_uses_pit_roster_and_keeps_first_event_only(monkeypatch):
    from quant_lab import fear_greed as fg
    import quant_lab.bottom_signal_study as study

    sessions = pd.bdate_range("2020-01-01", periods=100)
    idx = sessions
    close = pd.DataFrame({"SPY": range(100, 200), "AAA": range(100, 200)}, index=idx, dtype=float)
    prices = {"Open": close + 1, "High": close + 2, "Low": close - 2, "Close": close,
              "Volume": pd.DataFrame(1000., index=idx, columns=close.columns)}
    members = pd.DataFrame({"members": [frozenset({"AAA"}), frozenset({"AAA"})]},
                           index=pd.DatetimeIndex([sessions[0], sessions[-1]]))
    flow = pd.DataFrame({"date": sessions, "ticker": "AAA", "大单净买": 10., "成交额": 1000.})
    monkeypatch.setattr(fg, "components", lambda bars, benchmark=None: pd.DataFrame(index=bars.index))
    monkeypatch.setattr(fg, "score", lambda comp: pd.Series(50., index=comp.index))
    monkeypatch.setattr(study, "daily_bottom_rule", lambda bars, money, sentiment: pd.DataFrame(
        {"label": "✅", "tech_score": 4, "money": .01, "sentiment": 30., "signal_score": 6},
        index=bars.index[79:]))

    events, audit = rebuild_daily_events(prices, members, flow, start=sessions[0].strftime("%Y-%m-%d"))

    assert not events.empty, audit
    assert events.ticker.eq("AAA").all()
    assert events.label.eq("✅").all()
    assert events.date.is_monotonic_increasing
    assert all((events.date.iloc[i] - events.date.iloc[i - 1]).days >= 28
               for i in range(1, len(events)))
    assert audit["first_event_after_20_session_cooldown"] == len(events)
    assert audit["missing_flow_bars"] == 0


def test_vectorized_rebuild_matches_frozen_bottom_check_at_sampled_dates():
    from scripts import resonance_board as rb
    from quant_lab.bottom_signal_study import daily_bottom_rule

    rng = np.random.default_rng(31)
    sessions = pd.bdate_range("2019-01-01", periods=420)
    close = 100 * np.exp(np.cumsum(rng.normal(0, .025, len(sessions))))
    bars = pd.DataFrame({"Open": close, "High": close * 1.02, "Low": close * .98,
                         "Close": close, "Volume": rng.integers(1000, 10000, len(close))}, index=sessions)
    money = pd.Series(.01, index=sessions)
    sentiment = pd.Series(50., index=sessions)
    # A causal panic rebound window triggers the same mood flag as production mood().
    sentiment.iloc[300:310] = 20.
    sentiment.iloc[310] = 30.
    actual = daily_bottom_rule(bars, money, sentiment)
    for pos in (79, 110, 200, 310, 419):
        prefix = bars.iloc[:pos + 1]
        score = sentiment.iloc[pos]
        low = sentiment.iloc[max(0, pos - 9):pos + 1].min()
        sd = int(low <= 25 and score >= low + 5)
        expected = rb.bottom_check(prefix, float(money.iloc[pos]), sd)
        got = actual.loc[actual.index == sessions[pos]]
        label = ("✅" if expected and str(expected["底部结论"]).startswith("✅") else
                 "🟡" if expected and str(expected["底部结论"]).startswith("🟡") else None)
        assert (got.iloc[0].label if len(got) else None) == label


def test_formal_stage_excludes_flat_slightly_falling_ma_after_26_week_rise():
    from scripts import resonance_board as rb
    from quant_lab.bottom_signal_study import bottom_zone_mask

    sessions = pd.bdate_range("2025-01-06", periods=40 * 5)
    weekly = np.r_[np.full(10, 140.), np.linspace(140., 95., 4),
                   np.linspace(95., 130., 20), np.linspace(130., 132., 6)]
    close = np.repeat(weekly, 5)
    bars = pd.DataFrame({"Close": close, "High": close * 1.005,
                         "Low": close * .995, "Open": close,
                         "Volume": np.full(len(close), 100_000.)}, index=sessions)
    formal = rb.stage(bars.iloc[:], history=True)
    scalar = rb.stage(bars)
    assert formal.iloc[-1] == scalar
    assert formal.iloc[-1] == "③做顶"
    assert not bottom_zone_mask(bars).iloc[-1]



