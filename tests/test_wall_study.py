import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from quant_lab.wall_study import build_wall_events, sample_readiness
import occ_data


def fake_frames(n=30):
    dates = pd.bdate_range("2026-01-02", periods=n)
    prices = pd.DataFrame({
        "date": dates, "ticker": "SPY", "open": 100.0, "high": 101.0,
        "low": 99.0, "close": 99.0,
    })
    prices.loc[6, "close"] = 99.0   # 5-session endpoint: call-wall reversal
    if n > 21:
        prices.loc[21, "close"] = 101.0  # 20-session endpoint: call-wall breakout
    walls = pd.DataFrame({"date": dates, "ticker": "SPY", "call_wall": 100.0, "put_wall": 90.0})
    return prices, walls


def test_wall_event_uses_prior_session_wall_and_t_plus_one_open():
    prices, walls = fake_frames()
    events = build_wall_events(prices, walls)
    call5 = events[(events.wall_type == "call") & (events.horizon_sessions == 5)].iloc[0]
    call20 = events[(events.wall_type == "call") & (events.horizon_sessions == 20)].iloc[0]
    assert call5.signal_date == prices.loc[1, "date"]
    assert call5.wall_date == prices.loc[0, "date"]
    assert call5.entry_date == prices.loc[2, "date"]
    assert call5.entry_open == 100.0
    assert call5.outcome == "reversal"
    assert call20.outcome == "breakout"
    assert set(events.wall_type) == {"call"}  # synthetic put wall is not touched


def test_same_day_occ_wall_is_never_used_for_that_days_signal():
    prices, walls = fake_frames()
    prices = prices.iloc[:2].copy()
    walls = walls[walls.date == prices.loc[1, "date"]]
    events = build_wall_events(prices, walls)
    assert events.empty


def test_non_overlapping_touch_events_obey_cooldown():
    prices, walls = fake_frames(60)
    events = build_wall_events(prices, walls)
    call5 = events[(events.wall_type == "call") & (events.horizon_sessions == 5)]
    assert len(call5) == 3
    gaps = call5.signal_date.diff().dropna().dt.days
    assert (gaps > 20).all()


def test_unmatured_horizon_is_not_emitted():
    prices, walls = fake_frames(10)
    events = build_wall_events(prices, walls)
    assert set(events.horizon_sessions) == {5}


def test_sample_gate_requires_sixty_distinct_signal_dates():
    dates = pd.bdate_range("2026-01-02", periods=60)
    rows = [{"signal_date": day, "wall_type": "call", "horizon_sessions": 5, "outcome": "reversal"}
            for day in dates]
    ready = sample_readiness(pd.DataFrame(rows))
    assert ready.iloc[0].unique_signal_dates == 60 and ready.iloc[0].ready
    short = sample_readiness(pd.DataFrame(rows[:-1]))
    assert short.iloc[0].unique_signal_dates == 59 and not short.iloc[0].ready


def test_occ_walls_are_missing_when_no_expiry_is_within_sixty_calendar_days():
    ch = pd.DataFrame({"expiry": [pd.Timestamp("2026-04-01")], "strike": [100.0],
                       "call_oi": [1000], "put_oi": [2000]})
    summary = occ_data.summarize(ch, pd.Timestamp("2026-01-01"))
    assert summary["call_wall"] is None
    assert summary["put_wall"] is None

