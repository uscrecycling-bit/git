import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import price_watch as pw  # noqa: E402

T0 = pd.Timestamp("2026-12-22 09:30", tz=pw.NY)


def run(w, closes, start=0):
    return [(i, m) for i, c in enumerate(closes, start) for m in w.feed(T0 + pd.Timedelta(minutes=i), c)]


def make(sym="NVDA", prev=100.0, levels=((102.0, "昨日高点"),), atr=0.04):
    return pw.Watch(sym, prev, list(levels), atr)


def test_cross_needs_two_bars_so_one_bad_print_is_ignored():
    assert run(make(), [100, 103, 100, 100.5]) == []
    assert run(make(), [100, 102.3, 102.4]) == [(2, "突破 102.00（昨日高点）")]


def test_same_level_is_not_repeated_within_an_hour():
    w = make()
    got = run(w, [100, 102.3, 102.4] + [101, 101] + [102.3, 102.4])
    assert [m for _, m in got] == ["突破 102.00（昨日高点）", "跌破 102.00（昨日高点）"]


def test_opening_gap_reports_from_yesterdays_close():
    got = [m for _, m in run(make(levels=((99, "昨日低点"), (99.2, "50日线"), (97, "20日低点"))), [96, 95.9])]
    assert got[0].startswith("跌破 97.00") and got[1] == "跌破 99.10（昨日低点、50日线）" and got[2] == "当日跌幅超过 3%"


def test_day_steps_fire_once_and_etfs_use_smaller_steps():
    got = [m for _, m in run(make(levels=()), [100, 103.1, 103.2, 103.3])]
    assert got.count("当日涨幅超过 3%") == 1
    assert "当日跌幅超过 1%" in [m for _, m in run(make("SPY", levels=()), [100, 98.9, 98.9])]


def test_fast_move_has_a_cooldown():
    got = [(i, m) for i, m in run(make(levels=(), prev=100), [100] * 11 + [98.4] * 5 + [96.9] * 5) if "10 分钟" in m]
    assert len(got) == 1 and "急跌" in got[0][1]


def test_restart_rebuilds_state_without_repeating():
    closes = [100, 102.3, 102.4, 102.5, 102.6]
    w = make()
    run(w, closes)
    assert run(w, closes) == [] and run(w, [102.7, 102.8], start=5) == []


def test_volume_compares_with_the_same_time_of_day(monkeypatch):
    monkeypatch.setattr(pw.ad, "_default_end", lambda: T0 + pd.Timedelta(minutes=70))
    i = pd.DatetimeIndex([T0 + pd.Timedelta(minutes=60), T0 + pd.Timedelta(minutes=65), T0 + pd.Timedelta(minutes=70)])
    d = pd.DataFrame({"Open": 100.0, "Close": 101.0, "Volume": [1e5, 4e5, 9e9]}, index=i)
    seen, close = {}, T0 + pd.Timedelta(hours=6.5)
    got = pw.volume_alerts({"NVDA": d}, {"NVDA": pd.Series({"10:30": 1e5, "10:35": 1e5, "10:40": 1e5})}, seen, close)
    assert "4.0 倍" in got["NVDA"]                       # 未走完的那根不看
    assert pw.volume_alerts({"NVDA": d}, {"NVDA": pd.Series({"10:35": 1e5})}, seen, close) == {}


ORIGINAL_BARS = pw.minute_bars


def _patch(monkeypatch, now, series, tmp_path):
    out = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setattr(pw, "session", lambda n: (now - pd.Timedelta(minutes=30), now + pd.Timedelta(hours=3)))
    monkeypatch.setattr(pw, "focus", lambda: ["NVDA"])
    monkeypatch.setattr(pw, "build", lambda s, d: {"NVDA": make()})
    monkeypatch.setattr(pw, "usual_volume", lambda *a: {})
    monkeypatch.setattr(pw, "minute_bars", lambda s, t: {"NVDA": series})
    msgs = []
    monkeypatch.setattr(pw, "send", lambda m: msgs.append(m) or True)
    return msgs, out


@pytest.mark.parametrize("ago,count", [(20, 0), (3, 1)])
def test_mid_session_start_only_sends_what_just_happened(monkeypatch, tmp_path, ago, count):
    now = pd.Timestamp.now(tz=pw.NY)
    t = now.floor("min") - pd.Timedelta(minutes=ago)
    ser = pd.Series([100, 102.4, 102.5], index=[t - pd.Timedelta(minutes=2), t - pd.Timedelta(minutes=1), t])
    msgs, out = _patch(monkeypatch, now, ser, tmp_path)
    assert pw.main(["--send"]) == 0 and len(msgs) == count
    if count:
        assert "**NVDA** 102.50（+2.5%）" in msgs[0]


def test_holiday_exits_without_calling_the_next_shift(monkeypatch, tmp_path):
    out = tmp_path / "o"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setattr(pw, "session", lambda n: None)
    assert pw.main(["--send", "--minutes", "335"]) == 0 and out.read_text() == "relay=false\nclosed=false\n"


@pytest.mark.parametrize("plan,feed,label", [("plus", "sip", "全市场实时价"), ("free", "iex", "IEX 实时价")])
def test_feed_follows_the_subscription(monkeypatch, tmp_path, plan, feed, label):
    now = pd.Timestamp.now(tz=pw.NY)
    t = now.floor("min") - pd.Timedelta(minutes=2)
    msgs, _ = _patch(monkeypatch, now, pd.Series(dtype=float), tmp_path)
    monkeypatch.setenv("APCA_REALTIME", "1" if plan == "free" else "")      # 上一轮留下的档位不能沿用
    monkeypatch.setattr(pw.alpaca_plan, "detect", lambda: plan)
    feeds = []

    def paged(url, params, key):
        feeds.append(params["feed"])
        yield {"NVDA": [{"t": (t - pd.Timedelta(minutes=2 - i)).tz_convert("UTC").isoformat(), "c": c} for i, c in enumerate((100, 102.4, 102.5))]}

    monkeypatch.setattr(pw, "minute_bars", ORIGINAL_BARS)
    monkeypatch.setattr(pw.ad, "_paged", paged)
    assert pw.main(["--send"]) == 0
    assert feeds == [feed] and len(msgs) == 1 and label in msgs[0]
