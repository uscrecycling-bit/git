import pandas as pd
import pytest

from quant_lab import alpaca_data as ad
from quant_lab import sip_sessions as sip


def raw(t, p=10.0):
    return {"t": t, "p": p, "s": 100, "x": "N", "c": ["@"]}


@pytest.mark.parametrize("times", [
    ["2026-12-21T14:30:00.123456789Z", "2026-12-21T14:30:01Z", "2026-12-21T14:30:02.5Z"],
    ["2026-12-21T14:30:00Z", "2026-12-21T14:30:01.123456Z", "2026-12-21T14:30:02Z"]])
def test_whole_second_prints_do_not_drop_the_day(monkeypatch, times):
    monkeypatch.setattr(ad, "_get", lambda *a, **k: {"trades": [raw(t) for t in times], "next_page_token": None})
    bounds = (pd.Timestamp("2026-12-21 09:30", tz=ad.NY), pd.Timestamp("2026-12-21 16:00", tz=ad.NY))
    t = sip.session_trades("SPY", bounds)
    assert len(t) == 3 and t["dollars"].sum() == 3000
    assert t.index[1] == pd.Timestamp(times[1]) and t.index.is_monotonic_increasing


def test_parse_errors_keep_a_reason():
    assert "doesn't match" in sip.fetch_error(ValueError("time data doesn't match format"))


def test_prints_sharing_one_timestamp_keep_their_own_direction(monkeypatch):
    """同一时间戳多笔成交，其中一笔是不判方向的特殊条件：整天不能丢，方向也不能错位。"""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    mf = pytest.importorskip("main_force_report")
    a, b = "2026-12-21T14:30:00.5Z", "2026-12-21T14:30:01.25Z"
    skip = sorted(ad.SKIP_CONDITIONS)[0]
    rows = [raw(a, 10), raw(a, 11), {**raw(a, 50), "c": [skip]}, raw(b, 11), raw(b, 9), raw(b, 9)]
    monkeypatch.setattr(ad, "_get", lambda *a, **k: {"trades": rows, "next_page_token": None})
    day = pd.Timestamp("2026-12-21")
    bounds = (pd.Timestamp("2026-12-21 09:30", tz=ad.NY), pd.Timestamp("2026-12-21 16:00", tz=ad.NY))
    t = sip.session_trades("SPY", bounds)
    assert list(t["side"]) == [0, 1, 0, 1, -1, -1]
    r = mf.day_stats("SPY", day, step=1.0, bounds=bounds)
    assert r[0]["成交额"] == 10000 and r[0]["主动净流入"] == 1100 + 1100 - 900 - 900
