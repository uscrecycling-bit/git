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
