from datetime import date, timedelta

import numpy as np
import pandas as pd

from quant_lab.flow_turn import H, K, MIN_DAYS, MIN_TURNOVER, WINDOW, is_third_friday, turns


def _frame(days, nets, turnover=None, close=None):
    count = len(days)
    return pd.DataFrame({
        "日期": days,
        "大单净买": nets,
        "成交额": [100_000_000.0] * count if turnover is None else turnover,
        "收盘": [100.0] * count if close is None else close,
    })


def _days(start: str, count: int) -> list[date]:
    cursor = date.fromisoformat(start)
    found = []
    while len(found) < count:
        if cursor.weekday() < 5 and not is_third_friday(cursor):
            found.append(cursor)
        cursor += timedelta(days=1)
    return found


def test_parameters_are_fixed():
    assert (K, H, WINDOW, MIN_DAYS, MIN_TURNOVER) == (0.5, 4.0, 40, 25, 50_000_000.0)
    assert is_third_friday(date(2026, 12, 18))
    assert is_third_friday(date(2026, 6, 19))
    assert not is_third_friday(date(2026, 6, 18))


def test_too_short_and_flat_history_emit_nothing():
    days = _days("2026-01-05", 24)
    assert turns(_frame(days, [1e6] * 24)).empty
    days = _days("2026-01-05", 30)
    assert turns(_frame(days, [0.0] * 30)).empty


def test_missing_values_are_not_filled_and_do_not_signal():
    days = _days("2026-01-05", 40)
    nets = [1_000_000.0 if index % 2 == 0 else -1_000_000.0 for index in range(40)]
    frame = _frame(days, nets)
    frame.loc[10, "大单净买"] = np.nan
    frame.loc[11, "成交额"] = np.nan
    frame.loc[12, "收盘"] = np.nan
    found = turns(frame)
    blocked = {days[10].isoformat(), days[11].isoformat(), days[12].isoformat()}
    assert set(found["日期"]).isdisjoint(blocked)


def test_third_friday_is_excluded_from_the_signal_and_the_window():
    normal = _days("2026-01-05", 30)
    expiry = date(2026, 12, 18)
    last = date(2026, 12, 21)
    assert expiry not in normal and last not in normal
    quiet = [1_000_000.0 if index % 2 == 0 else -1_000_000.0 for index in range(30)]
    base = _frame(normal + [last], quiet + [80_000_000.0])
    spiked = _frame(normal + [expiry, last], quiet + [5_000_000_000.0, 80_000_000.0])
    base_hit = turns(base)
    spiked_hit = turns(spiked)
    assert spiked_hit.loc[spiked_hit["日期"].eq(expiry.isoformat())].empty
    assert base_hit.to_dict("records") == spiked_hit.to_dict("records")
    assert base_hit.iloc[-1]["日期"] == last.isoformat()


def test_no_lookahead_and_low_turnover_is_silent():
    days = _days("2026-01-05", 50)
    nets = [1_000_000.0 if index % 2 == 0 else -1_000_000.0 for index in range(50)]
    nets[40] = 80_000_000.0
    original = _frame(days, nets)
    changed = original.copy()
    changed.loc[49, "大单净买"] = -80_000_000.0
    early = set(turns(original).loc[lambda frame: frame["日期"] < days[45].isoformat(), "日期"])
    early_changed = set(turns(changed).loc[lambda frame: frame["日期"] < days[45].isoformat(), "日期"])
    assert early == early_changed
    cheap = original.copy()
    cheap["成交额"] = 10_000_000.0
    assert turns(cheap).empty


def test_a_large_shift_can_signal_only_after_warmup():
    days = _days("2026-01-05", 45)
    nets = [1_000_000.0 if index % 2 == 0 else -1_000_000.0 for index in range(45)]
    nets[-1] = 80_000_000.0
    found = turns(_frame(days, nets))
    assert not found.empty
    assert found.iloc[-1]["方向"] == "转买"
    assert found.iloc[-1]["日期"] == days[-1].isoformat()
    assert float(found.iloc[-1]["强度"]) > H
