from datetime import datetime
from zoneinfo import ZoneInfo

from quant_lab.flow_quiet_window import quiet_window_end, wait_for_alpaca_capacity

ET = ZoneInfo("America/New_York")


def test_quiet_window_is_weekday_16_to_17_et():
    assert quiet_window_end(datetime(2026, 12, 18, 16, 20, tzinfo=ET)) == datetime(2026, 12, 18, 17, 0, tzinfo=ET)
    assert quiet_window_end(datetime(2026, 12, 18, 15, 59, tzinfo=ET)) is None
    assert quiet_window_end(datetime(2026, 12, 19, 16, 20, tzinfo=ET)) is None


def test_wait_ends_at_17_et():
    times = iter([datetime(2026, 12, 18, 16, 30, tzinfo=ET), datetime(2026, 12, 18, 17, 0, tzinfo=ET)])
    sleeps = []
    waited = wait_for_alpaca_capacity(now_fn=lambda _tz: next(times), sleep_fn=sleeps.append)
    assert sleeps == [1800.0]
    assert waited == 1800.0


def test_focus_job_can_use_reserved_window(monkeypatch):
    monkeypatch.setenv("FLOW_ALLOW_DURING_QUIET_HOUR", "1")
    assert wait_for_alpaca_capacity(now_fn=lambda _tz: (_ for _ in ()).throw(AssertionError()), sleep_fn=lambda _: None) == 0.0
