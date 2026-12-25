import pandas as pd

from quant_lab import alpaca_data as ad
from scripts import alpaca_live_auto as auto

T = lambda s: pd.Timestamp(f"2026-12-23 {s}", tz=ad.NY)  # noqa: E731


def times(slots):
    return [f"{t:%H:%M}" for t in slots]


def test_shifts_cover_every_slot_once():
    assert times(auto.todo(T("08:00"), "12:30")) == ["10:12", "12:12"]
    assert times(auto.todo(T("12:15"), "16:30")) == ["14:12", "16:12"]
    assert auto.todo(T("16:20"), "16:30") == []


def test_late_start_without_handover_reports_from_open():
    assert not auto.missed(T("09:00"), False)
    assert auto.missed(T("11:00"), False)
    assert not auto.missed(T("12:15"), True)


def test_report_retries_then_tells_discord(monkeypatch):
    calls, sent = [], []
    monkeypatch.setattr(auto.time, "sleep", lambda s: None)
    monkeypatch.setattr(auto.lm, "collect", lambda *a: calls.append(1) or 1 / 0)
    monkeypatch.setattr(auto.am, "share", lambda got: sent.append(got["text"]) or "已发送")
    assert auto.report(False) == "已发送" and len(calls) == 2 and "没跑成" in sent[0]
    monkeypatch.setattr(auto.lm, "collect", lambda *a: {"status": "closed", "day": "2026-12-25"})
    assert auto.report(False) == "没有新内容，不发" and len(sent) == 1
