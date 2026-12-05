import pandas as pd

from scripts import daily_full_report as daily


def test_daily_skips_closed_market(monkeypatch):
    monkeypatch.setattr(daily.alpaca_data, "has_keys", lambda: True)
    monkeypatch.setattr(daily.sip_sessions, "session_schedule", lambda *args: {})
    assert daily.run("2026-12-05", push=True) == 0


def test_daily_uses_full_watchlist_and_only_notifies_qualifying_reports(monkeypatch):
    received = []
    day = pd.Timestamp("2026-12-04")
    monkeypatch.setattr(daily.alpaca_data, "has_keys", lambda: True)
    monkeypatch.setattr(daily.sip_sessions, "session_schedule", lambda *args: {day: None})
    monkeypatch.setattr(daily.sip_sessions, "completed_sessions", lambda schedule: schedule)
    monkeypatch.setattr(daily.scanners, "read_watchlist", lambda path: ["AAPL", "BRK.B", "NVDA"])
    monkeypatch.setattr(daily.notify, "send_discord", lambda s, dry_run: received.append((s, dry_run)))

    def reports(tickers, *, daily_session):
        assert tickers == ["AAPL", "BRK-B", "NVDA"] and daily_session == day
        return [("AAPL", "significant")], ["NVDA"]

    monkeypatch.setattr(daily.full_report, "main", reports)
    assert daily.run(day, push=False) == 1
    assert received == []
    assert daily.run(day, push=True) == 1
    assert received == [("significant", False)]
