import csv
from datetime import date

import pandas as pd
import pytest

from quant_lab import economic_calendar, finnhub, signals
from scripts import sixa_report, sixa_v2


class Response:
    def __init__(self, code, json, headers=None):
        self.status_code, self.payload, self.headers = code, json, headers or {}

    def json(self):
        return self.payload


def test_client_keeps_key_in_header_and_retries(monkeypatch):
    sent = []
    replies = iter([Response(429, {}, {"Retry-After": "1"}), Response(200, [])])
    monkeypatch.setattr(finnhub.time, "sleep", lambda _: None)

    def send(url, **options):
        sent.append((url, options))
        return next(replies)

    monkeypatch.setattr(finnhub.requests, "get", send)
    client = finnhub.Client("secret-not-logged")
    assert client.recommendation("AAPL", date(2026, 12, 5)) is None
    assert len(sent) == 2
    for url, options in sent:
        assert url.endswith("/stock/recommendation") and "secret" not in url
        assert options["params"] == {"symbol": "AAPL"}
        assert options["headers"] == {"X-Finnhub-Token": "secret-not-logged"}


def test_future_provider_rows_and_missing_values_are_excluded(monkeypatch):
    client = finnhub.Client("test")
    day = date(2026, 12, 5)

    def row(period, buy):
        return dict(zip(finnhub.RATINGS, (0, buy, 10 - buy, 0, 0))) | {"period": period, "symbol": "AAPL"}

    payloads = {
        "/stock/recommendation": [row("2026-12-20", 9), row("2026-10-01", 4), row("2026-11-01", 5),
                                  row("2026-08-01", 3)],
        "/stock/earnings": [{"symbol": "AAPL", "period": "2026-09-30", "actual": 4, "estimate": 3},
                            {"symbol": "AAPL", "period": "2026-06-30", "actual": 4, "estimate": 4},
                            {"symbol": "AAPL", "period": "2026-03-31", "actual": None, "estimate": 1},
                            {"symbol": "AAPL", "period": "2026-12-31", "actual": 99, "estimate": 1}],
        "/calendar/earnings": {"earningsCalendar": [
            {"symbol": "AAPL", "date": "2026-12-05", "epsActual": 1},
            {"symbol": "AAPL", "date": "2026-12-07", "hour": "amc"},
            {"symbol": "OTHER", "date": "2026-12-06"}]},
    }
    monkeypatch.setattr(client, "get", lambda endpoint, **kw: payloads[endpoint])

    assert client.recommendation("AAPL", day) == {"period": "2026-11-01", "buy_share": 0.5,
                                                  "change_1m_pp": 10.0, "change_3m_pp": 20.0}
    assert client.earnings_beats("AAPL", day) == {"latest_period": "2026-09-30", "beats": 1,
                                                "comparable_quarters": 2}
    assert "2 天" in finnhub.earnings_warning(client.next_earnings("AAPL", day))
    assert not finnhub.earnings_warning({"days_to_earnings": 4})


def test_official_calendars_handle_month_boundary_and_utc():
    fed = '<h4><a id="x">2026 FOMC Meetings</a></h4>'
    fed += '<div class="fomc-meeting__month"><strong>Apr/May</strong></div>'
    fed += '<div class="fomc-meeting__date">30-1*</div>'
    assert economic_calendar.fomc_dates(fed) == [date(2026, 5, 1)]
    bls = ("BEGIN:VCALENDAR\r\nBEGIN:VEVENT\r\nSUMMARY:Consumer Price Index for November 2026\r\n"
           "DTSTART:20261210T133000Z\r\nEND:VEVENT\r\nEND:VCALENDAR")
    stamp, name = economic_calendar.bls_releases(bls)[0]
    assert (name, stamp.strftime("%Y-%m-%d %H:%M")) == ("CPI", "2026-12-10 08:30")
    html = ("<tr><td>Thursday, December 10, 2026</td><td>08:30 AM</td>"
            "<td><a>Consumer Price Index</a> for November 2026</td></tr>")
    assert economic_calendar.bls_monthly_releases(html) == [(stamp, "CPI")]


def test_finnhub_only_adds_observations_and_archives_derived_data(tmp_path, monkeypatch):
    for module in (sixa_v2, sixa_report):
        monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(sixa_v2, "ARCHIVE", tmp_path / "backtests/results")
    monkeypatch.setattr(signals, "DIR", tmp_path / "data/signals")
    monkeypatch.setenv("FINNHUB_API_KEY", "unused")
    monkeypatch.setattr(sixa_v2, "market_tape", lambda *args: {})
    monkeypatch.setattr(sixa_v2, "credit_context", lambda *args: None)
    monkeypatch.setattr(sixa_v2, "intraday_flow", lambda *args: {})
    monkeypatch.setattr(sixa_report, "ea_block", lambda *args, **kwargs: {})
    monkeypatch.setattr(economic_calendar, "upcoming", lambda now: {"FOMC": {"date": "2026-12-09"}})
    monkeypatch.setattr(finnhub.Client, "next_earnings", lambda *args: {"date": "2026-12-07", "days_to_earnings": 2})
    monkeypatch.setattr(finnhub.Client, "recommendation", lambda *args: {
        "period": "2026-12-01", "buy_share": .8, "change_1m_pp": 5, "change_3m_pp": None})
    monkeypatch.setattr(finnhub.Client, "earnings_beats", lambda *args: {"beats": 3, "comparable_quarters": 4})
    now = pd.Timestamp("2026-12-05 11:00", tz="America/New_York")
    snap = sixa_v2.make_snapshot(["AAPL"], now, archive_recommendation=True)
    row = snap["instruments"]["AAPL"]
    assert row["formal_score"] is None
    assert row["dimensions"]["FA"]["metrics"]["Finnhub 观察"]["status"] == "observation"
    assert "2 天" in row["dimensions"]["EA"]["metrics"]["财报风险提示"]
    assert snap["market"]["official_calendar"]["FOMC"]["date"] == "2026-12-09"
    path = tmp_path / "data/finnhub/recommendation/2026-12-05.csv"
    with path.open() as f:
        recorded = list(csv.DictReader(f))
    assert set(recorded[0]) == set(finnhub.FIELDS) and recorded[0]["observed_at"] == now.isoformat()
    sixa_v2.make_snapshot(["AAPL"], now, live=False)
    with path.open() as f:
        assert list(csv.DictReader(f)) == recorded
