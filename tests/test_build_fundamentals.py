import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_fundamentals as bf  # noqa: E402


def _fact(end, filed, val, start=None, form="10-K", accn="0000320193-24-000001"):
    d = {"end": end, "filed": filed, "val": val, "form": form, "accn": accn}
    if start:
        d["start"] = start
    return d


def test_events_use_filing_dates():
    facts = {"facts": {"us-gaap": {
        "NetIncomeLoss": {"units": {"USD": [_fact("2023-12-31", "2024-02-20", 100.0, "2023-01-01"),
                                            _fact("2024-12-31", "2025-02-18", 120.0, "2024-01-01", accn="0000320193-25-000001")]}},
        "Assets": {"units": {"USD": [_fact("2022-12-31", "2023-02-20", 900.0), _fact("2023-12-31", "2024-02-20", 1000.0),
                                     _fact("2024-12-31", "2025-02-18", 1100.0, accn="0000320193-25-000001")]}},
    }, "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [_fact("2024-12-31", "2025-02-18", 50.0, accn="0000320193-25-000001")]}}}}}
    metadata = {
        "000032019324000001": {"filed": "2024-02-20", "accepted_at": "2024-02-20T21:30:00Z", "period_end": "2023-12-31"},
        "000032019325000001": {"filed": "2025-02-18", "accepted_at": "2025-02-18T21:30:00Z", "period_end": "2024-12-31"},
    }
    sessions = pd.DatetimeIndex(["2024-02-20", "2024-02-21", "2025-02-18", "2025-02-19"])
    ev = bf.events_for(facts, metadata, sessions)
    assert set(ev["field"]) >= {"净利润", "资产增长", "股数"}
    assert ev["filed"].min().year >= 2024  # 不早于申报日
    assert set(ev.columns) == {"filed", "field", "value", "period_end", "accession", "accepted_at", "usable_from_session"}
    assert set(ev["usable_from_session"].dt.strftime("%Y-%m-%d")) == {"2024-02-21", "2025-02-19"}
    assert ev["accession"].notna().all()


def test_restatement_keeps_first_published_value_and_source():
    facts = {"facts": {"us-gaap": {
        "NetIncomeLoss": {"units": {"USD": [
            _fact("2023-12-31", "2024-02-20", 100.0, "2023-01-01", accn="0000320193-24-000001"),
            _fact("2023-12-31", "2025-02-18", 80.0, "2023-01-01", accn="0000320193-25-000001"),
        ]}},
        "Assets": {"units": {"USD": [
            _fact("2023-12-31", "2024-02-20", 1000.0, accn="0000320193-24-000001"),
            _fact("2024-12-31", "2025-02-18", 1100.0, accn="0000320193-25-000001"),
        ]}},
    }}}
    metadata = {
        "000032019324000001": {"filed": "2024-02-20", "accepted_at": "2024-02-20T21:30:00Z", "period_end": "2023-12-31"},
        "000032019325000001": {"filed": "2025-02-18", "accepted_at": "2025-02-18T21:30:00Z", "period_end": "2024-12-31"},
    }
    ev = bf.events_for(facts, metadata, pd.DatetimeIndex(["2024-02-21", "2025-02-19"]))
    net_income = ev[ev["field"].eq("净利润")]
    first = net_income[net_income["period_end"].eq(pd.Timestamp("2023-12-31"))].iloc[0]
    assert first["value"] == 100.0
    assert first["accession"] == "000032019324000001"


def test_missing_acceptance_timestamp_fails_closed():
    facts = {"facts": {"us-gaap": {
        "NetIncomeLoss": {"units": {"USD": [_fact("2023-12-31", "2024-02-20", 100.0, "2023-01-01")]}},
        "Assets": {"units": {"USD": [_fact("2023-12-31", "2024-02-20", 1000.0)]}},
    }}}
    metadata = {"000032019324000001": {"filed": "2024-02-20", "period_end": "2023-12-31"}}
    import pytest
    with pytest.raises(ValueError, match="acceptance timestamp unavailable"):
        bf.events_for(facts, metadata, pd.DatetimeIndex(["2024-02-21"]))


def test_after_close_friday_uses_calendar_next_session_across_holiday():
    facts = {"facts": {"us-gaap": {
        "NetIncomeLoss": {"units": {"USD": [_fact("2024-12-31", "2025-01-17", 100.0, "2024-01-01", accn="0000320193-25-000001")] }},
        "Assets": {"units": {"USD": [_fact("2024-12-31", "2025-01-17", 1000.0, accn="0000320193-25-000001")] }},
    }}}
    metadata = {"000032019325000001": {"filed": "2025-01-17", "accepted_at": "2025-01-17T22:00:00Z",
                                      "period_end": "2024-12-31"}}
    sessions = pd.DatetimeIndex(["2025-01-17", "2025-01-21"])  # Monday was MLK Day and omitted by the exchange calendar.
    ev = bf.events_for(facts, metadata, sessions)
    assert set(ev["usable_from_session"].dt.strftime("%Y-%m-%d")) == {"2025-01-21"}
