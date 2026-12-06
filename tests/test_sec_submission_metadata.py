import json
from unittest.mock import Mock

import pytest
import requests

from quant_lab import sec_edgar


def test_submission_metadata_resolves_recent_and_archived_accessions(monkeypatch):
    recent = {"filings": {"recent": {
        "accessionNumber": ["0000000001-25-000001"], "filingDate": ["2025-02-18"],
        "acceptanceDateTime": ["2025-02-18T21:30:00Z"], "reportDate": ["2024-12-31"], "form": ["10-K"]},
        "files": [{"name": "CIK0000000001-submissions-001.json", "filingFrom": "2010-01-01", "filingTo": "2024-12-31"}]}}
    old = {"accessionNumber": ["0000000001-24-000001"], "filingDate": ["2024-02-20"],
           "acceptanceDateTime": ["2024-02-20T21:30:00Z"], "reportDate": ["2023-12-31"], "form": ["10-K"]}
    def fake_get(url):
        if url.endswith("CIK0000000001.json"):
            return json.dumps(recent).encode()
        if url.endswith("submissions-001.json"):
            return json.dumps(old).encode()
        raise AssertionError(url)
    monkeypatch.setattr(sec_edgar, "_get", fake_get)

    got = sec_edgar.submission_metadata_by_cik(1, {"0000000001-24-000001", "0000000001-25-000001"})
    assert got["000000000124000001"]["accepted_at"] == "2024-02-20T21:30:00Z"
    assert got["000000000125000001"]["period_end"] == "2024-12-31"


def test_get_retries_rate_limit_but_not_permanent_http_error(monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", "test contact@example.invalid")
    monkeypatch.setattr(sec_edgar.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(sec_edgar.time, "time", lambda: 100.0)
    throttled = Mock(status_code=429, headers={"Retry-After": "0"})
    throttled.raise_for_status.side_effect = requests.HTTPError(response=throttled)
    success = Mock(content=b"ok")
    success.raise_for_status.return_value = None
    get = Mock(side_effect=[throttled, success])
    monkeypatch.setattr(requests, "get", get)
    sec_edgar._last_call[0] = 0.0
    assert sec_edgar._get("https://data.sec.gov/test") == b"ok"
    assert get.call_count == 2


def test_get_accepts_http_date_retry_after(monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", "test contact@example.invalid")
    monkeypatch.setattr(sec_edgar.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(sec_edgar.time, "time", lambda: 100.0)
    throttled = Mock(status_code=503, headers={"Retry-After": "Thu, 01 Jan 1970 00:01:40 GMT"})
    throttled.raise_for_status.side_effect = requests.HTTPError(response=throttled)
    success = Mock(content=b"ok")
    success.raise_for_status.return_value = None
    get = Mock(side_effect=[throttled, success])
    monkeypatch.setattr(requests, "get", get)
    sec_edgar._last_call[0] = 0.0
    assert sec_edgar._get("https://data.sec.gov/test") == b"ok"
    assert get.call_count == 2


def test_get_does_not_retry_permanent_404(monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", "test contact@example.invalid")
    monkeypatch.setattr(sec_edgar.time, "sleep", lambda _seconds: None)
    missing = Mock(status_code=404, headers={})
    missing.raise_for_status.side_effect = requests.HTTPError(response=missing)
    get = Mock(return_value=missing)
    monkeypatch.setattr(requests, "get", get)
    sec_edgar._last_call[0] = 0.0
    with pytest.raises(requests.HTTPError):
        sec_edgar._get("https://data.sec.gov/not-found")
    assert get.call_count == 1
