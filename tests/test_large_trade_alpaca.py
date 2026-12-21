import pandas as pd
import pytest
import requests

from quant_lab import alpaca_data as ad
from quant_lab.large_trade_alpaca import describe_feed, fetch_option_tape, fetch_stock_tape


class FakeResp:
    def __init__(self, payload, code=200):
        self._payload, self.status_code = payload, code

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            response = requests.Response()
            response.status_code = self.status_code
            raise requests.HTTPError(response=response)


class FakeSession:
    def __init__(self, pages):
        self.pages, self.calls = list(pages), []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append({"url": url, "params": dict(params or {})})
        return FakeResp(self.pages.pop(0))


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("APCA_API_KEY_ID", "test-key")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "test-secret")
    monkeypatch.delenv("APCA_REALTIME", raising=False)


def test_quotes_follow_the_same_paged_client_as_trades():
    session = FakeSession([
        {"quotes": [{"t": "2024-06-03T14:00:00Z", "bp": 9, "bs": 1, "ap": 10, "as": 2, "bx": "Q", "ax": "Q"}],
         "next_page_token": "next"},
        {"quotes": [{"t": "2024-06-03T14:00:01Z", "bp": 9.5, "ap": 10.5}], "next_page_token": None},
    ])
    quotes = ad.quotes("ZZZ", "2024-06-03", "2024-06-04", session=session, feed="iex")
    assert list(quotes["bid"]) == [9, 9.5]
    assert session.calls[0]["params"]["feed"] == "iex"
    assert session.calls[1]["params"]["page_token"] == "next"
    trades = FakeSession([{"trades": [{"t": "2024-06-03T14:00:00Z", "p": 10, "s": 1, "x": "Q", "i": "abc"}]}])
    got = ad.trades("ZZZ", "2024-06-03", "2024-06-04", session=trades)
    assert got["trade_id"].iloc[0] == "abc" and trades.calls[0]["params"]["feed"] == "sip"


def test_stock_tape_disabled_without_keys(monkeypatch):
    monkeypatch.delenv("APCA_API_KEY_ID")
    result = fetch_stock_tape("ZZZ", "2024-06-03")
    assert result["ok"] is False and result["reason"] == "missing_alpaca_keys"
    assert result["used_chain_snapshot"] is False


def test_option_tape_stops_when_unauthorized_and_does_not_emit_url():
    session = FakeSession([{"message": "forbidden"}])
    session.pages[0] = {"message": "forbidden"}
    denied = FakeSession([])
    denied.get = lambda url, params=None, headers=None, timeout=None: FakeResp({"message": "no"}, 403)
    result = fetch_option_tape(["ZZZ240621C00100000"], "2024-06-03", session=denied)
    assert result["ok"] is False
    assert result["reason"] == "option_tape_not_authorized"
    assert result["used_chain_snapshot"] is False
    assert "ZZZ240621C00100000" not in str(result["reason"])
    assert "test-secret" not in str(result)


def test_option_tape_parses_symbol_map_and_requires_quotes():
    payload = {"trades": {"ZZZ240621C00100000": [{"t": "2024-06-03T14:00:00Z", "p": 1.2, "s": 3, "x": "C"}]},
               "quotes": {"ZZZ240621C00100000": [{"t": "2024-06-03T13:59:59Z", "bp": 1.1, "ap": 1.2}]}}
    session = FakeSession([payload, payload])
    # fetch calls trades then quotes; each response is one page.
    session.pages = [
        {"trades": payload["trades"], "next_page_token": None},
        {"quotes": payload["quotes"], "next_page_token": None},
    ]
    result = fetch_option_tape(["ZZZ240621C00100000"], "2024-06-03", "2024-06-04", session=session)
    assert result["ok"] is True
    assert result["trades"]["symbol"].iloc[0] == "ZZZ240621C00100000"
    assert result["trades"]["asset_class"].iloc[0] == "option"
    assert result["quotes"]["ask"].iloc[0] == 1.2
    assert result["used_chain_snapshot"] is False
    empty_quotes = FakeSession([
        {"trades": payload["trades"]},
        {"quotes": {}},
    ])
    missing = fetch_option_tape(["ZZZ240621C00100000"], "2024-06-03", session=empty_quotes)
    assert missing["ok"] is False and missing["reason"] == "option_tape_or_quotes_missing"


def test_feed_description_does_not_claim_entitlement(monkeypatch):
    monkeypatch.setenv("APCA_REALTIME", "1")
    iex = describe_feed("iex")
    assert iex["scope"] == "iex_only_not_consolidated"
    assert iex["entitlement_verified"] is False
    assert iex["realtime_flag"] is True
    sip = describe_feed("sip", realtime_flag=False)
    assert sip["scope"] == "consolidated_including_off_exchange"
    assert sip["delay_policy"] == "default_end_minus_16_minutes"
    with pytest.raises(ValueError):
        ad.quotes("ZZZ", "2024-06-03", feed="opra")
