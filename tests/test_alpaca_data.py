import pandas as pd
import pytest

from quant_lab import alpaca_data as ad


class FakeResp:
    def __init__(self, js, code=200):
        self._js, self.status_code = js, code

    def json(self):
        return self._js

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class FakeSession:
    def __init__(self, pages):
        self.pages, self.calls = list(pages), []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append(dict(params))
        return FakeResp(self.pages.pop(0))


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("APCA_API_KEY_ID", "x")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "y")


def test_has_keys(monkeypatch):
    assert ad.has_keys()
    monkeypatch.delenv("APCA_API_KEY_ID")
    assert not ad.has_keys()


def test_bars_pagination():
    b = lambda t, c: {"t": t, "o": c, "h": c + 1, "l": c - 1, "c": c, "v": 100, "vw": c, "n": 5}
    s = FakeSession([
        {"bars": {"AAPL": [b("2024-01-02T05:00:00Z", 10)]}, "next_page_token": "p2"},
        {"bars": {"AAPL": [b("2024-01-03T05:00:00Z", 11)]}, "next_page_token": None},
    ])
    d = ad.bars("AAPL", "2024-01-01", "2024-01-05", session=s)["AAPL"]
    assert list(d["Close"]) == [10, 11]
    assert s.calls[1]["page_token"] == "p2" and s.calls[0]["feed"] == "sip"


def _trades():
    idx = pd.date_range("2024-01-02 10:00", periods=6, freq="1s", tz=ad.NY)
    return pd.DataFrame({"price": [100, 101, 101, 100.5, 102, 102],
                         "size": [100, 3000, 100, 20000, 100, 50],
                         "exchange": ["Q", "N", "Q", "D", "Q", "Q"],
                         "conditions": [[], [], [], [], [], ["W"]]}, index=idx)


def test_classify_and_flow():
    t = ad.classify(_trades())
    assert len(t) == 6  # 特殊条件码成交保留在成交额中，但不参与方向分类
    assert list(t["side"]) == [0, 1, 1, -1, 1, 0]
    assert t.iloc[-1]["direction_eligible"] == False
    f = ad.flow_summary(t, big_dollars=200_000, block_shares=10_000)
    assert f["大单净流入"] == pytest.approx(101 * 3000)
    assert f["场外大宗额"] == pytest.approx(100.5 * 20000)
    assert f["主动净流入"] == pytest.approx(101 * 3000 + 101 * 100 + 102 * 100)
    assert f["成交额"] == pytest.approx((t["price"] * t["size"]).sum())
    assert ad.excluded_condition_turnover(t)["W"] == pytest.approx(102 * 50)


def test_closing_auction_is_counted_but_has_unknown_direction():
    close = pd.Timestamp("2024-01-02 16:00", tz=ad.NY)
    tr = pd.DataFrame({"price": [100, 101], "size": [100, 500], "exchange": ["Q", "Q"],
                       "conditions": [[], []]}, index=[close - pd.Timedelta(seconds=1), close])
    classified = ad.classify(tr, bounds=(close.normalize() + pd.Timedelta(hours=9, minutes=30), close))
    assert classified["dollars"].sum() == pytest.approx(60_500)
    assert classified["side"].tolist() == [0, 0]
    assert classified["closing_auction"].tolist() == [False, True]
    summary = ad.flow_summary(classified)
    assert summary["收盘竞价额"] == pytest.approx(50_500)


def test_big_print_levels():
    t = ad.classify(_trades())
    lv = ad.big_print_levels(t, min_dollars=200_000)
    assert len(lv) == 2 and lv["dollars"].iloc[0] == pytest.approx(100.5 * 20000)

