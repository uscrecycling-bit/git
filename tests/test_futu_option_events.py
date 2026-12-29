import ast
import json
import threading
import urllib.request
from datetime import datetime
from pathlib import Path

import pytest

from quant_lab import futu_option_events as fe

NOW = datetime(2026, 12, 29, 13, 30, tzinfo=fe.NY).timestamp()


def ev(ts=NOW - 900, **kw):
    base = dict(option_code="US.QQQ270115P677000", owner_code="US.QQQ", fill_timestamp=ts, ticker_type="BUY", price=9.55,
                volume=3000, turnover=2865000.0, option_type="PUT", strike_price=677.0, strike_time="2027-01-15",
                bid_price=9.51, ask_price=9.55, total_open_interest=671, sentiment="BEARISH",
                order_type_list=["SWEEP"], strategy_type="SINGLE_LEG")
    return base | kw


class Fake:
    pages = {}
    calls = []

    def __init__(self, host, port):
        self.closed = False

    def page(self, codes, index, page):
        self.calls.append((tuple(codes), index, page))
        got = self.pages.get((index, page), ([], ""))
        if isinstance(got, Exception):
            raise got
        return got

    def close(self):
        self.closed = True


@pytest.fixture
def feed():
    Fake.pages, Fake.calls = {}, []
    return fe.FutuOptionFeed(lambda: ["QQQ", "SPX"], client=Fake, probe=lambda h, p: True, clock=lambda: NOW)


@pytest.mark.parametrize("side,kind,leg,want", [
    ("BUY", "CALL", "SINGLE_LEG", "BULL"), ("SELL", "PUT", "SINGLE_LEG", "BULL"),
    ("BUY", "PUT", "SINGLE_LEG", "BEAR"), ("SELL", "CALL", "SINGLE_LEG", "BEAR"),
    ("NEUTRAL", "CALL", "SINGLE_LEG", "?"), ("BUY", "CALL", "MULTI_LEG", "?"),
    ("BUY", "CALL", "N/A", "?"), ("N/A", "CALL", "SINGLE_LEG", "?"), ("BUY", "N/A", "SINGLE_LEG", "?")])
def test_direction_only_for_clear_single_leg(side, kind, leg, want):
    assert fe.direction(side, kind, leg) == want


def test_conflicting_sentiment_is_unknown_and_missing_fields_stay_empty():
    assert fe.normalize(ev())["direction"] == "BEAR"
    assert fe.normalize(ev(sentiment="BULLISH"))["direction"] == "?"
    r = fe.normalize(ev(bid_price="N/A", ask_price=float("nan"), order_type_list="N/A"))
    assert r["bid"] is None and r["ask"] is None and r["tags"] == []
    json.dumps(r, allow_nan=False)
    assert fe.normalize(ev(price="N/A")) is None


def test_poll_pages_today_only_and_keeps_true_repeats(feed):
    Fake.pages = {(False, ""): ([ev(), ev()], "p2"), (False, "p2"): ([ev(NOW - 5000), ev(NOW - 86400)], "p3"),
                  (True, ""): ([ev(owner_code="US..SPX", strategy_type="MULTI_LEG")], "")}
    assert feed.poll()
    got = feed.payload()
    assert got["n"] == 4 and got["state"] == "ok" and got["delayed"] and got["weight"] == 0.0
    assert Fake.calls == [(("US.QQQ",), False, ""), (("US.QQQ",), False, "p2"), (("US..SPX",), True, "")]
    by = {s["symbol"]: s for s in got["summary"]}
    assert by["QQQ"]["bear_n"] == 3 and by["SPX"]["multi_n"] == 1 and by["SPX"]["bear_n"] == 0
    feed.poll()
    assert feed.payload()["n"] == 4  # 再取一次不会翻倍


def test_error_keeps_rows_shows_reason_and_reconnects(feed):
    Fake.pages = {(False, ""): ([ev()], "")}
    feed.poll()
    old = feed._client
    Fake.pages = {(False, ""): RuntimeError("无权限")}
    assert not feed.poll()
    got = feed.payload()
    assert got["state"] == "error" and got["detail"] == "无权限" and got["n"] == 1 and old.closed
    Fake.pages = {(False, ""): ([ev()], "")}
    assert feed.poll() and feed.payload()["state"] == "ok"


def test_opend_down_and_missing_package_are_explained():
    f = fe.FutuOptionFeed(lambda: ["QQQ"], client=Fake, probe=lambda h, p: False, clock=lambda: NOW)
    assert not f.poll() and "OpenD" in f.payload()["message"]

    def missing(host, port):
        raise ModuleNotFoundError("futu")
    f = fe.FutuOptionFeed(lambda: ["QQQ"], client=missing, probe=lambda h, p: True, clock=lambda: NOW)
    assert not f.poll() and f.payload()["state"] == "not_installed"


def test_yesterday_is_not_shown_as_today(feed):
    Fake.pages = {(False, ""): ([ev()], "")}
    feed.poll()
    feed._clock = lambda: NOW + 86400
    assert feed.payload()["n"] == 0


def test_module_is_quote_only_and_never_writes():
    text = Path(fe.__file__).read_text(encoding="utf-8")
    names = {n.attr for n in ast.walk(ast.parse(text)) if isinstance(n, ast.Attribute)}
    assert not names & {"place_order", "unlock_trade", "OpenSecTradeContext", "write_text", "write_bytes"}
    assert "open(" not in text.replace("port_open(", "") and fe.PRODUCTION_WEIGHT == 0.0


def test_viewer_serves_endpoint_and_tab():
    from scripts import live_window as lw
    s = lw.server(lw.Demo(), 0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{s.server_port}/api/futu_options", timeout=5) as r:
            got = json.loads(r.read())
    finally:
        s.shutdown()
        s.server_close()
    assert got["state"] == "off" and got["rows"] == []
    html = (Path(lw.ROOT) / "scripts" / "live_window.html").read_text(encoding="utf-8")
    assert html.count('data-t="f"') == 2 and 'id="sfutu"' in html
