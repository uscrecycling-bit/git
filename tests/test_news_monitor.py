import importlib.util
from pathlib import Path

import pandas as pd
import pytest

s = importlib.util.spec_from_file_location("nm", Path(__file__).resolve().parents[1] / "scripts" / "news_monitor.py")
nm = importlib.util.module_from_spec(s)
s.loader.exec_module(nm)


def item(h, sym=("AMD",), i=1):
    return {"id": i, "created_at": "2026-12-22T13:00:00Z", "headline": h, "symbols": list(sym), "url": "https://x"}


@pytest.mark.parametrize("h,k", [
    ("AMD To Acquire AI Startup For $2 Billion", "并购 / 投资"), ("AMD Reports Third Quarter 2026 Results", "业绩 / 指引"), ("AMD CFO Jean Hu To Step Down", "高管变动"),
    ("AMD Announces $10B Share Repurchase Program", "融资 / 回购 / 分红"), ("AMD, Meta Sign Multi-Year Supply Agreement", "订单 / 合作"), ("FTC Opens Antitrust Probe Into AMD", "监管 / 诉讼"), ("AMD Unveils Next-Generation MI500 GPU", "新产品 / 技术")])
def test_big_news_is_classified(h, k):
    assert nm.pick([item(h)])[0]["类别"] == k


@pytest.mark.parametrize("h", ["Why AMD Shares Are Falling Today", "Morgan Stanley Raises AMD Price Target To $600", "AMD Unusual Options Activity", "10 Stocks To Watch Including AMD", "If You Invested $1000 In AMD", "Is AMD Stock A Buy?", "AMD Shares Rise 2%"])
def test_ordinary_articles_are_dropped(h):
    assert nm.pick([item(h)]) == []


def test_headline_must_be_about_the_company_and_not_a_roundup():
    assert nm.pick([item("Intel To Acquire Startup", ("AMD", "INTC"))]) == []
    assert nm.pick([item("AMD To Acquire Startup", ("AMD", "NVDA", "INTC", "QCOM", "MU"))]) == []


def test_sec_items_are_explained_and_other_forms_ignored():
    p = {"filings": {"recent": {"form": ["8-K", "4", "10-Q"], "accessionNumber": ["1-1", "1-2", "1-3"], "acceptanceDateTime": ["2026-12-22T21:05:00.000Z"] * 3, "items": ["5.02,9.01", "", ""], "primaryDocument": ["a.htm", "b.xml", "c.htm"]}}}
    r = nm.filings(2488, "AMD", p)
    assert [x["标题"] for x in r] == ["高管或董事变动", "季报"] and r[0]["链接"].endswith("/2488/11/a.htm") and r[0]["时间"].hour == 16


def test_halts_only_for_watched_names():
    x = b"""<rss xmlns:ndaq="http://n"><channel><item><title>TSLA</title><ndaq:IssueSymbol>TSLA</ndaq:IssueSymbol><ndaq:HaltDate>12/22/2026</ndaq:HaltDate><ndaq:HaltTime>10:01:02</ndaq:HaltTime><ndaq:ReasonCode>T1</ndaq:ReasonCode></item>
    <item><title>ZZZ</title><ndaq:IssueSymbol>ZZZ</ndaq:IssueSymbol></item></channel></rss>"""
    e = nm.feed_events("halt", nm.rss(x))
    assert len(e) == 1 and "T1" in e[0]["标题"]


def test_existing_filings_are_registered_not_sent_on_start(monkeypatch):
    now = pd.Timestamp.now(tz=nm.NY)
    old = {"id": "a", "时间": now, "代码": "AMD", "类别": "SEC 8-K", "标题": "x", "链接": "u", "来源": "SEC"}
    monkeypatch.setattr(nm.se, "_get", lambda u: b'{"0":{"ticker":"AMD","cik_str":2488}}' if "tickers" in u else b"{}")
    monkeypatch.setattr(nm, "filings", lambda *a: [old])
    monkeypatch.setattr(nm, "alpaca", lambda *a: [])
    monkeypatch.setattr(nm, "feed", lambda k: [])
    monkeypatch.setattr(nm, "DIGESTS", {})
    out = []
    monkeypatch.setattr(nm, "send", lambda m: out.append(m) or True)
    assert nm.main(["--send"]) == 0 and out == []


def test_one_dead_source_does_not_stop_the_rest(monkeypatch):
    def boom(*a):
        raise OSError
    monkeypatch.setattr(nm.se, "_get", boom)
    monkeypatch.setattr(nm, "feed", boom)
    monkeypatch.setattr(nm, "DIGESTS", {})
    monkeypatch.setattr(nm, "alpaca", lambda *a: nm.pick([item("AMD To Acquire AI Startup")]))
    out = []
    monkeypatch.setattr(nm, "send", lambda m: out.append(m) or True)
    assert nm.main(["--send"]) == 0 and len(out) == 1 and "AMD" in out[0]


def test_alpaca_reads_every_page(monkeypatch):
    """ad.news 逐页返回列表；从网络层模拟，两页都要读到。"""
    pages = {None: {"news": [item("AMD To Acquire AI Startup", i=1)], "next_page_token": "p2"}, "p2": {"news": [item("AMD CFO To Step Down", i=2)], "next_page_token": None}}
    monkeypatch.setattr(nm.ad, "_get", lambda url, params, session=None: pages[params.get("page_token")])
    now = pd.Timestamp.now(tz=nm.NY)
    assert [e["id"] for e in nm.alpaca(now, now)] == ["n1", "n2"]
    monkeypatch.setattr(nm, "feed", lambda k: [{"title": "CNBC title", "link": "https://c"}])
    msg = nm.digest("早报", 16)
    assert "AI Startup" in msg and "CNBC title" in msg
