"""新画面 /new：和旧画面并存；多空日历接口；只在有浏览器时测合并规则、宽度和颜色。"""
from __future__ import annotations

import json
import sys
import threading
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import live_window as lw  # noqa: E402

HTML = (ROOT / "scripts" / "live_window_new.html").read_text(encoding="utf-8")


@pytest.fixture
def base(monkeypatch):
    monkeypatch.setattr(lw, "kick_market_refresh", lambda: None)
    s = lw.server(lw.Demo(), 0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}"
    s.shutdown()
    s.server_close()


def read(url):
    return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url, timeout=10).read().decode()


def test_new_and_old_pages_live_side_by_side(base):
    assert read(base + "/") == read(base + "/new") == HTML  # 首页是新画面
    assert "aiframe" in read(base + "/old") and read(base + "/old") != HTML  # 旧画面随时能回去
    files = (ROOT / "windows" / "window-files.txt").read_text(encoding="utf-8").split()
    assert {"scripts/live_window_new.html", "quant_lab/alpaca_options.py", "scripts/refresh_gex_walls.py"} <= set(files)


def test_calendar_lists_only_tickers_with_data_and_no_strikes(monkeypatch):
    got = {"SPY": {"ticker": "SPY", "ok": True, "as_of": "2026-12-29", "oi_date": "2026-12-24", "spot": 700,
                   "expiries": [{"exp": "2027-01-15", "put_oi": 9, "call_oi": 4, "put_wall": 1, "call_wall": 2, "strikes": [[1, 2, 3]]}]}}
    monkeypatch.setattr(lw, "oi_detail_payload", lambda t: got.get(t, {"ticker": t, "ok": False, "expiries": []}))
    out = lw.oi_calendar_payload(["SPY", "QQQ"])
    assert [t["ticker"] for t in out["tickers"]] == ["SPY"] and out["tickers"][0]["oi_date"] == "2026-12-24"
    assert "strikes" not in json.dumps(out)


def test_page_text_rules():
    assert "100万" not in HTML and "innerHTML" not in HTML and "Pivot" not in HTML and "['big','异常']" in HTML
    assert HTML.index("['m','更多']") < HTML.index("['a','AI']") and "'/bot/'" in HTML


RULES = """(()=>{const m=6e10,mk=(id,min,usd,d='bull',key='AAA270115C00100000',legs=1)=>({id,ns:min*m,time:'10:'+String(min).padStart(2,'0')+':00',ticker:'AAA',money:usd,multi:legs>1,
 flow:{badge:{bull:'BULL',bear:'BEAR',unk:'?'}[d]},legs:Array(legs).fill({symbol:key,exp:'2027-01-15',strike:100,right:'C',size:10,price:1,bid:.9,ask:1})});
 const g=rows=>{const v=rows.map(r=>view(r,''));return [pickOrders(v,'m1').map(x=>[x.usd,x.grp||0]),sides(v),pickOrders(v,'all').length]};
 return {near:g([mk(1,0,67e4),mk(2,13,75e4)]),far:g([mk(1,0,67e4),mk(2,16,75e4)]),mixed:g([mk(1,0,67e4),mk(2,5,75e4,'bear')]),unk:g([mk(1,0,67e4,'unk'),mk(2,5,75e4,'unk')]),
 odd:pickOrders([mk(1,0,49e5),mk(2,20,5e6),mk(3,40,9e6)].map(r=>view(r,'')),'big').map(x=>x.usd),
 big:g([mk(1,0,2e6),mk(2,5,75e4)]),combo:g([mk(1,0,5e6,'bull','x',2)])}})()"""


def test_grouping_width_and_no_page_errors(base):
    sync = pytest.importorskip("playwright.sync_api")
    with sync.sync_playwright() as p:
        try:
            b = p.chromium.launch(args=["--no-proxy-server"])
        except Exception:  # noqa: BLE001
            pytest.skip("没有浏览器")
        for w, h in ((390, 844), (1440, 900)):
            page = b.new_context(viewport={"width": w, "height": h}).new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(base + "/new")
            page.wait_for_function("S&&S.options.length>0")
            for i in range(6):
                page.locator("#nav button").nth(i).click()
                page.wait_for_timeout(150)
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            page.locator("#nav button").nth(1).click()
            page.wait_for_function("K.api&&K.key")
            assert page.locator(".kc canvas").count() > 0 and "今天的大单" not in page.locator("#main").inner_text()
            page.locator("#nav button").nth(2).click()
            assert page.locator(".rr").count() == page.evaluate("S.flow.top_inflow.length+S.flow.top_outflow.length+Math.min(5,S.dark_total.filter(b=>b.bull>b.bear).length)+Math.min(5,S.dark_total.filter(b=>b.bull<b.bear).length)")
            page.locator("#nav button").nth(0).click()
            shown = page.evaluate("[...document.querySelectorAll('.o .nm b')].map(x=>x.textContent.split(' ')[0])")
            assert shown and "SPX" not in shown and page.evaluate("orders().some(v=>v.tk==='SPX')")  # 和旧画面一致
            if w == 390:
                assert page.evaluate("Math.min(...[...document.querySelectorAll('#nav button')].map(b=>b.offsetHeight))") >= 44
                got = page.evaluate(RULES)
                assert got["near"] == [[[1420000, 1]], [1420000, 0], 2]  # 13 分钟：合成一行；多空合计只算一遍
                assert got["far"][0] == [] and got["mixed"][0] == [] and got["unk"][0] == []
                assert got["odd"] == [9000000, 5000000]  # “异常”= 500 万以上
                assert got["big"][0] == [[2000000, 0]] and got["combo"][1] == [0, 0]
            assert page.evaluate("(()=>{K.day.X={20:90,200:95};return [oneLine('X',100,{call_wall:110,put_wall:98}),oneLine('X',80,{}),oneLine('X',92,{})]})()") == [
                "趋势偏好，站在 20 日线和 200 日线上面。离压力 10.0%，离支撑 2.0%。", "趋势偏弱，在 20 日线和 200 日线下面。", "趋势不明，在 20 日线和 200 日线中间。"]
            assert errors == []
        b.close()
