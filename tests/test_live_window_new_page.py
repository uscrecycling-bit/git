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


def test_oi_missing_day_skips_weekends_and_holidays():
    f = lw.oi_missing_day
    assert f("2026-12-24", "2026-12-30 00:50") == "2026-12-28"  # 12-25 休市
    assert f("2026-12-28", "2026-12-30 00:50") == ""
    assert f("2026-12-28", "2026-12-30 16:30") == "2026-12-29"
    assert f("2026-12-24", "2026-12-28 10:00") == "" and f("2026-12-24", "2026-12-29 10:00") == ""
    assert f("2026-04-01", "2026-04-06 10:00") == "" and f("", "2026-12-30 10:00") == ""  # 4-3 耶稣受难日


def test_nyse_holidays_match_calendar_package():
    mcal = pytest.importorskip("pandas_market_calendars")
    pd = pytest.importorskip("pandas")
    days = [d.strftime("%Y-%m-%d") for d in mcal.get_calendar("NYSE").schedule("2026-01-01", "2028-12-31").index]
    for i in range(2, len(days)):
        assert lw.oi_missing_day("2000-01-01", pd.Timestamp(days[i] + " 10:00")) == days[i - 2], days[i]


WALLS = """(()=>{const w={AAA:{put_wall:100,call_wall:120},BBB:{put_wall:100,call_wall:120},CCC:{put_wall:100,call_wall:120},DDD:{put_wall:100},EEE:{}};
 S.oi_walls={walls:w};S.watchlist=Object.keys(w);S.market_bar=[['AAA',99.4],['BBB',121],['CCC',99.6]].map(([symbol,price])=>({symbol,price}));S.index=[];S.dark_total=[];S.options=[];
 const t=wallTable();return [wallNote(),[...t.querySelectorAll('tbody tr')].map(r=>[...r.children].map(c=>c.innerText||c.textContent))]})()"""


def test_phone_calendar_has_walls_and_strikes(base, monkeypatch):
    def oi(t):
        return {"ticker": t, "ok": True, "as_of": "2026-12-29", "oi_date": "2026-12-24", "spot": 700, "expiries": [
            {"exp": "2027-01-15", "put_oi": 90000, "call_oi": 40000, "put_wall": 690, "call_wall": 720, "strikes": [[690, 9000, 10], [720, 5, 8000]]}]}
    monkeypatch.setattr(lw, "oi_detail_payload", oi)
    monkeypatch.setattr(lw, "oi_missing_day", lambda d: "2026-12-28")
    spots = {"QQQ": (675, 680), "SPY": (730, 750), "IWM": (265, 270), "NVDA": (140, 145)}
    monkeypatch.setattr(lw, "oi_walls_payload", lambda symbols=None: {"scope": "", "as_of": "", "walls": {
        t: {"put_wall": a, "call_wall": b, "spot": (a + b) / 2, "as_of": ""} for t, (a, b) in spots.items()}})
    sync = pytest.importorskip("playwright.sync_api")
    with sync.sync_playwright() as p:
        try:
            b = p.chromium.launch(args=["--no-proxy-server"])
        except Exception:  # noqa: BLE001
            pytest.skip("没有浏览器")
        for w, h in ((360, 800), (430, 932), (1280, 800), (1920, 1000)):
            page = b.new_context(viewport={"width": w, "height": h}).new_page()
            errors, asked = [], []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("request", lambda r: asked.append(r.url) if "/api/oi?" in r.url else None)
            page.goto(base + "/new")
            page.wait_for_function("S&&S.options.length>0")
            page.locator("#nav button").nth(3).click()
            page.wait_for_selector(".cg .cr")
            assert "还没包含 12/28" in page.locator("#main").inner_text()
            assert page.locator(".wb").count() == (1 if w < 1000 else 0)
            assert page.locator(".cw").first.is_visible() == (w >= 1000)
            if w < 1000:
                assert asked == []  # 没点开就不请求各价位
                page.locator(".wb>summary").click()
                page.wait_for_selector(".wb .wt tbody tr", timeout=5000)
            second = page.locator(".cg>details").nth(1)
            second.locator(".in>summary").click()
            page.wait_for_selector(".cg>details:nth-child(2) .in .kr strong:text('720')")  # 不是当前个股也要画出来
            page.wait_for_timeout(3500)  # 自动重画一轮，展开的不能自己收起
            assert page.locator(".cg>details").nth(1).locator(".in[open] .kr").count() > 1
            assert w >= 1000 or page.locator(".wb[open]").count() == 1
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            assert page.evaluate("[...document.querySelectorAll('.wb>summary,.in>summary')].filter(x=>x.offsetHeight).every(x=>x.offsetHeight>=44)")
            note, rows = page.evaluate(WALLS)
            assert note == "AAA跌破 Put 墙，BBB突破 Call 墙" and len(rows) == 4
            assert "已跌破" in rows[0][1] and "已突破" in rows[1][3]
            assert "在墙边" in rows[2][1] and "已" not in "".join(rows[2]) and "已" not in "".join(rows[3]) and rows[3][3] == "—"
            assert errors == []
        b.close()
