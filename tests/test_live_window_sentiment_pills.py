"""GB53：顶部第 2 行末尾加 CNN Fear & Greed（F&G）和 NAAIM 经理人仓位（NAAIM）小胶囊。
后端：解析、1 小时缓存、失败保留上次好数据、/data 的 market_sentiment；前端：颜色、缺数自动隐藏、没有 SPY Gamma 时不留孤立 SPY 标签。"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import live_window as lw  # noqa: E402

HTML = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")

CNN_DOC = {"fear_and_greed": {"score": 54.2857142857143, "rating": "neutral", "timestamp": "2026-12-24T23:59:55+00:00",
                              "previous_close": 48.74}}
NAAIM_HTML = """<!DOCTYPE html><html><head><title>Welcome!</title><style>.h1{font-size:2.5rem}</style></head>
<body>
    <div class="h1 text-center">76.99</div>
</body></html>"""


# ---------- 后端解析 ----------
def test_parse_fear_greed_valid():
    assert lw.parse_fear_greed(CNN_DOC) == {"score": 54.3, "rating": "neutral", "asof": "2026-12-24"}


@pytest.mark.parametrize("doc", [
    None, [], "x", {}, {"fear_and_greed": None}, {"fear_and_greed": {}},
    {"fear_and_greed": {"score": "n/a"}}, {"fear_and_greed": {"score": None}},
    {"fear_and_greed": {"score": -1}}, {"fear_and_greed": {"score": 100.5}},
    {"fear_and_greed": {"score": float("nan")}}, {"fear_and_greed": {"score": True and "bad"}},
])
def test_parse_fear_greed_malformed_or_out_of_range(doc):
    assert lw.parse_fear_greed(doc) is None


def test_parse_fear_greed_epoch_timestamp_and_missing_rating():
    got = lw.parse_fear_greed({"fear_and_greed": {"score": 20, "timestamp": 1798156795000}})
    assert got["score"] == 20.0 and got["rating"] == "" and re.fullmatch(r"\d{4}-\d{2}-\d{2}", got["asof"])


def test_parse_naaim_valid():
    assert lw.parse_naaim_html(NAAIM_HTML) == {"value": 76.99}
    assert lw.parse_naaim_html(NAAIM_HTML.encode()) == {"value": 76.99}
    assert lw.parse_naaim_html('<html><body><div>-12.5</div></body></html>') == {"value": -12.5}


@pytest.mark.parametrize("html", [
    None, "", "   ", "<html><head><title>404</title></head><body>Not found</body></html>",
    "<html><body><div>1234.5</div></body></html>",  # 超出 -200–300
    "<html><body><div>-250</div></body></html>",
    "<html><head><script>var x = 55.5;</script></head><body><p>login required</p></body></html>",  # head 里的数字不算
])
def test_parse_naaim_malformed_or_out_of_range(html):
    assert lw.parse_naaim_html(html) is None


# ---------- 缓存 / 失败保留 ----------
def _reset():
    lw._sentiment.update(fear_greed=None, naaim=None, attempt=0.0, busy=False, ok_at=0.0, error="")


def test_refresh_keeps_last_good_value_on_error():
    _reset()
    lw.refresh_market_sentiment(lambda: lw.parse_fear_greed(CNN_DOC), lambda: lw.parse_naaim_html(NAAIM_HTML))
    assert lw._sentiment["fear_greed"]["score"] == 54.3 and lw._sentiment["naaim"]["value"] == 76.99
    assert not lw._sentiment["busy"] and lw._sentiment["ok_at"] > 0

    def boom():
        raise TimeoutError("slow")
    lw._sentiment["busy"] = True
    lw.refresh_market_sentiment(boom, boom)
    assert lw._sentiment["fear_greed"]["score"] == 54.3 and lw._sentiment["naaim"]["value"] == 76.99
    assert not lw._sentiment["busy"] and "TimeoutError" in lw._sentiment["error"]

    # 一个失败、一个更新：失败的保留旧值
    lw.refresh_market_sentiment(boom, lambda: {"value": 80.0})
    assert lw._sentiment["fear_greed"]["score"] == 54.3 and lw._sentiment["naaim"]["value"] == 80.0
    # 解析不出（None）也保留旧值
    lw.refresh_market_sentiment(lambda: None, lambda: None)
    assert lw._sentiment["fear_greed"]["score"] == 54.3 and lw._sentiment["naaim"]["value"] == 80.0


def test_kick_is_non_blocking_and_respects_ttl_and_retry(monkeypatch):
    _reset()
    started = []
    gate = threading.Event()

    def slow():
        started.append(1)
        gate.wait(5)
        return {"score": 50.0, "rating": "neutral", "asof": "2026-12-24"}
    monkeypatch.setattr(lw, "fetch_fear_greed", slow)
    monkeypatch.setattr(lw, "fetch_naaim", lambda: {"value": 70.0})
    t0 = time.time()
    lw.kick_sentiment_refresh()
    assert time.time() - t0 < 1.0  # 立刻返回，不等网络
    lw.kick_sentiment_refresh()  # 正在取：不重复开线程
    time.sleep(0.05)
    assert len(started) == 1
    gate.set()
    for _ in range(100):
        if not lw._sentiment["busy"]:
            break
        time.sleep(0.02)
    assert lw._sentiment["fear_greed"]["score"] == 50.0
    lw.kick_sentiment_refresh()  # TTL 内不再取
    time.sleep(0.05)
    assert len(started) == 1
    assert lw.SENTIMENT_TTL == 3600.0 and lw.SENTIMENT_RETRY < lw.SENTIMENT_TTL and 8 <= lw.SENTIMENT_TIMEOUT <= 10


class _Offline:
    def state(self):
        return {"day": "2026-12-24", "option_day": "2026-12-24", "now": "16:00:00", "top": [], "live": False, "index": [],
                "options": [], "dark": [], "option_total": [], "dark_total": [], "errors": [], "gex_walls": {}}


def _get_data(source):
    srv = lw.server(source, 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return json.loads(op.open(f"http://127.0.0.1:{srv.server_port}/data", timeout=20).read().decode("utf-8"))
    finally:
        srv.shutdown()
        srv.server_close()


def test_data_exposes_market_sentiment_and_omits_missing(monkeypatch):
    monkeypatch.setattr(lw, "kick_market_refresh", lambda: None)
    monkeypatch.setattr(lw, "kick_sentiment_refresh", lambda: None)
    _reset()
    lw._sentiment["fear_greed"] = {"score": 54.3, "rating": "neutral", "asof": "2026-12-24"}
    lw._sentiment["naaim"] = {"value": 76.99}
    assert _get_data(_Offline())["market_sentiment"] == {
        "fear_greed": {"score": 54.3, "rating": "neutral", "asof": "2026-12-24"}, "naaim": {"value": 76.99}}
    lw._sentiment["naaim"] = None
    assert _get_data(_Offline())["market_sentiment"] == {"fear_greed": {"score": 54.3, "rating": "neutral", "asof": "2026-12-24"}}
    _reset()
    assert _get_data(_Offline())["market_sentiment"] == {}


def test_data_sentiment_failure_never_breaks_data(monkeypatch):
    monkeypatch.setattr(lw, "kick_market_refresh", lambda: None)

    def boom():
        raise RuntimeError("x")
    monkeypatch.setattr(lw, "kick_sentiment_refresh", boom)
    data = _get_data(_Offline())
    assert data["market_sentiment"] == {} and "market_bar" in data


def test_demo_sentiment_payload():
    ms = _get_data(lw.Demo())["market_sentiment"]
    assert 0 <= ms["fear_greed"]["score"] <= 100 and isinstance(ms["naaim"]["value"], float)


# ---------- 前端 ----------
def _script() -> str:
    blocks = re.findall(r"<script>(.*?)</script>", HTML, re.S)
    assert len(blocks) == 1
    return blocks[0]


def _market_js() -> str:
    src = _script()
    return src[src.index("// ---------- 顶部大盘条"):src.index("function beep(){")]


HARNESS = r"""
class E{constructor(tag){this.tag=tag;this.className='';this.children=[];this.dataset={};this.style={};this.hidden=false;this._t='';this.title=''}
 set textContent(v){this._t=String(v);this.children=[]} get textContent(){return this._t+this.children.map(c=>c.textContent).join('')}
 append(...xs){for(const x of xs){if(x.tag==='#frag')this.children.push(...x.children);else this.children.push(x)}} replaceChildren(...xs){this.children=[];this.append(...xs)}
 get classList(){const s=this;return{add(c){s.className=(s.className+' '+c).trim()}}}}
function el(tag,cls,txt){const e=new E(tag);e.className=cls||'';if(txt!=null)e._t=String(txt);return e}
const nodes={mkt:new E('div'),mktpills:new E('div'),mktgex:new E('div')};
const $=id=>{if(!nodes[id])throw new Error('unexpected id '+id);return nodes[id]};
global.document={createDocumentFragment(){return new E('#frag')}};
function tkLink(t){const b=el('button','tklink',String(t||''));b.dataset.ov=String(t||'');return b}
__JS__
const input=JSON.parse(require('fs').readFileSync(0,'utf8'));
drawMarket(input);
function dump(e){return {tag:e.tag,cls:e.className,text:e._t,title:e.title,children:e.children.map(dump)}}
console.log(JSON.stringify({mkt:nodes.mkt.hidden,pillsHidden:nodes.mktpills.hidden,gexHidden:nodes.mktgex.hidden,
 gexTitle:nodes.mktgex.title,gex:nodes.mktgex.children.map(dump)}));
"""


def _render(state: dict) -> dict:
    if not shutil.which("node"):
        pytest.skip("node not installed")
    p = subprocess.run(["node", "-e", HARNESS.replace("__JS__", _market_js())], input=json.dumps(state),
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


def _texts(nodes):
    return [n["text"] + "".join(_texts(n["children"])) for n in nodes]


BAR = [{"symbol": s, "price": p, "change_pct": 0.1} for s, p in (("SPY", 598.4), ("QQQ", 521.15), ("IWM", 226.35), ("VIX", 18.4))]
WALLS = {"SPY": {"call_wall": 600.0, "put_wall": 585.0, "gamma_flip": 590.0, "spot": 598.4, "as_of": "2026-12-24"}}
SENT = {"fear_greed": {"score": 54.3, "rating": "neutral", "asof": "2026-12-24"}, "naaim": {"value": 76.99}}


def test_both_pills_after_spy_gamma_walls():
    res = _render({"market_bar": BAR, "gex_walls": WALLS, "market_sentiment": SENT})
    assert res["gexHidden"] is False
    assert _texts(res["gex"]) == ["SPY", "Call Wall600.00", "Put Wall585.00", "Gamma Flip590.00", "+Gamma", "F&G 54", "NAAIM 77"]
    fg, na = res["gex"][-2], res["gex"][-1]
    assert fg["cls"] == "sn neu" and na["cls"] == "sn neu"
    assert "neutral" in fg["title"] and "2026-12-24" in fg["title"] and "NAAIM" in na["title"]


def test_only_sentiment_pills_without_spy_walls_no_orphan_label():
    res = _render({"market_bar": BAR, "gex_walls": {}, "market_sentiment": SENT})
    assert res["mkt"] is False and res["gexHidden"] is False
    assert _texts(res["gex"]) == ["F&G 54", "NAAIM 77"]
    assert all(n["cls"] != "tklink" for n in res["gex"])
    # 没有行情、没有 Gamma，只有情绪：整条仍显示
    res = _render({"market_bar": [], "gex_walls": {}, "market_sentiment": {"naaim": {"value": 76.99}}})
    assert res["mkt"] is False and res["pillsHidden"] is True and _texts(res["gex"]) == ["NAAIM 77"]


def test_partial_missing_pills():
    res = _render({"market_bar": BAR, "gex_walls": WALLS, "market_sentiment": {"fear_greed": SENT["fear_greed"]}})
    assert _texts(res["gex"])[-1] == "F&G 54" and not any("NAAIM" in t for t in _texts(res["gex"]))
    res = _render({"market_bar": BAR, "gex_walls": WALLS, "market_sentiment": {"naaim": SENT["naaim"]}})
    assert _texts(res["gex"])[-1] == "NAAIM 77" and not any("F&G" in t for t in _texts(res["gex"]))
    res = _render({"market_bar": BAR, "gex_walls": WALLS,
                   "market_sentiment": {"fear_greed": {"score": None}, "naaim": {"value": None}}})
    assert _texts(res["gex"]) == ["SPY", "Call Wall600.00", "Put Wall585.00", "Gamma Flip590.00", "+Gamma"]
    assert "—" not in json.dumps(res, ensure_ascii=False)


def test_row2_hidden_when_walls_and_sentiment_all_missing():
    for sent in (None, {}, {"fear_greed": None, "naaim": None}):
        state = {"market_bar": BAR, "gex_walls": {}}
        if sent is not None:
            state["market_sentiment"] = sent
        res = _render(state)
        assert res["gexHidden"] is True and res["gex"] == [] and res["mkt"] is False
    res = _render({"market_bar": [], "gex_walls": {}, "market_sentiment": {}})
    assert res["mkt"] is True


@pytest.mark.parametrize("score,tone", [(10, "xf"), (24.9, "xf"), (25, "fear"), (44.9, "fear"), (45, "neu"), (55, "neu"),
                                        (56, "greed"), (74.9, "greed"), (75, "xg"), (95, "xg")])
def test_fear_greed_color_bands(score, tone):
    res = _render({"market_bar": BAR, "gex_walls": {}, "market_sentiment": {"fear_greed": {"score": score, "rating": "x"}}})
    assert res["gex"][0]["cls"] == "sn " + tone


@pytest.mark.parametrize("value,tone,text", [(95, "crowd", "NAAIM 95"), (90, "crowd", "NAAIM 90"), (76.99, "neu", "NAAIM 77"),
                                             (40, "light", "NAAIM 40"), (12.2, "light", "NAAIM 12")])
def test_naaim_color_bands(value, tone, text):
    res = _render({"market_bar": BAR, "gex_walls": {}, "market_sentiment": {"naaim": {"value": value}}})
    assert res["gex"][0]["cls"] == "sn " + tone and res["gex"][0]["text"] == text


def test_sentiment_css_compact_and_mobile_wraps():
    assert "#mktgex .sn{" in HTML
    mobile = HTML[HTML.index("@media(max-width:640px){#mkt{"):]
    assert "flex-wrap:wrap" in mobile[:500]
    assert "'—'" not in _market_js()


def test_inline_script_passes_node_check(tmp_path):
    if not shutil.which("node"):
        pytest.skip("node not installed")
    p = tmp_path / "live_window.js"
    p.write_text(_script(), encoding="utf-8")
    subprocess.run(["node", "--check", str(p)], check=True, capture_output=True)
