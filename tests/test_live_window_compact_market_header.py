"""GB52：顶部大盘条改成两行紧凑卡——第 1 行 SPY / QQQ / IWM / VIX，第 2 行 SPY Call Wall / Put Wall / Gamma Flip；
大盘均线行移除；缺数据自动隐藏，不显示占位符。"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")


def _script() -> str:
    blocks = re.findall(r"<script>(.*?)<\/script>", HTML, re.S)
    assert len(blocks) == 1
    return blocks[0]


def _fn(name: str) -> str:
    src = _script()
    i = src.index("function " + name + "(")
    depth, j = 0, src.index("{", i)
    for k in range(j, len(src)):
        if src[k] == "{":
            depth += 1
        elif src[k] == "}":
            depth -= 1
            if depth == 0:
                return src[i:k + 1]
    raise AssertionError(name)


def _market_js() -> str:
    src = _script()
    a = src.index("// ---------- 顶部大盘条")
    b = src.index("function beep(){")
    return src[a:b]


def test_market_sma_row_removed_but_backend_sma_kept():
    assert "大盘均线" not in HTML
    for gone in ('id="mktsma"', "drawMarketSma", "#mktsma", 'id="mktd"', "$('mktd')", "mktOpen", "看大单"):
        assert gone not in HTML, gone
    assert 'id="mktgex"' in HTML
    py = (ROOT / "scripts" / "live_window.py").read_text(encoding="utf-8")
    assert "def attach_smas" in py and "daily_smas" in py  # 后端 SMA 保留（透视卡 / 期权墙仍用）
    assert "smaNodes(w,w.spot)" in HTML


def test_market_header_markup_and_mobile_four_columns():
    assert HTML.index("</header>") < HTML.index('id="mkt"') < HTML.index('id="mktpills"') < HTML.index('id="mktgex"') < HTML.index('id="tabs"')
    css = HTML[HTML.index("#mktpills{"):]
    assert css.startswith("#mktpills{display:grid;grid-template-columns:repeat(4,minmax(0,1fr))")
    mobile = HTML[HTML.index("@media(max-width:640px){#mkt{"):]
    assert "#mktpills{grid-template-columns:repeat(4,minmax(0,1fr))" in mobile[:400]
    js = _market_js()
    for label in ("'Call Wall'", "'Put Wall'", "'Gamma Flip'", "'+Gamma'", "'-Gamma'"):
        assert label in js, label
    assert "正Gamma" not in js and "负Gamma" not in js
    assert "'—'" not in js and "暂无" not in js
    assert "b.dataset.ov=r.symbol" in js  # SPY / QQQ / IWM 点开透视卡
    assert "closest('[data-ov]')" in _script()


def test_inline_script_passes_node_check(tmp_path):
    if not shutil.which("node"):
        pytest.skip("node not installed")
    p = tmp_path / "live_window.js"
    p.write_text(_script(), encoding="utf-8")
    subprocess.run(["node", "--check", str(p)], check=True, capture_output=True)


HARNESS = r"""
class E{constructor(tag){this.tag=tag;this.className='';this.children=[];this.dataset={};this.style={};this.hidden=false;this._t='';this.attrs={};this.title=''}
 set textContent(v){this._t=String(v);this.children=[]} get textContent(){return this._t+this.children.map(c=>c.textContent).join('')}
 append(...xs){for(const x of xs){if(x.tag==='#frag')this.children.push(...x.children);else this.children.push(x)}} replaceChildren(...xs){this.children=[];this.append(...xs)}
 setAttribute(k,v){this.attrs[k]=v}
 get classList(){const s=this;return{add(c){s.className=(s.className+' '+c).trim()}}}}
function el(tag,cls,txt){const e=new E(tag);e.className=cls||'';if(txt!=null)e._t=String(txt);return e}
const nodes={mkt:new E('div'),mktpills:new E('div'),mktgex:new E('div')};
const $=id=>{if(!nodes[id])throw new Error('unexpected id '+id);return nodes[id]};
global.document={createDocumentFragment(){return new E('#frag')}};
function tkLink(t){const b=el('button','tklink',String(t||''));b.dataset.ov=String(t||'');return b}
__JS__
const input=JSON.parse(require('fs').readFileSync(0,'utf8'));
drawMarket(input);
function dump(e){return {tag:e.tag,cls:e.className,text:e._t,s:e.dataset.s,ov:e.dataset.ov===undefined?null:e.dataset.ov,title:e.title,children:e.children.map(dump)}}
console.log(JSON.stringify({mkt:nodes.mkt.hidden,pillsHidden:nodes.mktpills.hidden,gexHidden:nodes.mktgex.hidden,
 pills:nodes.mktpills.children.map(dump),gex:nodes.mktgex.children.map(dump)}));
"""


def _render(state: dict) -> dict:
    if not shutil.which("node"):
        pytest.skip("node not installed")
    js = HARNESS.replace("__JS__", _market_js() + "\n" + _fn("tkLink") if "function tkLink" not in _market_js() else _market_js())
    # harness defines tkLink itself; drop the duplicate if the page function got included
    p = subprocess.run(["node", "-e", js], input=json.dumps(state), capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


def _bar(sym, price, chg, **kw):
    return {"symbol": sym, "price": price, "change_pct": chg, **kw}


FULL_BAR = [_bar("SPY", 598.40, 0.42), _bar("QQQ", 521.15, -0.68), _bar("IWM", 226.35, 0.35), _bar("VIX", 21.4, 6.85)]
FULL_WALLS = {"SPY": {"call_wall": 600.0, "put_wall": 585.0, "gamma_flip": 590.0, "spot": 598.4, "as_of": "2026-12-24"}}


def _texts(nodes):
    return [n["text"] + "".join(_texts(n["children"])) for n in nodes]


def test_two_rows_render_with_colors_links_and_regime():
    res = _render({"market_bar": FULL_BAR, "gex_walls": FULL_WALLS})
    assert res["mkt"] is False and res["pillsHidden"] is False and res["gexHidden"] is False
    pills = res["pills"]
    assert [p["s"] for p in pills] == ["SPY", "QQQ", "IWM", "VIX"]
    assert [p["tag"] for p in pills] == ["button", "button", "button", "div"]
    assert [p["ov"] for p in pills] == ["SPY", "QQQ", "IWM", None]
    assert _texts(pills) == ["SPY598.40+0.42%", "QQQ521.15-0.68%", "IWM226.35+0.35%", "VIX21.40+6.85%"]
    assert "up" in pills[0]["children"][2]["cls"] and "down" in pills[1]["children"][2]["cls"]
    assert "vixhi" in pills[3]["cls"]
    gex = res["gex"]
    assert gex[0]["cls"] == "tklink" and gex[0]["ov"] == "SPY"
    assert _texts(gex) == ["SPY", "Call Wall600.00", "Put Wall585.00", "Gamma Flip590.00", "+Gamma"]
    assert "up" in gex[1]["children"][1]["cls"] and "down" in gex[2]["children"][1]["cls"]
    assert gex[4]["cls"] == "rg pos"


def test_negative_gamma_when_spot_below_flip():
    walls = {"SPY": dict(FULL_WALLS["SPY"], gamma_flip=605.0)}
    res = _render({"market_bar": FULL_BAR, "gex_walls": walls})
    pill = res["gex"][-1]
    assert pill["text"] == "-Gamma" and pill["cls"] == "rg neg"


def test_missing_metrics_and_vix_auto_hide():
    bar = [r for r in FULL_BAR if r["symbol"] != "VIX"] + [_bar("VIX", None, None)]
    walls = {"SPY": {"call_wall": 600.0, "put_wall": None, "gamma_flip": None}}
    res = _render({"market_bar": bar, "gex_walls": walls})
    assert [p["s"] for p in res["pills"]] == ["SPY", "QQQ", "IWM"]  # VIX 取不到：自动隐藏
    assert res["gexHidden"] is False
    assert _texts(res["gex"]) == ["SPY", "Call Wall600.00"]  # 缺的 Put Wall / Gamma Flip 不显示，也没有 regime
    assert "—" not in json.dumps(res, ensure_ascii=False)


def test_regime_pill_hidden_without_spot():
    bar = [r for r in FULL_BAR if r["symbol"] != "SPY"]
    res = _render({"market_bar": bar, "gex_walls": {"SPY": {"gamma_flip": 590.0}}})
    assert _texts(res["gex"]) == ["SPY", "Gamma Flip590.00"]


def test_row2_hidden_when_spy_walls_unavailable_and_all_hidden_when_nothing():
    res = _render({"market_bar": FULL_BAR, "gex_walls": {}})
    assert res["mkt"] is False and res["gexHidden"] is True and res["gex"] == []
    res = _render({"market_bar": FULL_BAR, "gex_walls": {"SPY": {"call_wall": None, "put_wall": None, "gamma_flip": None}}})
    assert res["gexHidden"] is True
    empty = [_bar(s, None, None) for s in ("SPY", "QQQ", "IWM", "VIX")]
    res = _render({"market_bar": empty, "gex_walls": {}})
    assert res["mkt"] is True
    # 没有行情但有 SPY Gamma：仍显示第 2 行
    res = _render({"market_bar": empty, "gex_walls": FULL_WALLS})
    assert res["mkt"] is False and res["pillsHidden"] is True and res["gexHidden"] is False


def test_row2_falls_back_to_market_bar_spy_walls():
    bar = [_bar("SPY", 580.0, -0.2, call_wall=600.0, put_wall=585.0, gamma_flip=590.0)] + FULL_BAR[1:]
    res = _render({"market_bar": bar, "gex_walls": {}})
    assert _texts(res["gex"]) == ["SPY", "Call Wall600.00", "Put Wall585.00", "Gamma Flip590.00", "-Gamma"]
