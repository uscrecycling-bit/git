"""GB51：合计页暗池拆成「暗池净流入 Top 5」（绿）/「暗池净流出 Top 5」（红），保留 @ 价位，空块自动隐藏。"""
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


def test_old_gray_dark_block_removed_and_new_titles_present():
    assert "暗池大单 Top 5" not in HTML
    assert "暗池净流入 Top 5" in HTML and "暗池净流出 Top 5" in HTML
    assert ".t5r.dk" not in HTML
    assert "block('暗池净流入 Top 5',din,'in',r=>r.net,true)" in HTML
    assert "block('暗池净流出 Top 5',dout,'out',r=>r.net,true)" in HTML
    assert "box.hidden=!(inn.length||out.length||din.length||dout.length)" in HTML
    assert "if(!rows.length)return" in HTML
    assert ".t5r .amt{white-space:nowrap;font-variant-numeric:tabular-nums;font-weight:700}" in HTML


HARNESS = r"""
class E{constructor(tag){this.tag=tag;this.className='';this.children=[];this.dataset={};this.style={};this.hidden=false;this._t='';this.attrs={}}
 set textContent(v){this._t=String(v);this.children=[]} get textContent(){return this._t+this.children.map(c=>c.textContent).join('')}
 append(...xs){for(const x of xs){if(x.tag==='#frag')this.children.push(...x.children);else this.children.push(x)}} replaceChildren(...xs){this.children=[];this.append(...xs)}
 setAttribute(k,v){this.attrs[k]=v}
 get classList(){const s=this;return{add(c){s.className=(s.className+' '+c).trim()}}}}
function el(tag,cls,txt){const e=new E(tag);e.className=cls||'';if(txt!=null)e._t=String(txt);return e}
const box=new E('div');const $=id=>box;
global.document={createDocumentFragment(){return new E('#frag')}};
const usdEn=v=>{v=Number(v)||0;const a=Math.abs(v),sg=v<0?'-':'';return a>=1e9?sg+'$'+(a/1e9).toFixed(2)+'B':a>=1e6?sg+'$'+(a/1e6).toFixed(1)+'M':a>=1e3?sg+'$'+(a/1e3).toFixed(0)+'K':sg+'$'+a.toFixed(0)};
const usdSigned=v=>(Number(v)>0?'+':'')+usdEn(v);
function tkLink(t){const b=el('button','tklink',String(t||''));b.dataset.ov=String(t||'');return b}
__DRAW__
const input=JSON.parse(require('fs').readFileSync(0,'utf8'));
drawTop5(input);
function dump(e){return {tag:e.tag,cls:e.className,text:e._t,tk:e.dataset.tk,ov:e.dataset.ov,w:e.style.width,children:e.children.map(dump)}}
console.log(JSON.stringify({hidden:box.hidden,tree:box.children.map(dump)}));
"""


def _render(state: dict) -> dict:
    if not shutil.which("node"):
        pytest.skip("node not installed")
    js = HARNESS.replace("__DRAW__", _fn("drawTop5"))
    p = subprocess.run(["node", "-e", js], input=json.dumps(state), capture_output=True, text=True, check=True)
    return json.loads(p.stdout)


def _blocks(res: dict) -> dict:
    out = {}
    for d in res["tree"]:
        title = d["children"][0]["text"]
        rows = []
        for r in d["children"][1:]:
            if "t5r" not in str(r.get("cls") or ""):
                continue
            tk, bar = r["children"]
            amt = next(c for c in bar["children"] if "amt" in str(c.get("cls") or "").split())
            rows.append({"cls": r["cls"], "ticker": tk["text"], "ov": tk["ov"], "tkcls": tk["cls"],
                         "bar": bar["children"][0]["w"], "amt": amt["text"],
                         "lv": [c for c in amt["children"] if "lv" in c["cls"].split()]})
        out[title] = rows
    return out


def _dark(t, bull, bear, price=None):
    b = {"ticker": t, "bull": bull, "bear": bear, "n": 3, "money": bull + bear}
    if price is not None:
        b["top_levels"] = [{"price": price, "usd": 1}]
    return b


def test_dark_net_inflow_and_outflow_render_with_price():
    state = {"flow": {"top_inflow": [{"ticker": "NVDA", "net": 5e6}], "top_outflow": [{"ticker": "QQQ", "net": -1e7}]},
             "dark_total": [
                 _dark("SPY", 900e6, 220e6, 680.123),
                 _dark("TSLA", 50e6, 470e6, 420.5),
                 _dark("AAPL", 30e6, 10e6),
                 _dark("FLAT", 5e6, 5e6, 1.0),
                 _dark("MSFT", 1e6, 9e6),
                 _dark("AMD", 8e6, 2e6, 150),
                 _dark("META", 7e6, 1e6),
                 _dark("GOOG", 6.5e6, 1e6),
                 _dark("NFLX", 6e6, 1e6),
                 _dark("INTC", 1e6, 4e6),
             ]}
    res = _render(state)
    assert res["hidden"] is False
    bl = _blocks(res)
    assert list(bl) == ["期权净流入 Top 5", "期权净流出 Top 5", "暗池净流入 Top 5", "暗池净流出 Top 5"]
    din = bl["暗池净流入 Top 5"]
    assert [r["ticker"] for r in din] == ["SPY", "AAPL", "AMD", "META", "GOOG"]  # top 5 by net desc, FLAT (net 0) excluded
    assert all(r["cls"] == "t5r in" for r in din)
    assert din[0]["amt"] == "+$680.0M"
    assert din[0]["lv"][0]["text"] == "@ 680.12"
    assert din[1]["amt"] == "+$20.0M" and din[1]["lv"] == []  # no top_levels -> no @ price
    assert din[2]["amt"] == "+$6.0M" and din[2]["lv"][0]["text"] == "@ 150.00"
    assert din[0]["bar"] == "100.0%"
    assert all("tklink" in r["tkcls"] and r["ov"] == r["ticker"] for r in din)
    dout = bl["暗池净流出 Top 5"]
    assert [r["ticker"] for r in dout] == ["TSLA", "MSFT", "INTC"]
    assert all(r["cls"] == "t5r out" for r in dout)
    assert dout[0]["amt"] == "-$420.0M" and dout[0]["lv"][0]["text"] == "@ 420.50"
    assert dout[1]["amt"] == "-$8.0M"
    # option blocks unchanged: no @ price
    assert bl["期权净流入 Top 5"][0]["amt"] == "+$5.0M"
    assert bl["期权净流出 Top 5"][0]["amt"] == "-$10.0M"


def test_empty_dark_blocks_auto_hide():
    only_in = _render({"flow": {}, "dark_total": [_dark("SPY", 9e6, 1e6, 680.0), _dark("FLAT", 2e6, 2e6)]})
    assert only_in["hidden"] is False
    assert list(_blocks(only_in)) == ["暗池净流入 Top 5"]
    only_out = _render({"flow": {}, "dark_total": [_dark("TSLA", 1e6, 9e6)]})
    assert list(_blocks(only_out)) == ["暗池净流出 Top 5"]
    nothing = _render({"flow": {"top_inflow": [], "top_outflow": []}, "dark_total": [_dark("FLAT", 2e6, 2e6)]})
    assert nothing["hidden"] is True and nothing["tree"] == []
    missing = _render({"flow": {}})
    assert missing["hidden"] is True and missing["tree"] == []
    opts_only = _render({"flow": {"top_inflow": [{"ticker": "NVDA", "net": 5e6}]}, "dark_total": []})
    assert list(_blocks(opts_only)) == ["期权净流入 Top 5"]
