"""SQRC看盘 phone layout: 4 tabs, no horizontal overflow, compact rows, ET clocks, premium."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")


def test_phone_tabs_fit_and_lists_do_not_overflow():
    assert HTML.count('data-t="c"') >= 2 and ">加密<" in HTML
    assert ">期权<" in HTML and ">排行<" in HTML and ">暗池<" in HTML and 'data-t="a"' in HTML
    assert 'id="aibtn"' not in HTML
    assert "overflow-x:hidden" in HTML
    assert "#tabs button{flex:1 1 0;min-width:0" in HTML
    assert "height:44px" in HTML
    assert "height:30px" in HTML
    assert "font-size:12px" in HTML
    assert "Time ET" in HTML
    assert 'class="r">Premium</th>' in HTML
    assert "usdEn(r.money)" in HTML
    assert "tapeClock(r.time)" in HTML
    assert "+' ET'" not in HTML.split("function darkItem")[1].split("function nbboDark")[0]
    assert "function etStamp(" in HTML and "America/New_York" in HTML
    assert "etStamp(st.last_run_at)" in HTML
    assert "function tapeRowH" in HTML and "return 30" in HTML
    assert 'data-q="unusual"' in HTML and ">异常<" in HTML
    assert "r.unusual" in HTML
    assert 'id="opin"' not in HTML and 'id="oalert"' not in HTML
    assert "function paintAlerts(" not in HTML
    assert 'id="dchips"' in HTML and 'data-d="big"' in HTML
    assert "drow.unusual" in HTML
    assert "<th>Dly</th>" not in HTML
    assert ">净额<" in HTML and "偏空" in HTML
    assert "#top5 .t5r .amt" in HTML
    assert "bar.append(i,amt)" in HTML
    assert "usdSigned(net)" in HTML
    assert "sort((a,b)=>((Number(b.bull)||0)-(Number(b.bear)||0))" in HTML
    assert "safe-area-inset-bottom" in HTML
    assert "padding-bottom:calc(52px + env(safe-area-inset-bottom))" in HTML
