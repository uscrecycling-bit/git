"""SQRC看盘 follow-up: AI boot order, dark summary alignment, crypto bar, no chart link."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")


def test_ai_direct_load_waits_until_open_ai_exists():
    assert "paintTab(q||localStorage.getItem('sqrc_kanpan_tab')||'o')" in HTML
    assert HTML.index("paintTab(q||localStorage.getItem('sqrc_kanpan_tab')||'o')") < HTML.index("async function openAI()")
    assert HTML.index("async function openAI()") < HTML.rindex("if(document.body.dataset.tab==='a')openAI()")
    assert "Cannot access aiReady" not in HTML


def test_dark_summary_shares_fixed_columns_and_sizes_to_rows():
    assert "<colgroup>" in HTML and 'col class="c-sym"' in HTML
    assert "table-layout:fixed" in HTML
    assert "#sd .sum th.r,#sd .sum td.r{text-align:right}" in HTML
    assert "font-variant-numeric:tabular-nums" in HTML
    assert "flex:0 0 55%" not in HTML and "max-height:55%" not in HTML
    assert "max-height:168px" in HTML
    assert "B'+(b.buy_n||0)+' S'+(b.sell_n||0)" in HTML
    assert "usdShort(b.bull)" in HTML and "usdShort(b.bear)" in HTML
    assert "main[data-tab=d] #dlist{flex:1 1 auto;min-height:0}" in HTML


def test_crypto_bar_does_not_cover_flow_label():
    assert "#cryptotide .t5r{display:grid;grid-template-columns:32px minmax(0,1fr) max-content" in HTML
    assert "max-width:58%" not in HTML.split("#cryptotide .amt")[1][:180]
    assert "净流出" in HTML


def test_options_tide_is_qqq_and_spy_only():
    assert 'id="tideQQQ"' in HTML and 'id="tideSPY"' in HTML
    assert 'id="tidebullbar"' not in HTML
    assert "function tidePremium(" in HTML
    assert "tier==='bull'" in HTML and "tier==='bear'" in HTML
    tide = HTML.split('id="tide"')[1].split('id="tksum"')[0]
    assert "QQQ" in tide and "SPY" in tide and "BULL" in tide and "BEAR" in tide


def test_dark_tide_is_qqq_and_spy_only():
    assert 'id="darkQQQ"' in HTML and 'id="darkSPY"' in HTML
    assert 'id="darkbuybar"' not in HTML and 'id="darkbuy"' not in HTML
    assert "function darkPremium(" in HTML
    assert "darkPremium(s.dark,'QQQ')" in HTML and "darkPremium(s.dark,'SPY')" in HTML
    assert "d==='buy'" in HTML and "d==='sell'" in HTML
    dark = HTML.split('id="darktide"')[1].split('id="dchips"')[0]
    assert "QQQ" in dark and "SPY" in dark and "BUY" in dark and "SELL" in dark
    assert 'id="dt"' in HTML


def test_footer_has_no_chart_link():
    footer = HTML.split("<footer>")[1].split("</footer>")[0]
    assert "价格图" not in footer and "chartlink" not in footer
    assert 'id="chartlink"' not in HTML
