"""SQRC看盘 AI sheet: longer health timeout, send even if health failed, real errors, ET stamp."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")
PY = (ROOT / "scripts" / "live_window.py").read_text(encoding="utf-8")


def test_ai_sheet_health_retry_and_send_not_blocked():
    assert "botFetch('/api/health',{},8000)" in HTML
    assert "for(let i=0;i<2;i++)" in HTML
    assert "仍可发送" in HTML
    assert "textContent==='SQRC BOT 未连接')return" not in HTML
    assert "Date.now()+120000" in HTML
    assert "misses>=4" in HTML
    assert "function aiErr(" in HTML
    assert "HTTP '+res.status" in HTML
    assert "etStamp(st.last_run_at)" in HTML
    assert "sqrc_kanpan_ai_session" in HTML
    assert "BOT_TIMEOUT = 8.0" in PY
    assert 'id="aibtn"' not in HTML
    assert 'data-t="a"' in HTML and 'id="saichat"' in HTML
    assert "view" in HTML and "ai')==='1'" in HTML
    assert "interactive-widget=resizes-content" in HTML
    assert "function paintTab(" in HTML
    assert "paintTab(q||localStorage.getItem('sqrc_kanpan_tab')||'o')" in HTML
    assert HTML.index("let aiReady=false") < HTML.index("if(document.body.dataset.tab==='a')openAI()")
    assert HTML.index("async function openAI()") < HTML.index("if(document.body.dataset.tab==='a')openAI()")
