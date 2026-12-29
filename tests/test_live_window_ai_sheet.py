"""SQRC看盘 AI tab loads the BOT page on direct ?view=ai."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")
PY = (ROOT / "scripts" / "live_window.py").read_text(encoding="utf-8")


def test_ai_sheet_health_retry_and_send_not_blocked():
    assert 'id="aibtn"' not in HTML
    assert 'data-t="a"' in HTML and 'id="saichat"' in HTML and 'id="aiframe"' in HTML
    assert "view" in HTML and "ai')==='1'" in HTML
    assert "interactive-widget=resizes-content" in HTML
    assert "function paintTab(" in HTML
    assert "paintTab(q||localStorage.getItem('sqrc_kanpan_tab')||'o')" in HTML
    assert "function openAI(" in HTML
    assert "frame.src='/bot/'" in HTML
    assert HTML.index("function openAI(") < HTML.index("if(document.body.dataset.tab==='a')openAI()")
    assert "BOT_TIMEOUT = 8.0" in PY
    assert "BOT_CHAT_TIMEOUT = 180.0" in PY
