"""SQRC看盘 AI tab mirrors the BOT chat page: sessions, brain, API keys, no dual-brain button."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")
PY = (ROOT / "scripts" / "live_window.py").read_text(encoding="utf-8")


def test_ai_tab_matches_bot_chat_controls():
    assert "直接提问即可" in HTML
    for chip in ("看图分析", "交易计划", "画支撑阻力", "止损放哪", "看 15 分钟"):
        assert chip in HTML
    assert 'id="aidrawerbtn"' in HTML and "☰" in HTML
    assert 'id="ainew"' in HTML and "新对话" in HTML
    assert 'id="aibrain"' in HTML and 'id="aiapi"' in HTML and "🔑 API" in HTML
    assert "双脑复核" not in HTML
    assert "dual_brain:false" in HTML
    assert "/api/sessions" in HTML and "/api/models" in HTML and "/api/keys/status" in HTML
    assert "type='password'" in HTML or 'type="password"' in HTML
    assert "brainwho" in HTML
    assert "function paintTab(" in HTML
    assert "if(document.body.dataset.tab==='a')openAI()" in HTML
    assert "def do_DELETE" in PY
    assert "urllib.error.HTTPError" in PY


def test_bot_proxy_passes_missing_endpoint_and_delete():
    import sys

    sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
    import live_window as lw

    class Bot(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path == "/api/models":
                body = json.dumps({"ok": True, "selected": "gemini-flash", "models": [{"alias": "gemini-flash", "label": "Gemini · 3 Flash Preview"}]}).encode()
                self.send_response(200)
            else:
                body = json.dumps({"ok": False, "error": "missing"}).encode()
                self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_DELETE(self):
            body = json.dumps({"ok": True, "deleted": self.path}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    bot = ThreadingHTTPServer(("127.0.0.1", 0), Bot)
    threading.Thread(target=bot.serve_forever, daemon=True).start()
    old = lw.BOT_ORIGIN
    lw.BOT_ORIGIN = f"http://127.0.0.1:{bot.server_port}"
    try:
        code, _, body = lw.bot_proxy("GET", "/api/models")
        assert code == 200 and b"Gemini" in body
        code, _, body = lw.bot_proxy("GET", "/api/brain")
        assert code == 404
        code, _, body = lw.bot_proxy("DELETE", "/api/sessions/s1")
        assert code == 200 and b"s1" in body

        src = lw.Demo()
        srv = lw.server(src, 0)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_port}"
        try:
            req = urllib.request.Request(base + "/bot/api/sessions/s1", method="DELETE")
            with urllib.request.urlopen(req, timeout=8) as r:
                assert r.status == 200
            try:
                urllib.request.urlopen(base + "/bot/api/brain", timeout=8)
                raise AssertionError("missing endpoint should stay 404")
            except urllib.error.HTTPError as e:
                assert e.code == 404
        finally:
            srv.shutdown()
            srv.server_close()
    finally:
        lw.BOT_ORIGIN = old
        bot.shutdown()
        bot.server_close()
