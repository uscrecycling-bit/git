"""SQRC看盘 AI tab embeds the real BOT page through /bot/ and hides only 双脑复核."""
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


def test_ai_tab_embeds_bot_page_and_hides_dual_brain():
    assert 'id="aiframe"' in HTML and 'frame.src=\'/bot/\'' in HTML
    assert 'id="aiform"' not in HTML and 'id="ailog"' not in HTML
    assert "#dualBrainBtn,#tabbar,nav.tabbar{display:none!important}" in HTML
    assert "function hideBotDual(" in HTML
    assert "function paintTab(" in HTML
    assert "if(document.body.dataset.tab==='a')openAI()" in HTML
    assert "def bot_forward_path" in PY and "def rewrite_bot_bytes" in PY
    assert "proxy_bot_stream" in PY and "SAMEORIGIN" in PY
    assert "def do_DELETE" in PY


def test_bot_proxy_rewrites_assets_and_keeps_missing_status():
    import sys

    sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
    import live_window as lw

    assert lw.bot_forward_path("/bot/") == "/"
    assert lw.bot_forward_path("/bot/api/models") == "/api/models"
    assert lw.bot_forward_path("/static/chart.css") == "/static/chart.css"
    assert lw.bot_forward_path("/api/models") == "/api/models"
    assert lw.bot_forward_path("/api/bars") is None
    rewritten = lw.rewrite_bot_bytes("text/html", b'<script src="/static/chart.js"></script><script>fetch("/api/models")</script>')
    assert b"/bot/static/chart.js" in rewritten and b"/bot/api/models" in rewritten
    assert b"/bot/bot/" not in rewritten

    class Bot(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path == "/":
                body = b'<html><script src="/static/chart.js"></script><button id="dualBrainBtn">x</button></html>'
                self.send_response(200)
                kind = "text/html"
            elif self.path == "/api/models":
                body = json.dumps({"ok": True, "url": "/api/models"}).encode()
                self.send_response(200)
                kind = "application/json"
            elif self.path == "/static/chart.js":
                body = b'fetch("/api/sessions")'
                self.send_response(200)
                kind = "application/javascript"
            else:
                body = json.dumps({"ok": False, "error": "missing"}).encode()
                self.send_response(404)
                kind = "application/json"
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n) if n else b""
            body = json.dumps({"ok": True, "got": raw.decode()}).encode()
            self.send_response(200)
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
        src = lw.Demo()
        srv = lw.server(src, 0)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_port}"
        try:
            with urllib.request.urlopen(base + "/bot/", timeout=8) as r:
                html = r.read().decode()
                assert r.status == 200 and "/bot/static/chart.js" in html
                assert r.headers.get("X-Frame-Options") == "SAMEORIGIN"
            with urllib.request.urlopen(base + "/bot/static/chart.js", timeout=8) as r:
                assert b"/bot/api/sessions" in r.read()
            with urllib.request.urlopen(base + "/bot/api/models", timeout=8) as r:
                assert b"/bot/api/models" in r.read()
            req = urllib.request.Request(base + "/bot/api/keys", data=b'{"GEMINI_API_KEY":"x"}', method="POST")
            req.add_header("Content-Type", "application/json")
            with urllib.request.urlopen(req, timeout=8) as r:
                assert r.status == 200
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
