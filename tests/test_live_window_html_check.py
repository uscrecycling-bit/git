"""看盘 HTML：内联脚本必须能被 node --check 解析；首页用样例 /data 画出主栏、侧栏和菜单。"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import live_window as lw  # noqa: E402

HTML_FILES = sorted((ROOT / "scripts").glob("*.html"))
SCRIPT_RE = re.compile(r"<script(?![^>]*\bsrc\s*=)[^>]*>(.*?)</script>", re.I | re.S)


def _inline_scripts(path: Path) -> list[str]:
    html = path.read_text(encoding="utf-8")
    return [block for block in SCRIPT_RE.findall(html) if block.strip()]


def test_inline_scripts_in_live_window_html_pass_node_check(tmp_path):
    node = shutil.which("node")
    assert node, "node is required to syntax-check scripts/*.html"
    assert HTML_FILES, "scripts/*.html is missing"
    checked = 0
    for path in HTML_FILES:
        scripts = _inline_scripts(path)
        assert scripts, f"{path.name} has no inline <script>"
        for i, source in enumerate(scripts):
            js = tmp_path / f"{path.stem}-{i}.js"
            js.write_text(source, encoding="utf-8")
            got = subprocess.run([node, "--check", str(js)], capture_output=True, text=True)
            assert got.returncode == 0, f"{path.name} script {i}: {got.stderr or got.stdout}"
            checked += 1
    assert checked >= 2


def _chrome() -> str:
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
        path = shutil.which(name)
        if path:
            return path
    pytest.fail("headless Chrome is required for the live window smoke test")


def _dump_dom(chrome: str, url: str, profile: Path) -> str:
    """Chrome dump-dom renders the page, then the live poll loop keeps the process alive.

    CI runners have a broken D-Bus address. Chrome still prints the DOM, but a
    short timeout can kill it before stdout is flushed. Retry once with a fresh
    profile instead of treating an empty dump as a pass.
    """
    last = ""
    for attempt in range(2):
        cmd = [
            chrome, "--headless=new", "--disable-gpu", "--no-sandbox", "--disable-dev-shm-usage",
            "--disable-extensions", "--no-first-run", f"--user-data-dir={profile}-{attempt}",
            "--virtual-time-budget=12000", "--window-size=1440,900", "--dump-dom", url,
        ]
        env = os.environ.copy()
        env["DBUS_SESSION_BUS_ADDRESS"] = "disabled:"
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        try:
            stdout, stderr = proc.communicate(timeout=25)
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout, stderr = proc.communicate(timeout=5)
        if stdout and 'id="main"' in stdout and "正在连接" not in stdout.split('id="stt"', 1)[-1][:80]:
            return stdout
        last = (stderr or stdout or "")[-800:]
    raise AssertionError(last or "Chrome dump-dom returned no page")


def test_new_homepage_renders_main_side_nav_from_sample_data(monkeypatch, tmp_path):
    monkeypatch.setattr(lw, "kick_market_refresh", lambda: None)
    src = lw.Demo()
    srv = lw.server(src, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    chrome = _chrome()
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        host = f"127.0.0.1:{srv.server_port}"
        payload = {}
        for _ in range(20):
            payload = json.loads(opener.open(urllib.request.Request(f"http://{host}/data", headers={"Host": host}), timeout=20).read())
            if payload.get("options") or payload.get("dark"):
                break
            threading.Event().wait(0.25)
        assert payload.get("options") or payload.get("dark")
        for path in ("/", "/new"):
            html = _dump_dom(chrome, f"http://{host}{path}", tmp_path / ("home" if path == "/" else "new"))
            assert 'id="main"' in html and 'id="side"' in html and 'id="nav"' in html
            assert "正在连接" not in html.split('id="stt"', 1)[-1][:80]
            main = re.search(r'<main id="main">(.*?)</main>', html, re.S)
            nav = re.search(r'<nav id="nav"[^>]*>(.*?)</nav>', html, re.S)
            side = re.search(r'<aside id="side">(.*?)</aside>', html, re.S)
            assert main and main.group(1).strip(), f"{path} #main stayed empty"
            assert nav and "<button" in nav.group(1), f"{path} #nav stayed empty"
            assert side and side.group(1).strip(), f"{path} #side stayed empty"
    finally:
        srv.shutdown()
        srv.server_close()
        lw.stop_data_publisher()


FEED_STATUS = "免费档 / 延迟行情（股票 IEX，期权 indicative，SIP 仅 15 分钟前）"
DARK_FIXTURE = {
    "now": "10:00:04",
    "day": "2027-01-02",
    "option_day": "2027-01-02",
    "feed_status": FEED_STATUS,
    "watchlist": ["SPY", "QQQ"],
    "market_bar": [],
    "options": [],
    "option_total": [],
    "dark_total": [],
    "errors": [],
    "dark": [
        {"id": "b1", "ns": 4, "time": "10:00:04", "ticker": "QQQ", "price": 400.1, "money": 1_500_000,
         "dpim": {"front": "BUY", "grade": "B", "side": 1, "reason_zh": "卖价成交"}, "dark": {"dir": "buy"}},
        {"id": "s1", "ns": 3, "time": "10:00:03", "ticker": "QQQ", "price": 399.8, "money": 2_000_000,
         "dpim": {"front": "SELL", "grade": "A", "side": -1, "reason_zh": "买价成交"}, "dark": {"dir": "sell"}},
        {"id": "m1", "ns": 2, "time": "10:00:02", "ticker": "SPY", "price": 500.0, "money": 3_000_000,
         "dpim": {"front": "MID", "grade": "C", "side": 0, "reason_zh": "中间价成交", "tick_mark": "↑"}, "dark": {"dir": ""}},
        {"id": "u1", "ns": 1, "time": "10:00:01", "ticker": "SPY", "price": 500.2, "money": 4_000_000,
         "dpim": {"front": "?", "grade": "U", "side": 0, "reason_zh": "没有有效报价"}, "dark": {"dir": ""},
         "when": "盘中"},
        {"id": "small", "ns": 5, "time": "10:00:05", "ticker": "SPY", "price": 500.0, "money": 500_000,
         "dpim": {"front": "BUY", "grade": "A", "side": 1}, "dark": {"dir": "buy"}},
    ],
}
HEALTH_FIXTURE = {
    "page_age_s": 1,
    "processing_lag_s": 1,
    "option_live": False,
    "streams": {"opra_quotes": {"connected": True}, "opra_trades": {"connected": True}},
}


class FixtureHandler(BaseHTTPRequestHandler):
    """Minimal stand-in so the homepage can load fixture /data and health."""

    html = b""

    def log_message(self, *_args):
        return

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/new"):
            body, ctype = self.html, "text/html; charset=utf-8"
        elif path in ("/data", "/api/state"):
            body, ctype = json.dumps(DARK_FIXTURE).encode(), "application/json"
        elif path == "/api/stream_health":
            body, ctype = json.dumps(HEALTH_FIXTURE).encode(), "application/json"
        else:
            body, ctype = b"{}", "application/json"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_dark_tab_renders_four_labels_when_feed_status_is_set(tmp_path):
    """Live free-tier feed_status must not crash status(); dark rows keep BULL/BEAR/MID/?."""
    FixtureHandler.html = (ROOT / "scripts" / "live_window_new.html").read_bytes()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FixtureHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    chrome = _chrome()
    try:
        stdout = _dump_dom(chrome, f"http://127.0.0.1:{srv.server_port}/new?view=d", tmp_path / "dark")
        assert "Assignment to constant variable" not in stdout
        assert "正在连接" not in stdout.split('id="stt"', 1)[-1][:80]
        assert "免费档 / 延迟" in stdout
        for cls in ("tg BULL", "tg BEAR", "tg MID", "tg unkq"):
            assert cls in stdout, f"missing dark-pool class {cls}"
        assert "没有有效报价" in stdout or "方向未知" in stdout
        assert "A买" not in stdout and "A卖" not in stdout
        main = re.search(r'<main id="main">(.*?)</main>', stdout, re.S)
        assert main and "暗池" in main.group(1)
        assert "共 4 笔" not in main.group(1)
        assert "暗池价位" not in main.group(1) and "异常大单" not in main.group(1)
        assert main.group(1).count('class="o ') == 4
        assert "10:00:05" not in main.group(1)  # 不足 100 万的单不进暗池页
        assert "不进净额" in main.group(1)
        assert "BULL" in main.group(1) and "BEAR" in main.group(1) and "MID" in main.group(1)
        assert ">BUY<" not in main.group(1) and ">SELL<" not in main.group(1)
        assert ">BULL<" in main.group(1) and ">BEAR<" in main.group(1) and ">MID<" in main.group(1)
        assert "分辨率" in main.group(1) and "异常" in main.group(1)
        assert 'data-dir="MID"' not in main.group(1)
    finally:
        srv.shutdown()
        srv.server_close()


def test_holiday_fallback_dark_tab_renders_last_trading_day(tmp_path, monkeypatch):
    """A closed day must paint the previous session, not an empty holiday page."""
    import subprocess
    from quant_lab.kanpan_store import connect, upsert_dark

    root = tmp_path / "data"
    monkeypatch.setenv("SQRC_KANPAN_DATA", str(root))
    monkeypatch.setenv("SQRC_ALPACA_TIER", "free")
    conn = connect("2026-12-31", root)
    for i, front in enumerate(("BUY", "SELL", "MID", "?")):
        upsert_dark(conn, {
            "event_key": f"dark|SPY|{i}|500|4000", "symbol": "SPY", "ticker": "SPY",
            "ts_ns": i + 1, "ns": i + 1, "price": 500.0, "size": 4000, "money": 2_000_000,
            "direction": front, "time": f"10:00:0{i}",
            "dpim": {"front": front, "reason_zh": "没有有效报价" if front == "?" else ""},
        })
    conn.close()
    stop = root / "health" / "stop"
    env = os.environ.copy()
    env["SQRC_KANPAN_DATA"] = str(root)
    env["SQRC_ALPACA_TIER"] = "free"
    procs = []
    try:
        for module in ("quant_lab.kanpan_compute", "quant_lab.kanpan_ui"):
            cmd = [sys.executable, "-m", module, "--day", "2027-01-01", "--root", str(root), "--stop-file", str(stop)]
            if module.endswith("ui"):
                cmd.extend(["--port", "18771"])
            procs.append(subprocess.Popen(cmd, cwd=str(ROOT), env=env))
        payload = {}
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        for _ in range(40):
            try:
                payload = json.loads(opener.open("http://127.0.0.1:18771/data", timeout=2).read())
            except Exception:
                payload = {}
            if payload.get("dark") and "免费档" in str(payload.get("feed_status") or ""):
                break
            threading.Event().wait(0.25)
        assert payload.get("dark_fallback_day") == "2026-12-31"
        assert payload.get("dark"), payload
        assert "免费档" in str(payload.get("feed_status") or "")
        main = None
        for attempt in range(3):
            html = _dump_dom(_chrome(), "http://127.0.0.1:18771/new?view=d", tmp_path / f"holiday-{attempt}")
            main = re.search(r'<main id="main">(.*?)</main>', html, re.S)
            if main and "没有数据" not in main.group(1) and main.group(1).count('class="o ') >= 1:
                break
            threading.Event().wait(0.4)
        assert main and "没有数据" not in main.group(1)
        assert "暗池" in main.group(1) and main.group(1).count('class="o ') >= 1
        assert "暗池价位" not in main.group(1) and "异常大单" not in main.group(1)
    finally:
        stop.parent.mkdir(parents=True, exist_ok=True)
        stop.write_text("stop", encoding="utf-8")
        for proc in procs:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()


def test_dark_tab_renders_when_feed_status_is_an_empty_object(tmp_path):
    """Split /data sends feed_status {}. That object must not stop the dark tab."""
    saved = DARK_FIXTURE["feed_status"]
    DARK_FIXTURE["feed_status"] = {}
    FixtureHandler.html = (ROOT / "scripts" / "live_window_new.html").read_bytes()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FixtureHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    chrome = _chrome()
    try:
        stdout = _dump_dom(chrome, f"http://127.0.0.1:{srv.server_port}/new?view=d", tmp_path / "dark-obj")
        assert "[object Object]" not in stdout
        assert "正在连接" not in stdout.split('id="stt"', 1)[-1][:80]
        main = re.search(r'<main id="main">(.*?)</main>', stdout, re.S)
        assert main and main.group(1).count('class="o ') == 4
        assert "暗池价位" not in main.group(1) and "异常大单" not in main.group(1)
        for cls in ("tg BULL", "tg BEAR", "tg MID", "tg unkq"):
            assert cls in stdout, f"missing dark-pool class {cls}"
    finally:
        DARK_FIXTURE["feed_status"] = saved
        srv.shutdown()
        srv.server_close()
