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
        payload = json.loads(opener.open(urllib.request.Request(f"http://{host}/data", headers={"Host": host}), timeout=20).read())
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
