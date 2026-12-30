"""SQRC看盘：期权 / 暗池大单表改用本地 Perspective，失败或手动可退回旧表。"""
from __future__ import annotations

import json
import re
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

HTML = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")
VENDOR = ROOT / "scripts" / "vendor" / "perspective"


def test_page_includes_perspective_viewer_and_fallback():
    assert "<perspective-viewer" in HTML
    assert 'id="oview"' in HTML and 'id="dview"' in HTML
    assert 'id="ofallback"' in HTML and 'id="dfallback"' in HTML
    assert "旧表" in HTML
    assert "bootPerspective" in HTML and "pspFail" in HTML
    assert "sqrc_psp_fallback" in HTML
    assert "/vendor/perspective" in HTML and "client/dist/cdn/perspective.js" in HTML
    assert "cdn.jsdelivr.net" not in HTML and "unpkg.com" not in HTML
    assert "index:'id'" in HTML and "sqrc_options" in HTML and "sqrc_dark" in HTML
    assert "table.update" in HTML and "table.remove" in HTML
    assert "const contract=" not in HTML.split("function optPspRow")[1].split("function darkPspRow")[0]
    assert "BULL" in HTML and "BEAR" in HTML and "NEUT" in HTML
    assert "dir_source" in HTML
    assert "Pivot" in HTML
    assert "指数/ETF ≥ $1M" in HTML
    assert ">Options<" in HTML and ">Dark Pool<" in HTML and ">Crypto<" in HTML
    assert 'id="histday"' in HTML and 'id="watchbtn"' in HTML
    assert len(re.findall(r"<script\b", HTML)) == 1


def test_vendored_perspective_assets_are_pinned_and_local():
    assert (VENDOR / "VERSION").read_text(encoding="utf-8").strip() == "5.13.1"
    needed = [
        "client/dist/cdn/perspective.js",
        "client/dist/wasm/perspective-js.wasm",
        "client/dist/wasm/perspective-migrate.wasm",
        "server/dist/wasm/perspective-server.wasm",
        "server/dist/wasm/perspective-server.memory64.wasm",
        "viewer/dist/cdn/perspective-viewer.js",
        "viewer/dist/css/pro-dark.css",
        "viewer/dist/wasm/perspective-viewer.wasm",
        "viewer-datagrid/dist/cdn/perspective-viewer-datagrid.js",
        "viewer-datagrid/dist/css/perspective-viewer-datagrid.css",
        "LICENSE.md",
    ]
    total = 0
    for rel in needed:
        path = VENDOR / rel
        assert path.is_file(), rel
        total += path.stat().st_size
        blob = path.read_bytes()[:200].lower()
        assert b"cdn.jsdelivr.net" not in blob
    assert 4_000_000 < total < 12_000_000
    files = (ROOT / "windows" / "window-files.txt").read_text(encoding="utf-8").split()
    for rel in needed:
        assert f"scripts/vendor/perspective/{rel}" in files, rel
    assert "scripts/vendor/perspective/VERSION" in files


def test_demo_server_serves_perspective_wasm_and_keeps_data_schema():
    import live_window as lw

    src = lw.Demo()
    srv = lw.server(src, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        port = srv.server_port
        html = opener.open(f"http://127.0.0.1:{port}/old").read().decode("utf-8")
        assert "<perspective-viewer" in html and "旧表" in html
        wasm = opener.open(f"http://127.0.0.1:{port}/vendor/perspective/server/dist/wasm/perspective-server.wasm")
        assert wasm.status == 200
        assert wasm.headers.get("Content-Type") == "application/wasm"
        body = wasm.read()
        assert body[:4] == b"\x00asm"
        js = opener.open(f"http://127.0.0.1:{port}/vendor/perspective/client/dist/cdn/perspective.js")
        assert "javascript" in (js.headers.get("Content-Type") or "")
        data = json.loads(opener.open(f"http://127.0.0.1:{port}/data").read())
        assert "options" in data and "dark" in data and "version" in data
        assert data["options"] and "flow" in data["options"][0]
        dark = data["dark"][0]
        assert "dark" in dark
        try:
            opener.open(f"http://127.0.0.1:{port}/vendor/perspective/../live_window.html")
            raise AssertionError("path escape should 404")
        except urllib.error.HTTPError as e:
            assert e.code == 404
    finally:
        srv.shutdown()
        srv.server_close()


def test_path_escape_is_rejected():
    import live_window as lw
    assert lw.perspective_asset("/vendor/perspective/../live_window.html") is None
    assert lw.perspective_asset("/vendor/perspective/client/dist/cdn/perspective.js")[0].startswith("text/javascript")
