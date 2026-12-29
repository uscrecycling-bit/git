"""KP4 simplified: trial without OPRA websocket, smoke checks, rollback on a broken version."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import window_trial as wt  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402
from quant_lab.ocim_v3.recording import append_jsonl, build_record  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402

DAY = "2026-12-29"
AT = "2026-12-29T19:38:36.000000000Z"


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0
    text = (ROOT / "scripts" / "window_trial.py").read_text(encoding="utf-8")
    assert "PRODUCTION_WEIGHT" in text


def test_updater_scripts_keep_trial_switch_rollback_contract():
    update = (ROOT / "windows" / "window-update.ps1").read_text(encoding="utf-8-sig")
    start = (ROOT / "windows" / "window.ps1").read_text(encoding="utf-8-sig")
    files = (ROOT / "windows" / "window-files.txt").read_text(encoding="utf-8")
    assert "scripts/window_trial.py" in files
    assert "--trial" in update and "--trial" in start
    assert "LIVE_WINDOW_OPRA_WS" in update and "LIVE_WINDOW_OPRA_WS" in start
    assert "Copy-TrialData" in update
    assert "09:30" in update and "16:15" in update
    assert "[switch]$Rollback" in update
    assert "[rollback]" in update
    assert "[keep]" in update and "[updated]" in update and "[same]" in update
    assert '$_.Name -ne "data"' in update
    assert "-Trial" in start
    html = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")
    assert 'data-t="o"' in html and 'data-t="r"' in html and 'data-t="d"' in html
    assert 'data-t="c"' in html and 'data-t="a"' in html


def _free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def _get(port: int, path: str):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        headers={"Host": f"127.0.0.1:{port}"},
    )
    with opener.open(req, timeout=3) as resp:
        return resp.status, resp.read()


def _link_app(tmp_path: Path) -> Path:
    app = tmp_path / "window"
    scripts = app / "scripts"
    scripts.mkdir(parents=True)
    # live_window.py 用 resolve() 定 ROOT，所以主程序必须是真实文件，不能整目录软链。
    (scripts / "live_window.py").write_bytes((ROOT / "scripts" / "live_window.py").read_bytes())
    for path in (ROOT / "scripts").iterdir():
        dest = scripts / path.name
        if dest.exists():
            continue
        os.symlink(path, dest)
    for name in ("quant_lab", "research"):
        os.symlink(ROOT / name, app / name)
    focus = ROOT / "focus.txt"
    if focus.is_file():
        os.symlink(focus, app / "focus.txt")
    (app / "data" / "live_window" / "ocim01").mkdir(parents=True)
    (app / "data" / "live_window" / "dark").mkdir(parents=True)
    return app


def _seed_large(app: Path) -> None:
    ns = lt.sides.trade_ns(AT)
    rec = build_record(
        source="live_8765",
        symbol="NVDA270115C00140000",
        price=10.10,
        size=1500,
        execution_ts=ns,
        received_at=ns + 10,
        bid=9.90,
        ask=10.10,
        quote_ts=ns - 40_000_000,
        trade_id="trial-nvda-1",
        underlying_price=140.0,
        iv=0.41,
        delta=0.55,
    )
    rec["premium"] = 10.10 * 1500 * 100
    path = app / "data" / "live_window" / "ocim01" / f"{DAY}.jsonl"
    append_jsonl(path, [rec])
    dark = {
        "ticker": "SPY",
        "ns": ns,
        "price": 590.0,
        "size": 3000,
        "money": 590.0 * 3000,
        "side": "bull",
        "trade_id": "trial-dark-1",
    }
    dark_path = app / "data" / "live_window" / "dark" / f"{DAY}.jsonl"
    dark_path.write_text(json.dumps(dark) + "\n", encoding="utf-8")


def _start_trial(app: Path, port: int) -> subprocess.Popen:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["LIVE_WINDOW_OPRA_WS"] = "0"
    env["CRYPTO_RECORDER"] = "0"
    env["LIVE_WINDOW_KEEP"] = "1"
    env["LIVE_WINDOW_OCIM01_DIR"] = str(app / "data" / "live_window" / "ocim01")
    env["LIVE_WINDOW_NBBO_DIR"] = str(app / "data" / "live_window" / "nbbo")
    env["LIVE_WINDOW_WATCHLIST_PATH"] = str(app / "data" / "live_window" / "watchlist.json")
    proc = subprocess.Popen(
        [sys.executable, str(app / "scripts" / "live_window.py"), "--trial", "--port", str(port)],
        cwd=str(app),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    deadline = time.time() + 25
    while time.time() < deadline:
        if proc.poll() is not None:
            err = (proc.stderr.read() or b"").decode("utf-8", "replace")
            raise AssertionError(f"trial exited early: {err}")
        try:
            status, _ = _get(port, "/api/stream_health")
            if status == 200:
                return proc
        except Exception:
            time.sleep(0.2)
    proc.kill()
    raise AssertionError("trial did not start")


def test_trial_mode_serves_saved_large_orders_without_opra(tmp_path):
    app = _link_app(tmp_path)
    _seed_large(app)
    port = _free_port()
    proc = _start_trial(app, port)
    try:
        ok, reason = wt.smoke(port, app)
        assert ok, reason
        status, body = _get(port, "/api/stream_health")
        health = json.loads(body)
        assert status == 200
        assert health["ok"] is True
        assert health["mode"] == "trial"
        assert health["opra_ws"] is False
        assert health["fatal"] is False
        assert health["production_weight"] == 0.0
        _, data_raw = _get(port, "/data")
        data = json.loads(data_raw)
        assert isinstance(data.get("options"), list)
        assert data["options"] or data.get("dark")
        _, html = _get(port, "/")
        text = html.decode("utf-8")
        for mark in ("期权", "排行", "暗池", "AI"):
            assert mark in text
    finally:
        proc.kill()
        proc.wait(timeout=5)


def test_broken_trial_version_is_rejected(tmp_path):
    app = _link_app(tmp_path)
    broken = tmp_path / "broken_window.py"
    broken.write_text("raise SystemExit(1)\n", encoding="utf-8")
    port = _free_port()
    proc = subprocess.Popen(
        [sys.executable, str(broken), "--trial", "--port", str(port)],
        cwd=str(app),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    proc.wait(timeout=5)
    assert proc.returncode != 0
    ok, reason = wt.smoke(port, app)
    assert ok is False
    assert "unreachable" in reason or "stream_health" in reason


def test_watch_rolls_back_when_health_dies_or_goes_fatal():
    port = _free_port()
    state = {"fatal": False, "freeze": False, "now": int(time.time() * 1000)}

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            if not state["freeze"]:
                state["now"] = int(time.time() * 1000)
            payload = {
                "ok": not state["fatal"],
                "fatal": state["fatal"],
                "fatal_reason": "boom" if state["fatal"] else "",
                "now_ts": state["now"],
                "production_weight": 0.0,
            }
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            return

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        ok, reason = wt.watch(port, seconds=1.2, stale_s=10, interval=0.2)
        assert ok, reason
        state["fatal"] = True
        ok, reason = wt.watch(port, seconds=2, stale_s=10, interval=0.2)
        assert ok is False
        assert "fatal" in reason
        state["fatal"] = False
        state["freeze"] = True
        ok, reason = wt.watch(port, seconds=3, stale_s=1, interval=0.2)
        assert ok is False
        assert "stale" in reason
    finally:
        srv.shutdown()
        srv.server_close()

    dead = _free_port()
    ok, reason = wt.watch(dead, seconds=1, stale_s=1, interval=0.2)
    assert ok is False
    assert "stopped" in reason or "stream_health" in reason


def test_imports_check_loads_window_modules():
    ok, reason = wt.check_imports()
    assert ok, reason
