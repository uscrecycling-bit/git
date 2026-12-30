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
    assert "09:20" in update and "16:20" in update
    assert update.index("if ($Rollback)") < update.index("09:20")
    assert "RedirectStandardError" in start and "window-error.log" in start and "window-trial.log" in start
    assert "Restore-Env" in update and "LIVE_WINDOW_KEEP" in update
    assert "window-skip-sha.txt" in update
    assert "nbbo_quotes" in (ROOT / "scripts" / "window_trial.py").read_text(encoding="utf-8")
    assert "TrialSeconds = 120" in update
    assert "page-check" in update and "--seconds 30" in update
    assert "Test-PageReady" in update
    assert update.index("Test-PageReady") < update.index("Watch-Live $WatchMinutes")
    assert "[switch]$Rollback" in update
    assert "[rollback]" in update
    assert "[keep]" in update and "[updated]" in update and "[same]" in update
    assert '$_.Name -ne "data"' in update
    assert "merge-keep-data" in update and "Protect-LiveData" in update
    assert "SQRC_WINDOW_TRIAL" in start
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
    env["LIVE_WINDOW_OPRA_WS"] = "1"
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


def _serve(port, state):
    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if state.get("delay"):
                time.sleep(float(state["delay"]))
                state["delay"] = 0
            if state.get("fatal_once"):
                state["fatal"] = True
                state["fatal_once"] = False
                state["fatal_clear_next"] = True
                state["fatal_reason"] = "snapshot failed: dictionary changed size"
            elif state.get("fatal_clear_next"):
                state["fatal"] = False
                state["fatal_clear_next"] = False
                state["fatal_reason"] = ""
            if path == "/data":
                now = state["snap"] if state.get("freeze_snap") else time.strftime("%H:%M:%S")
                if not state.get("freeze_snap"):
                    state["snap"] = now
                payload = {"options": [], "dark": [], "now": state["snap"], "option_live": state.get("option_live", False)}
            else:
                if not state.get("freeze_now_ts"):
                    state["now_ts"] = int(time.time() * 1000)
                streams = {
                    "opra_trades": {"connected": state.get("trades_ok", True), "age_ms": state.get("trade_age", 100)},
                    "opra_quotes": {"connected": state.get("quotes_ok", True), "age_ms": state.get("quote_age", 100)},
                }
                payload = {
                    "ok": not state.get("fatal"),
                    "fatal": bool(state.get("fatal")),
                    "fatal_reason": (state.get("fatal_reason") or "boom") if state.get("fatal") else "",
                    "now_ts": state.get("now_ts") or int(time.time() * 1000),
                    "snapshot_ts": state["snap_ts"] if state.get("freeze_snap") else int(time.time() * 1000),
                    "option_live": bool(state.get("option_live")),
                    "production_weight": 0.0,
                    "streams": streams,
                }
                if not state.get("freeze_snap"):
                    state["snap_ts"] = payload["snapshot_ts"]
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
    return srv


def test_watch_rolls_back_when_health_dies_or_goes_fatal():
    port = _free_port()
    state = {"fatal": False, "snap": "00:00:00", "snap_ts": 1}
    srv = _serve(port, state)
    try:
        ok, reason = wt.watch(port, seconds=1.2, stale_s=10, interval=0.2, fail_s=30)
        assert ok, reason
        state["fatal"] = True
        ok, reason = wt.watch(port, seconds=2, stale_s=10, interval=0.2, fail_s=30, fatal_s=0.8)
        assert ok is False
        assert "fatal" in reason
    finally:
        srv.shutdown()
        srv.server_close()

    dead = _free_port()
    ok, reason = wt.watch(dead, seconds=1.2, stale_s=1, interval=0.2, fail_s=0.6)
    assert ok is False
    assert "stopped" in reason or "stream_health" in reason


def test_watch_ignores_one_fatal_sample_but_rolls_back_when_fatal_lasts():
    assert wt.FATAL_S == 15.0
    port = _free_port()
    state = {"fatal": False, "snap": "00:00:00", "snap_ts": 1, "fatal_once": True}
    srv = _serve(port, state)
    try:
        ok, reason = wt.watch(port, seconds=2.5, stale_s=10, interval=0.2, fail_s=30, fatal_s=15)
        assert ok, reason
    finally:
        srv.shutdown()
        srv.server_close()

    port = _free_port()
    state = {"fatal": True, "snap": "00:00:00", "snap_ts": 1}
    srv = _serve(port, state)
    try:
        ok, reason = wt.watch(port, seconds=2.0, stale_s=10, interval=0.2, fail_s=30, fatal_s=15)
        assert ok, reason
        ok, reason = wt.watch(port, seconds=2.2, stale_s=10, interval=0.2, fail_s=30, fatal_s=1.0)
        assert ok is False
        assert "fatal" in reason
        assert "dictionary changed size" in reason or "boom" in reason
    finally:
        srv.shutdown()
        srv.server_close()


def test_watch_ignores_one_slow_request_but_fails_after_thirty_seconds():
    port = _free_port()
    state = {"delay": 4.0, "snap": "00:00:01", "snap_ts": 1}
    srv = _serve(port, state)
    try:
        ok, reason = wt.watch(port, seconds=6, stale_s=10, interval=0.2, fail_s=30)
        assert ok, reason
    finally:
        srv.shutdown()
        srv.server_close()

    dead = _free_port()
    t0 = time.time()
    ok, reason = wt.watch(dead, seconds=2.5, stale_s=10, interval=0.2, fail_s=1.0)
    assert ok is False
    assert time.time() - t0 >= 1.0
    assert "stopped" in reason


def test_watch_uses_snapshot_time_not_now_ts_and_checks_live_feeds():
    port = _free_port()
    state = {
        "freeze_snap": True,
        "freeze_now_ts": False,
        "snap": "12:00:00",
        "snap_ts": 42,
        "option_live": False,
    }
    srv = _serve(port, state)
    try:
        ok, reason = wt.watch(port, seconds=2.2, stale_s=1, interval=0.2, fail_s=30)
        assert ok is False
        assert "stale" in reason
    finally:
        srv.shutdown()
        srv.server_close()

    port = _free_port()
    state = {"option_live": True, "trades_ok": False, "quotes_ok": True, "snap": "12:00:01", "snap_ts": 1}
    srv = _serve(port, state)
    try:
        ok, reason = wt.watch(port, seconds=12, stale_s=30, interval=0.3, fail_s=30)
        assert ok is False
        assert "disconnected" in reason
    finally:
        srv.shutdown()
        srv.server_close()

    port = _free_port()
    state = {"option_live": False, "trades_ok": False, "quotes_ok": False, "snap": "18:00:00", "snap_ts": 1}
    srv = _serve(port, state)
    try:
        ok, reason = wt.watch(port, seconds=1.5, stale_s=10, interval=0.2, fail_s=30)
        assert ok, reason
    finally:
        srv.shutdown()
        srv.server_close()


def test_rolled_back_sha_is_skipped_until_force_or_new_commit():
    assert wt.should_skip_rolled_back("abc123", "abc123", force=False) is True
    assert wt.should_skip_rolled_back("abc123", "abc123", force=True) is False
    assert wt.should_skip_rolled_back("def456", "abc123", force=False) is False


def test_copy_trial_data_skips_quotes_sqlite_and_old_days(tmp_path):
    src = tmp_path / "data"
    live = src / "live_window"
    (live / "ocim01").mkdir(parents=True)
    (live / "dark").mkdir()
    (live / "nbbo_quotes").mkdir()
    (live / "ocim01" / "2026-12-28.jsonl").write_text("{}\n", encoding="utf-8")
    (live / "ocim01" / "2026-12-29.jsonl").write_text('{"event_key":"new"}\n', encoding="utf-8")
    (live / "ocim01" / "scratch.tmp").write_text("tmp", encoding="utf-8")
    (live / "dark" / "2026-12-29.jsonl").write_text('{"ticker":"SPY"}\n', encoding="utf-8")
    (live / "nbbo_quotes" / "2026-12-29.jsonl").write_text("quote\n", encoding="utf-8")
    (live / "ocim01" / "2026-12-29.index.sqlite").write_bytes(b"sqlite")
    (live / "watchlist.json").write_text("[]", encoding="utf-8")
    dst = tmp_path / "trial-data"
    wt.copy_trial_data(src, dst)
    assert (dst / "live_window" / "ocim01" / "2026-12-29.jsonl").is_file()
    assert not (dst / "live_window" / "ocim01" / "2026-12-28.jsonl").exists()
    assert (dst / "live_window" / "dark" / "2026-12-29.jsonl").is_file()
    assert not (dst / "live_window" / "nbbo_quotes").exists()
    assert not (dst / "live_window" / "ocim01" / "2026-12-29.index.sqlite").exists()
    assert not (dst / "live_window" / "ocim01" / "scratch.tmp").exists()
    assert (dst / "live_window" / "watchlist.json").is_file()


def test_windows_workflow_passes_break_file_path_not_inline_stub():
    workflow = (ROOT / ".github" / "workflows" / "windows-window-test.yml").read_text(encoding="utf-8")
    update = (ROOT / "windows" / "window-update.ps1").read_text(encoding="utf-8-sig")
    assert "Run -Break $stubPath" in workflow
    assert "Run -Break $stub\n" not in workflow
    assert "Run -Break $stub\r" not in workflow
    assert "Test-Path -LiteralPath $Break" in update
    assert "window-break-stub.py" in workflow


def test_copy_trial_data_skips_unreadable_file(tmp_path, monkeypatch):
    src = tmp_path / "data"
    live = src / "live_window"
    (live / "ocim01").mkdir(parents=True)
    good = live / "ocim01" / "2026-12-29.jsonl"
    bad = live / "ocim01" / "2026-12-29-locked.jsonl"
    good.write_text('{"event_key":"ok"}\n', encoding="utf-8")
    bad.write_text('{"event_key":"locked"}\n', encoding="utf-8")
    real_copy = __import__("shutil").copy2

    def guarded(src_path, dst_path, *args, **kwargs):
        if str(src_path).endswith("locked.jsonl"):
            raise PermissionError("in use")
        return real_copy(src_path, dst_path, *args, **kwargs)

    monkeypatch.setattr(wt.shutil, "copy2", guarded)
    dst = tmp_path / "trial"
    notes = wt.copy_trial_data(src, dst)
    assert (dst / "live_window" / "ocim01" / "2026-12-29.jsonl").is_file()
    assert not (dst / "live_window" / "ocim01" / "2026-12-29-locked.jsonl").exists()
    assert any("skip locked" in note for note in notes)


def test_update_script_documents_first_install_uses_old_updater():
    update = (ROOT / "windows" / "window-update.ps1").read_text(encoding="utf-8-sig")
    assert "第一次安装" in update
    assert "旧的 window-update.ps1" in update


def test_manual_rollback_records_current_sha_in_skip_list():
    update = (ROOT / "windows" / "window-update.ps1").read_text(encoding="utf-8-sig")
    assert "window-current-sha.txt" in update
    updated_at = update.index("已更新 [updated]")
    current_at = update.index("window-current-sha.txt")
    assert current_at < updated_at
    rollback_at = update.index("if ($Rollback)")
    skip_read = update.index("window-current-sha.txt", rollback_at)
    restore_at = update.index('Restore-Old "手动退回"')
    assert rollback_at < skip_read < restore_at
    assert "window-previous-sha.txt" in update
    restore_fn = update.index("function Restore-Old")
    assert update.index("window-previous-sha.txt", restore_fn) > restore_fn


def test_manual_rollback_is_allowed_before_market_hours_gate():
    update = (ROOT / "windows" / "window-update.ps1").read_text(encoding="utf-8-sig")
    rollback_at = update.index("if ($Rollback)")
    hours_at = update.index('09:20')
    assert rollback_at < hours_at
    assert "盘中不更新" in update[hours_at:]


def test_trial_cannot_open_opra_even_if_flag_left_on(monkeypatch):
    from quant_lab.opra_live_stream import ws_enabled

    monkeypatch.setenv("LIVE_WINDOW_OPRA_WS", "1")
    monkeypatch.delenv("SQRC_WINDOW_TRIAL", raising=False)
    assert ws_enabled() is True
    monkeypatch.setenv("SQRC_WINDOW_TRIAL", "1")
    assert ws_enabled() is False
    text = (ROOT / "scripts" / "live_window.py").read_text(encoding="utf-8")
    assert 'SQRC_WINDOW_TRIAL' in text
    assert "if not a.demo and not a.trial:" in text


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_rollback_keeps_orders_the_new_version_saved(tmp_path):
    live = tmp_path / "window" / "data"
    kept = tmp_path / "window-data-keep"
    day = "2026-12-29"
    old_opt = [{"trade_id": "old-1", "symbol": "SPY"}]
    new_opt = old_opt + [{"trade_id": f"new-{i}", "symbol": "SPY", "combo": i == 0} for i in range(5)]
    old_dark = [{"trade_id": "dark-old", "ticker": "SPY"}]
    new_dark = old_dark + [{"trade_id": f"dark-{i}", "ticker": "QQQ"} for i in range(3)]
    _write_jsonl(live / "live_window" / "ocim01" / f"{day}.jsonl", old_opt)
    _write_jsonl(live / "live_window" / "dark" / f"{day}.jsonl", old_dark)
    # 新版装上后继续收当天大单。
    _write_jsonl(kept / "live_window" / "ocim01" / f"{day}.jsonl", new_opt)
    _write_jsonl(kept / "live_window" / "dark" / f"{day}.jsonl", new_dark)
    # 退回时如果有人把旧文件盖回来，合并后也不能变短。
    _write_jsonl(live / "live_window" / "ocim01" / f"{day}.jsonl", old_opt)
    _write_jsonl(live / "live_window" / "dark" / f"{day}.jsonl", old_dark)
    wt.merge_keep_data(live, kept)
    opt_lines = (live / "live_window" / "ocim01" / f"{day}.jsonl").read_text(encoding="utf-8").splitlines()
    dark_lines = (live / "live_window" / "dark" / f"{day}.jsonl").read_text(encoding="utf-8").splitlines()
    assert len([line for line in opt_lines if line.strip()]) == 6
    assert len([line for line in dark_lines if line.strip()]) == 4
    assert any("new-4" in line for line in opt_lines)
    assert any("dark-2" in line for line in dark_lines)

    from quant_lab import live_tape as tape_mod
    reader = tape_mod.Tape(["SPY", "QQQ"])
    reader.ocim01_dir = live / "live_window" / "ocim01"
    reader.dark_dir = live / "live_window" / "dark"
    bounds = (
        __import__("pandas").Timestamp(f"{day} 09:30", tz="America/New_York"),
        __import__("pandas").Timestamp(f"{day} 16:00", tz="America/New_York"),
    )
    reader.reset_option(day, bounds)
    loaded = reader.load_ocim01_sidecar(day)
    assert loaded >= 6
    update = (ROOT / "windows" / "window-update.ps1").read_text(encoding="utf-8-sig")
    restore_at = update.index("function Restore-Old")
    assert update.index("Protect-LiveData", restore_at) < update.index('Swap "$app.old"', restore_at)
    assert update.index("Restore-KeptData", restore_at) < update.index("Open-Quiet", restore_at)
    assert "window-trial-keep.py" in update


def test_imports_check_loads_window_modules():
    ok, reason = wt.check_imports()
    assert ok, reason


def _serve_page(port: int, state: dict):
    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/data":
                if state.get("advance_now"):
                    state["reads"] = int(state.get("reads") or 0) + 1
                    now = f"18:36:{state['reads']:02d}"
                else:
                    now = state.get("now") or "18:36:00"
                payload = {
                    "now": now,
                    "options": list(state.get("options") or []),
                    "dark": [],
                    "version": "fake",
                    "day": state.get("day") or "2026-12-29",
                    "option_day": state.get("option_day") or "2026-12-29",
                }
            elif path == "/api/stream_health":
                payload = {
                    "ok": True,
                    "fatal": False,
                    "production_weight": 0.0,
                    "page_age_s": state.get("page_age_s", 1.0),
                    "page_error": state.get("page_error", ""),
                }
            else:
                payload = {}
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
    return srv


def _page_decision(port: int, data_root, seconds: float = 1.6) -> tuple[str, str]:
    ok, reason = wt.page_check(port, seconds=seconds, data_root=data_root, interval=0.3)
    return ("updated" if ok else "rollback"), reason


def _write_option_record(root: Path) -> Path:
    folder = root / "data" / "live_window" / "ocim01"
    folder.mkdir(parents=True)
    (folder / "2026-12-29.jsonl").write_text('{"id": 1}\n', encoding="utf-8")
    return root


def test_page_check_rolls_back_when_now_does_not_advance(tmp_path):
    assert wt.PAGE_CHECK_S == 30.0
    port = _free_port()
    srv = _serve_page(port, {"advance_now": False, "now": "18:36:00", "options": [{"id": 1}]})
    try:
        decision, reason = _page_decision(port, tmp_path)
        assert decision == "rollback"
        assert "now" in reason
    finally:
        srv.shutdown()
        srv.server_close()
    update = (ROOT / "windows" / "window-update.ps1").read_text(encoding="utf-8-sig")
    fail_at = update.index("装完画面没有更新")
    assert "Restore-Old" in update[fail_at - 80:fail_at]
    assert "[rollback]" in update


def test_page_check_rolls_back_when_options_empty_and_day_has_records(tmp_path):
    _write_option_record(tmp_path)
    port = _free_port()
    srv = _serve_page(port, {"advance_now": True, "options": []})
    try:
        decision, reason = _page_decision(port, tmp_path, seconds=1.4)
        assert decision == "rollback"
        assert "options empty" in reason
    finally:
        srv.shutdown()
        srv.server_close()


def test_latest_saved_option_day_ignores_empty_index(tmp_path):
    import live_window as lw

    ocim = tmp_path / "ocim01"
    ocim.mkdir()
    (ocim / "2026-12-29.jsonl").write_text('{"id": 1}\n', encoding="utf-8")
    (ocim / "2026-12-30.index.sqlite").write_bytes(b"x" * 100)
    source = type("S", (), {"ocim01_dir": ocim})()
    assert lw._latest_saved_option_day(source) == "2026-12-29"


def test_page_check_accepts_healthy_page(tmp_path):
    _write_option_record(tmp_path)
    port = _free_port()
    srv = _serve_page(port, {"advance_now": True, "options": [{"id": 1}], "page_age_s": 1.2, "page_error": ""})
    try:
        decision, reason = _page_decision(port, tmp_path, seconds=3.0)
        assert decision == "updated", reason
    finally:
        srv.shutdown()
        srv.server_close()
