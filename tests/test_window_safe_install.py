"""Safe install gate: PS 5.1 updater, trial copy, burst replay, stall/memory/rollback."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import live_window as lw  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402
from quant_lab.window_replay import VOLUME_MULT, amplify, load_burst_records, synthesize_burst  # noqa: E402
from quant_lab.window_status import PAGE_STALL_S  # noqa: E402

UPDATE = (ROOT / "windows" / "window-update.ps1").read_text(encoding="utf-8-sig")
NY = "America/New_York"


def test_updater_script_is_a_real_gate():
    raw = (ROOT / "windows" / "window-update.ps1").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    assert "09:20" in UPDATE and "16:20" in UPDATE
    assert "Test-NyseTradingDay" in UPDATE
    assert "2027-01-01" in UPDATE
    assert "--trial" in UPDATE and "--burst" in UPDATE
    assert "--demo" in UPDATE and "演示" in UPDATE
    assert "8766" in UPDATE
    assert "window-trial" in UPDATE or "trialData" in UPDATE
    assert "Copy-Item" in UPDATE
    assert "window_trial.py" in UPDATE
    assert "MemoryCapMB" in UPDATE
    assert "RollbackMinutes" in UPDATE
    assert "window-backup-" in UPDATE
    assert "[rollback]" in UPDATE and "[keep]" in UPDATE
    assert "window-update.log" in UPDATE
    assert "LIVE_WINDOW_OPRA_WS" in UPDATE
    assert "SQRC_WINDOW_TRIAL" in UPDATE
    assert PRODUCTION_WEIGHT == 0.0
    files = (ROOT / "windows" / "window-files.txt").read_text(encoding="utf-8")
    for name in (
        "quant_lab/window_status.py",
        "quant_lab/window_alerts.py",
        "quant_lab/window_replay.py",
        "scripts/window_trial.py",
        "scripts/window_alerts.py",
    ):
        assert name in files


def test_burst_replay_is_open_window_and_at_least_3x(tmp_path):
    day = "2026-12-29"
    rows = synthesize_burst(day, n=30)
    packed = {"options": rows}
    boosted = amplify(rows, VOLUME_MULT)
    assert VOLUME_MULT >= 3
    assert len(boosted) == len(rows) * VOLUME_MULT
    assert all(r.get("replay") for r in boosted)
    got = load_burst_records(tmp_path, day=day)
    assert got["synthetic"] is True
    assert got["base_option_n"] >= 1
    start = pd.Timestamp(f"{day} 09:25", tz=NY).value
    end = pd.Timestamp(f"{day} 09:45", tz=NY).value
    for row in got["options"]:
        assert start <= int(row["time"]) <= end


def test_trial_mode_serves_status_without_alpaca(tmp_path, monkeypatch):
    monkeypatch.setenv("SQRC_WINDOW_TRIAL", "1")
    monkeypatch.setenv("LIVE_WINDOW_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("CRYPTO_RECORDER", "0")
    monkeypatch.setattr(lw, "kick_market_refresh", lambda: None)
    src = lw.Demo()
    srv = lw.server(src, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        html = opener.open(f"http://127.0.0.1:{srv.server_port}/", timeout=5).read().decode()
        assert "SQRC" in html
        status = json.loads(opener.open(f"http://127.0.0.1:{srv.server_port}/api/status", timeout=5).read())
        assert "lights" in status
        data1 = json.loads(opener.open(f"http://127.0.0.1:{srv.server_port}/data", timeout=5).read())
        time.sleep(1.2)
        health = json.loads(opener.open(f"http://127.0.0.1:{srv.server_port}/api/stream_health", timeout=5).read())
        data2 = json.loads(opener.open(f"http://127.0.0.1:{srv.server_port}/data", timeout=5).read())
        assert data2["now"] != data1["now"]
        assert health["page_age_s"] < 5
        assert PAGE_STALL_S == 2.0
    finally:
        srv.shutdown()
        srv.server_close()
        lw.stop_data_publisher()


def test_trial_script_refuses_stall_and_short_counts():
    text = (ROOT / "scripts" / "window_trial.py").read_text(encoding="utf-8")
    assert "page stalled" in text
    assert "trial record counts shorter than live" in text
    assert "memory" in text
    live = (ROOT / "scripts" / "live_window.py").read_text(encoding="utf-8")
    assert "--trial" in live and "--burst" in live
    assert "SQRC_WINDOW_TRIAL" in live
    assert "_run_trial_burst" in live
    assert "replay_history = True" in live
