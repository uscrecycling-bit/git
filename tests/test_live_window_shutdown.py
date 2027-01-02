"""Watchdog can stop 8765 through localhost POST /api/shutdown."""
from __future__ import annotations

import json
import sys
import threading
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import live_window as lw  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402


def test_shutdown_endpoint_sets_halt_flag():
    tape = lt.Tape(["SPY"])
    srv = lw.server(tape, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        lw._HALT.clear()
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(
            f"http://127.0.0.1:{srv.server_port}/api/shutdown",
            data=b"{}",
            method="POST",
            headers={"Host": f"127.0.0.1:{srv.server_port}", "Content-Type": "application/json"},
        )
        with opener.open(req, timeout=2) as resp:
            payload = json.loads(resp.read())
        assert payload["ok"] is True
        assert lw._HALT.is_set()
    finally:
        srv.shutdown()
        srv.server_close()
        lw.stop_data_publisher()
        lw._HALT.clear()
