"""Crypto recording is removed from SQRC看盘. Launchers must never start it."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import live_window as lw  # noqa: E402
from quant_lab.crypto_live import PRODUCTION_WEIGHT  # noqa: E402
from quant_lab.stream_health import crypto_stream_snapshot  # noqa: E402

START_MARKERS = (
    "Start-CryptoRecorder",
    "Install-CryptoDeps",
    "ensure_crypto_recorder",
    "Start-Service -Name \"SQRCCrypto\"",
    "Start-Service -Name 'SQRCCrypto'",
)


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8-sig")


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0
    assert lw.crypto_payload()["production_weight"] == 0.0


def test_updater_and_launchers_never_start_crypto_recorder():
    update = _read("windows/window-update.ps1")
    window = _read("windows/window.ps1")
    setup = _read("windows/window-setup.ps1")
    install = _read("windows/winsw-install.ps1")
    wrap = _read("windows/winsw-crypto.ps1")
    live = _read("scripts/live_window.py")
    files = _read("windows/window-files.txt")

    for text in (update, window, setup, install, wrap, live):
        for marker in START_MARKERS:
            assert marker not in text
        assert "Start-Process" not in text or "crypto-recorder.ps1" not in text.split("Start-Process", 1)[-1][:400]

    assert "function Stop-CryptoRecorder" in update
    assert "Stop-CryptoRecorder" in update
    assert "Start-CryptoRecorder" not in update
    assert "Install-CryptoDeps" not in update
    assert "Start-Service -Name \"SQRCCrypto\"" not in update
    assert "Stop-Service" in window
    assert "Unregister-ScheduledTask" in setup
    assert "Install-One \"SQRCCrypto\"" not in install
    assert "exit 0" in wrap
    assert "ensure_crypto_recorder" not in live
    assert "crypto_recorder.py" not in live
    tree = ast.parse(live)
    called = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "ensure_crypto_recorder" not in called
    assert "scripts/crypto_recorder.py" not in files
    assert "windows/crypto-recorder.ps1" not in files
    assert not (ROOT / "scripts" / "crypto_recorder.py").exists()
    assert not (ROOT / "windows" / "crypto-recorder.ps1").exists()


def test_live_window_main_does_not_launch_crypto_recorder(monkeypatch):
    launched = []

    def fake_popen(*args, **kwargs):
        launched.append(args)
        raise AssertionError("live_window must not start a crypto recorder")

    monkeypatch.setattr(lw.subprocess, "Popen", fake_popen)
    assert not hasattr(lw, "ensure_crypto_recorder")
    payload = lw.crypto_payload()
    assert payload["status"] == "disabled"
    assert payload["message"] == "加密记录已停用"
    health = crypto_stream_snapshot({"status": "live", "ok": True, "books": {"BTC": {}}})
    assert health["present"] is False
    assert health["connected"] is False
    assert health["status"] == "disabled"
    html = _read("scripts/live_window.html")
    assert "加密记录已停用" in html
    assert launched == []
