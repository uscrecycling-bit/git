"""Crypto recording stays in the tree, but nothing auto-starts it."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_window_launchers_do_not_autostart_crypto():
    window = (ROOT / "windows" / "window.ps1").read_text(encoding="utf-8-sig")
    setup = (ROOT / "windows" / "window-setup.ps1").read_text(encoding="utf-8-sig")
    update = (ROOT / "windows" / "window-update.ps1").read_text(encoding="utf-8-sig")
    install = (ROOT / "windows" / "winsw-install.ps1").read_text(encoding="utf-8-sig")
    live = (ROOT / "scripts" / "live_window.py").read_text(encoding="utf-8")
    assert "crypto-recorder.ps1" not in window
    assert "Start-Service -Name \"SQRCCrypto\"" not in window
    assert "Register-ScheduledTask -TaskName \"SQRC 加密录制\"" not in setup
    assert "Unregister-ScheduledTask -TaskName \"SQRC 加密录制\"" in setup
    start = update[update.index("function Start-CryptoRecorder"):update.index("function Swap")]
    assert "Start-Process" not in start
    assert "Start-Service" not in start
    assert "Install-One \"SQRCCrypto\"" not in install
    assert 'os.environ.get("CRYPTO_RECORDER", "0")' in live
    assert (ROOT / "scripts" / "crypto_recorder.py").is_file()
