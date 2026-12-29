"""Windows PowerShell 5.1 cannot parse UTF-8 .ps1 files that contain non-ASCII unless they have a BOM."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOM = b"\xef\xbb\xbf"


def test_windows_ps1_with_non_ascii_have_utf8_bom():
    missing = []
    for path in sorted((ROOT / "windows").glob("*.ps1")):
        raw = path.read_bytes()
        text = raw[3:] if raw.startswith(BOM) else raw
        try:
            decoded = text.decode("utf-8")
        except UnicodeDecodeError:
            missing.append(f"{path.name}: not utf-8")
            continue
        if any(ord(ch) > 127 for ch in decoded) and not raw.startswith(BOM):
            missing.append(path.name)
    assert missing == [], "UTF-8 BOM required for: " + ", ".join(missing)
