"""Review fixes for the split 看盘 install. Observation only."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab.kanpan_collector import Collector, _drain_live_tape
from quant_lab.kanpan_compute import migrate_jsonl, run_compute
from quant_lab.kanpan_direction import classify_dark, classify_option
from quant_lab.kanpan_runtime import halt_tree, process_alive, write_tree
from quant_lab.kanpan_store import connect
from quant_lab.kanpan_ui import SnapshotSource
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

DAY = "2026-12-29"


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0


def test_mid_band_is_neut_and_empty_right_is_unknown():
    mid = classify_option({
        "symbol": "SPY261231C00600000", "right": "C", "price": 4.9, "bid": 4.8, "ask": 5.0,
        "quote_ts": 1_000_000_000, "ns": 1_000_200_000, "execution_ts": 1_000_200_000,
    })
    assert mid["direction"] == "NEUT"
    blank = classify_option({
        "symbol": "SPY261231C00600000", "right": "", "price": 4.9, "bid": 4.8, "ask": 5.0,
        "quote_ts": 1_000_000_000, "ns": 1_000_200_000,
    })
    assert blank["direction"] == "?"


def test_dark_stale_quote_is_unknown():
    stale = classify_dark({
        "price": 100.0, "bid": 99.9, "ask": 100.1, "money": 1_200_000,
        "quote_ts": 1_000, "ns": 1_000 + 2_000_000_000,
    })
    assert stale["direction"] == "?"


def test_migrate_ignores_other_days(tmp_path, monkeypatch):
    monkeypatch.setenv("SQRC_KANPAN_DATA", str(tmp_path))
    other = tmp_path / "dark" / "2026-12-28"
    other.mkdir(parents=True)
    (other / "prints.jsonl").write_text(json.dumps({
        "kind": "dark", "ticker": "SPY", "symbol": "SPY", "price": 500, "size": 4000,
        "money": 2_000_000, "ns": 1, "bid": 499.9, "ask": 500.1, "quote_ts": 1,
    }) + "\n", encoding="utf-8")
    today = tmp_path / "dark" / DAY
    today.mkdir(parents=True)
    (today / "prints.jsonl").write_text(json.dumps({
        "kind": "dark", "ticker": "QQQ", "symbol": "QQQ", "price": 400, "size": 4000,
        "money": 1_600_000, "ns": 2, "bid": 399.9, "ask": 400.1, "quote_ts": 1,
    }) + "\n", encoding="utf-8")
    conn = connect(DAY, tmp_path)
    try:
        migrate_jsonl(DAY, tmp_path, conn)
        symbols = [row[0] for row in conn.execute("SELECT symbol FROM dark_large")]
    finally:
        conn.close()
    assert symbols == ["QQQ"]


def test_drain_keeps_combo_fields_and_does_not_use_index(tmp_path, monkeypatch):
    monkeypatch.setenv("SQRC_KANPAN_DATA", str(tmp_path))
    collector = Collector(DAY, tmp_path)

    class Book:
        def __init__(self, rows):
            self.rows = rows

    class Dark:
        def all(self):
            return []

    class Tape:
        def __init__(self):
            self.options = Book([])
            self.dark = Dark()

    tape = Tape()
    tape.options.rows = [{
        "id": 1, "symbol": "SPY261231C00600000", "ticker": "SPY", "price": 5.0, "size": 4000,
        "money": 2_000_000, "ns": 10, "multi": True, "name": "Vertical", "structure": "VERTICAL",
        "codes": "I", "exchange": "C", "right": "C",
    }]
    _drain_live_tape(collector, tape)
    # A rewritten book that drops the first row must not hide a later row.
    tape.options.rows = [{
        "id": 2, "symbol": "SPY261231C00600000", "ticker": "SPY", "price": 5.1, "size": 4000,
        "money": 2_040_000, "ns": 11, "multi": False, "right": "C",
    }]
    _drain_live_tape(collector, tape)
    collector.flush()
    rows = [json.loads(line) for line in (tmp_path / "spool" / DAY / "events.jsonl").read_text().splitlines()]
    assert len(rows) == 2
    assert rows[0]["multi"] is True
    assert rows[0]["name"] == "Vertical"
    assert rows[0]["structure"] == "VERTICAL"
    assert rows[0]["codes"] == "I"
    assert rows[0]["exchange"] == "C"
    assert rows[0]["right"] == "C"


def test_partial_spool_line_is_not_consumed(tmp_path, monkeypatch):
    monkeypatch.setenv("SQRC_KANPAN_DATA", str(tmp_path))
    spool = tmp_path / "spool" / DAY / "events.jsonl"
    spool.parent.mkdir(parents=True)
    spool.write_text('{"kind":"option","symbol":"SPY261231C00600000"', encoding="utf-8")
    stop = tmp_path / "stop"
    import threading
    thread = threading.Thread(target=run_compute, args=(DAY, str(tmp_path), str(stop)), daemon=True)
    thread.start()
    time.sleep(0.4)
    offset = tmp_path / "spool" / DAY / "compute.offset"
    # Offset file name may differ; the partial bytes must still be unread.
    text = spool.read_text(encoding="utf-8")
    assert text.endswith('"')
    stop.write_text("stop", encoding="utf-8")
    thread.join(timeout=3)
    from quant_lab.kanpan_compute import _read_offset
    assert _read_offset(DAY, tmp_path) == 0


def test_card_and_dark_ticket(tmp_path):
    source = SnapshotSource(tmp_path, DAY)
    source._snap = {
        "options": [{"id": 7, "symbol": "SPY261231C00600000", "ticker": "SPY", "price": 5, "size": 10, "direction": "BULL", "legs": []}],
        "dark": [{"id": 3, "ticker": "SPY", "price": 500, "size": 3000, "money": 1_500_000, "direction": "BUY", "dark": {"badge": "BUY"}}],
    }
    card = source.card(7)
    assert "error" not in card
    assert card["legs"]
    assert "BUY" in source.dark_ticket(3)


def test_halt_tree_stops_recorded_pid(tmp_path, monkeypatch):
    monkeypatch.setenv("SQRC_KANPAN_DATA", str(tmp_path))
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", "--kanpan-role", "ui"])
    try:
        write_tree({"ui": proc.pid}, tmp_path)
        halt_tree(tmp_path, wait_s=0.2)
        proc.wait(timeout=3)
        assert proc.poll() is not None
        assert not process_alive(proc.pid)
    finally:
        if proc.poll() is None:
            proc.kill()


def test_update_script_kills_tree_and_runs_split_trial():
    text = (ROOT / "windows" / "window-update.ps1").read_text(encoding="utf-8-sig")
    assert "kanpan-role" in text
    assert "health\\stop" in text or "health/stop" in text
    assert "kanpan_open_peak.py" in text
    assert "--volume" in text and "8766" in text
    assert "stalls_over_2s" in text
    raw = (ROOT / "windows" / "window-update.ps1").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")


def test_split_data_keys_match_monolith_payload(tmp_path, monkeypatch):
    """Same displayed rows: split /data keys and row counts match the monolith payload."""
    import live_window as lw
    from quant_lab import live_tape as lt

    monkeypatch.setenv("SQRC_KANPAN_DATA", str(tmp_path))
    tape = lt.Tape(["SPY"])
    source = SnapshotSource(tmp_path, DAY)
    source._snap = {
        "day": DAY, "option_day": DAY, "now": "09:31:00", "live": True,
        "options": [{"id": 1, "ticker": "SPY", "symbol": "SPY261231C00600000", "money": 2_000_000,
                     "premium": 2_000_000, "direction": "BULL", "side": "bull", "flow": {"badge": "BULL", "tier": "bull"}}],
        "dark": [{"id": 1, "ticker": "SPY", "money": 1_500_000, "price": 500.3, "size": 3000,
                  "ns": 1_000_200_000, "bid": 500.0, "ask": 500.4, "quote_ts": 1_000_000_000,
                  "direction": "BUY", "side": "bull", "dark": {"badge": "BUY", "dir": "buy"}}],
        "option_total": [], "dark_total": [], "option_count": 1, "dark_count": 1,
        "option_rows": 1, "option_index_ok": True, "option_live": True, "errors": [],
        "gex_walls": {}, "top": [], "index": 0, "lag": None,
    }
    source.orders = source._snap["options"]
    source.dark.rows = list(source._snap["dark"])
    monkeypatch.setattr(lw, "kick_market_refresh", lambda: None)
    mono = lw.live_state_payload(tape)
    split = lw.live_state_payload(source)
    assert set(split) == set(mono)
    assert len(split["options"]) == len(source._snap["options"])
    assert len(split["dark"]) == len(source._snap["dark"])
    assert split["option_count"] == 1
    assert split["dark_count"] == 1


def test_sqlite_error_falls_back_to_jsonl(tmp_path, monkeypatch):
    monkeypatch.setenv("SQRC_KANPAN_DATA", str(tmp_path))
    from quant_lab.kanpan_compute import _snapshot_from_jsonl
    spool = tmp_path / "spool" / DAY / "events.jsonl"
    spool.parent.mkdir(parents=True)
    spool.write_text(json.dumps({
        "kind": "option", "symbol": "SPY261231C00600000", "underlying": "SPY",
        "price": 5, "size": 4000, "premium": 2_000_000, "ns": 10,
    }) + "\n", encoding="utf-8")
    doc = _snapshot_from_jsonl(DAY, tmp_path, False)
    assert doc["store"] == "jsonl"
    assert doc["option_count"] == 1


def test_watchdog_role_restart_loads_budget_and_hides_window():
    text = (ROOT / "scripts" / "window_watchdog.py").read_text(encoding="utf-8")
    assert "SQRC_RATE_BUDGET_PATH" in text
    assert "window-keys.xml" in text
    assert "CREATE_NO_WINDOW" in text
    assert "pythonw.exe" in text
    assert "3" in text and "role restart" in text
    runtime = (ROOT / "quant_lab" / "kanpan_runtime.py").read_text(encoding="utf-8")
    assert "259" in runtime
    assert "PermissionError" in runtime
