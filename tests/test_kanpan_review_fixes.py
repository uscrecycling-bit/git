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

        def all(self):
            return list(self.rows)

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


def test_split_demo_page_has_visible_option_and_dark_rows(tmp_path):
    """Windows CI starts --demo and requires at least 5 option rows and 5 dark rows."""
    import subprocess
    import urllib.request

    env = os.environ.copy()
    env["SQRC_KANPAN_DATA"] = str(tmp_path)
    env["SQRC_KANPAN_SPLIT"] = "1"
    env["CRYPTO_RECORDER"] = "0"
    port = 18781
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "scripts" / "live_window.py"), "--demo", "--port", str(port), "--root", str(tmp_path)],
        cwd=str(ROOT),
        env=env,
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    doc = None
    try:
        deadline = time.time() + 20
        while time.time() < deadline:
            try:
                with opener.open(f"http://127.0.0.1:{port}/data", timeout=2) as resp:
                    doc = json.loads(resp.read())
                if len(doc.get("options") or []) >= 5 and len(doc.get("dark") or []) >= 5:
                    break
            except Exception:
                pass
            time.sleep(0.3)
        assert doc is not None
        assert len(doc.get("options") or []) >= 5
        assert len(doc.get("dark") or []) >= 5
    finally:
        stop = tmp_path / "health" / "stop"
        stop.parent.mkdir(parents=True, exist_ok=True)
        stop.write_text("stop", encoding="utf-8")
        try:
            proc.wait(timeout=8)
        except Exception:
            proc.terminate()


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


def test_real_tape_option_and_dark_rows_reach_the_collector(tmp_path, monkeypatch):
    """Book.rows is a dict. Draining it as a list used to crash on the tuple key."""
    from quant_lab import live_tape as lt
    from quant_lab.kanpan_collector import _drain_live_tape

    monkeypatch.setenv("SQRC_KANPAN_DATA", str(tmp_path))
    tape = lt.Tape(["SPY"])
    tape.set_watchlist(["SPY"])
    ns = 1_798_000_000_000_000_000
    tape.options.add([
        (("SPY261231C00600000", ns, 5.0, 4000), {
            "ns": ns, "ticker": "SPY", "symbol": "SPY261231C00600000", "right": "C",
            "price": 5.0, "size": 4000, "money": 2_000_000, "multi": False,
            "name": "", "structure": "", "codes": "I", "exchange": "C",
        }),
    ])
    tape.dark.add([
        (("SPY", ns, 500.35, 4000), {
            "ns": ns, "ticker": "SPY", "symbol": "SPY", "price": 500.35, "size": 4000,
            "money": 2_001_400, "bid": 500.0, "ask": 500.4, "quote_ts": ns - 100_000_000,
        }),
    ])
    collector = Collector(DAY, tmp_path)
    _drain_live_tape(collector, tape)
    collector.flush()
    rows = [json.loads(line) for line in (tmp_path / "spool" / DAY / "events.jsonl").read_text().splitlines()]
    kinds = {row["kind"] for row in rows}
    assert "option" in kinds
    assert "dark" in kinds
    collector.heartbeat()
    beat = json.loads((tmp_path / "health" / "collector.json").read_text())
    assert beat["option_age_ms"] is not None
    assert beat["dark_age_ms"] is not None
    assert "option_error" in beat and "dark_error" in beat
    assert "rate_limited" in beat and "error" in beat


def test_watchlist_file_change_reaches_collector(tmp_path, monkeypatch):
    from quant_lab.kanpan_collector import _watch_names
    import live_window as lw

    path = tmp_path / "watchlist.json"
    path.write_text(json.dumps({"symbols": ["SPY", "QQQ"]}), encoding="utf-8")
    monkeypatch.setenv("LIVE_WINDOW_WATCHLIST_PATH", str(path))
    lw.reset_watchlist_cache()
    assert "SPY" in _watch_names()
    path.write_text(json.dumps({"symbols": ["NVDA", "TSLA"]}), encoding="utf-8")
    later = path.stat().st_mtime + 2
    os.utime(path, (later, later))
    names = _watch_names()
    assert "NVDA" in names
    assert "SPY" not in names


def test_open_peak_writes_json_file_apart_from_launcher_stdout(tmp_path):
    from kanpan_open_peak import main

    out = tmp_path / "peak.json"
    code = main(["--volume", "1", "--trades", "200", "--port", "18782", "--seconds", "8", "--out", str(out)])
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert "stalls_over_2s" in doc
    assert "health_ok" in doc
    assert code in (0, 1)


def test_trial_cleanup_does_not_match_live_8765_children():
    text = (ROOT / "windows" / "window-update.ps1").read_text(encoding="utf-8-sig")
    cleanup = next(line for line in text.splitlines() if "Stop-Process" in line and "$app.new" in line)
    assert "--out" in text
    assert '`" $peakOut`"' not in text and '"`"$peakOut`""' not in text
    assert "$null = $p.Handle" in text
    assert "$app.new" in cleanup
    assert "kanpan-role" not in cleanup
    live = r'C:\sqrc\window-venv\Scripts\python.exe -m quant_lab.kanpan_ui --kanpan-role ui --kanpan-app C:\sqrc\window --port 8765'
    trial_cmd = r'C:\sqrc\window-venv\Scripts\python.exe -m quant_lab.kanpan_ui --kanpan-role ui --kanpan-app C:\sqrc\window.new --port 8766'
    app_new = r"C:\sqrc\window.new"
    assert app_new not in live
    assert app_new in trial_cmd


def test_card_and_dark_routes_use_integer_ids_from_real_rows(tmp_path, monkeypatch):
    monkeypatch.setenv("SQRC_KANPAN_DATA", str(tmp_path))
    from quant_lab.kanpan_compute import build_snapshot
    from quant_lab.kanpan_direction import classify_dark, classify_option
    from quant_lab.kanpan_store import connect, upsert_dark, upsert_option

    conn = connect(DAY, tmp_path)
    try:
        upsert_option(conn, classify_option({
            "event_key": "opt-1", "symbol": "SPY261231C00600000", "underlying": "SPY",
            "price": 5.0, "size": 4000, "premium": 2_000_000, "ns": 1_000_200_000,
            "bid": 4.8, "ask": 5.0, "quote_ts": 1_000_000_000, "right": "C",
        }))
        upsert_dark(conn, classify_dark({
            "event_key": "dark-1", "symbol": "SPY", "ticker": "SPY",
            "price": 500.35, "size": 4000, "money": 2_001_400, "ns": 1_000_200_000,
            "bid": 500.0, "ask": 500.4, "quote_ts": 1_000_000_000,
        }))
        snap = build_snapshot(conn, DAY, shed=False)
    finally:
        conn.close()
    option_id = snap["options"][0]["id"]
    dark_id = snap["dark"][0]["id"]
    assert isinstance(option_id, int) and option_id > 0
    assert isinstance(dark_id, int) and dark_id > 0
    source = SnapshotSource(tmp_path, DAY)
    source._snap = snap
    card = source.card(option_id)
    assert "error" not in card
    assert card["id"] == option_id
    assert "SPY" in source.dark_ticket(dark_id)
    # A string event key must not raise.
    assert "error" in source.card(option_id + 99)


def test_window_script_waits_for_demo_data():
    text = (ROOT / "windows" / "window.ps1").read_text(encoding="utf-8-sig")
    assert "/data" in text
    assert "options" in text and "dark" in text
    raw = (ROOT / "windows" / "window.ps1").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")


def test_real_tape_quotes_classify_option_and_dark(tmp_path, monkeypatch):
    from quant_lab import live_tape as lt
    from quant_lab.kanpan_collector import _drain_live_tape
    from quant_lab.kanpan_direction import classify_dark, classify_option

    monkeypatch.setenv("SQRC_KANPAN_DATA", str(tmp_path))
    tape = lt.Tape(["SPY"])
    tape.set_watchlist(["SPY"])
    ns = 1_798_000_000_000_000_000
    tape.options.add([
        (("SPY261231C00600000", ns, 5.0, 4000), {
            "ns": ns, "ticker": "SPY", "symbol": "SPY261231C00600000", "right": "C",
            "price": 5.0, "size": 4000, "money": 2_000_000, "multi": False,
            "q": [4.8, 5.0, ns - 200_000_000], "quote_ts": ns - 200_000_000,
        }),
    ])
    tape.dark.add([
        (("SPY", ns + 1, 500.35, 4000), {
            "ns": ns + 1, "ticker": "SPY", "symbol": "SPY", "price": 500.35, "size": 4000,
            "money": 2_001_400, "q": [500.0, 500.4, ns - 100_000_000], "quote_ts": ns - 100_000_000,
        }),
    ])
    collector = Collector(DAY, tmp_path)
    _drain_live_tape(collector, tape)
    # Quote arrives after the trade was first seen. The update must be forwarded.
    option = tape.options.all()[0]
    option["q"] = [4.8, 5.0, ns - 200_000_000]
    option["quote_ts"] = ns - 200_000_000
    _drain_live_tape(collector, tape)
    collector.flush()
    rows = [json.loads(line) for line in (tmp_path / "spool" / DAY / "events.jsonl").read_text().splitlines()]
    option_row = next(row for row in rows if row["kind"] == "option")
    dark_row = next(row for row in rows if row["kind"] == "dark")
    assert option_row["bid"] == 4.8 and option_row["ask"] == 5.0
    assert dark_row["bid"] == 500.0 and dark_row["ask"] == 500.4
    assert classify_option(option_row)["direction"] == "BULL"
    assert classify_dark(dark_row)["direction"] == "BUY"


def test_all_large_dark_prints_stay_visible_with_labels():
    import live_window as lw

    rows = []
    for i in range(165):
        kind = i % 4
        price = {0: 500.35, 1: 500.05, 2: 500.2, 3: 500.2}[kind]
        row = {
            "id": i + 1, "ticker": "SPY", "money": 1_500_000, "price": price, "size": 3000,
            "ns": 1_000_200_000 + i, "bid": 500.0, "ask": 500.4, "quote_ts": 1_000_000_000,
        }
        if kind == 3:
            row["bid"] = None
            row["ask"] = None
        rows.append(row)
    source = SnapshotSource(None, DAY)
    source._snap = {"day": DAY, "options": [], "dark": rows, "dark_total": [], "option_total": [], "gex_walls": {}}
    source.dark.rows = rows
    payload = lw.live_state_payload(source)
    assert len(payload["dark"]) == 165
    labels = {(row.get("dark") or {}).get("badge") for row in payload["dark"]}
    assert {"BUY", "SELL", "MID", "?"} <= labels or {"BUY", "SELL", "?"} <= labels
    assert payload["dark_total"]
    assert sum(int(item.get("n") or 0) for item in payload["dark_total"]) == 165


def test_children_exit_when_launcher_is_killed(tmp_path):
    import signal
    import subprocess
    import urllib.request

    env = os.environ.copy()
    env["SQRC_KANPAN_DATA"] = str(tmp_path)
    env["CRYPTO_RECORDER"] = "0"
    feed = tmp_path / "feed.jsonl"
    feed.write_text("", encoding="utf-8")
    port = 18784
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "scripts" / "kanpan_launcher.py"), "--day", DAY, "--port", str(port),
         "--root", str(tmp_path), "--feed", str(feed)],
        cwd=str(ROOT), env=env,
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.time() + 15
    up = False
    while time.time() < deadline:
        try:
            opener.open(f"http://127.0.0.1:{port}/data", timeout=1).read()
            up = True
            break
        except Exception:
            time.sleep(0.2)
    assert up
    tree = json.loads((tmp_path / "health" / "tree.json").read_text())
    child_pids = [int(tree["pids"][role]) for role in ("collector", "compute", "ui")]
    os.kill(proc.pid, signal.SIGKILL)
    proc.wait(timeout=5)
    deadline = time.time() + 5
    while time.time() < deadline and any(process_alive(pid) for pid in child_pids):
        time.sleep(0.1)
    assert not any(process_alive(pid) for pid in child_pids)
    try:
        opener.open(f"http://127.0.0.1:{port}/data", timeout=1).read()
        alive = True
    except Exception:
        alive = False
    assert not alive


def test_windows_job_kills_children_when_launcher_handle_closes():
    text = (ROOT / "quant_lab" / "kanpan_runtime.py").read_text(encoding="utf-8")
    assert "KILL_ON_JOB_CLOSE" in text or "0x2000" in text
    assert "AssignProcessToJobObject" in text
    launcher = (ROOT / "scripts" / "kanpan_launcher.py").read_text(encoding="utf-8")
    assert "create_kill_job" in launcher
    assert "SQRC_KANPAN_PARENT_PID" in launcher


def test_split_dark_totals_follow_final_labels():
    import live_window as lw

    rows = []
    base = 1_798_556_400_000_000_000  # 2026-12-29 10:00 ET
    specs = [("BUY", 500.35, 2_000_000), ("SELL", 500.05, 3_000_000), ("MID", 500.2, 4_000_000), ("?", None, 5_000_000)]
    for i, (label, price, money) in enumerate(specs):
        row = {
            "id": i + 1, "ticker": "SPY", "money": money, "price": price or 500.2, "size": 4000,
            "ns": base + i, "quote_ts": base + i - 200_000_000, "direction": label,
        }
        if price is not None:
            row["bid"], row["ask"] = 500.0, 500.4
        rows.append(row)
    source = SnapshotSource(None, DAY)
    source._snap = {"day": DAY, "options": [], "dark": rows, "dark_total": [], "option_total": [], "gex_walls": {}}
    source.dark.rows = rows
    payload = lw.live_state_payload(source)
    assert len(payload["dark"]) == 4
    sums = {"BUY": 0.0, "SELL": 0.0, "MID": 0.0, "?": 0.0}
    for row in payload["dark"]:
        front = (row.get("dpim") or {}).get("front") or (row.get("dark") or {}).get("badge") or "?"
        sums[front if front in sums else "?"] += float(row["money"])
        if front == "?":
            assert row.get("reason") and row.get("reason_zh")
            assert (row.get("dpim") or {}).get("reason_zh")
    total = payload["dark_total"][0]
    assert total["bull"] == sums["BUY"]
    assert total["bear"] == sums["SELL"]
    assert total["mid"] == sums["MID"]
    assert total["unk"] == sums["?"]


def test_split_mode_overlays_after_close_dpim_labels(tmp_path, monkeypatch):
    import urllib.request
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from quant_lab.dpim_labels import merge_labels, print_key

    day = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
    ns = int(datetime.now(ZoneInfo("America/New_York")).timestamp() * 1_000_000_000)
    feed = tmp_path / "feed.jsonl"
    trade = {
        "kind": "dark", "symbol": "SPY", "ticker": "SPY", "price": 500.2, "size": 4000,
        "money": 2_000_800, "ns": ns, "time": ns, "trade_id": "split-dark-1",
    }
    feed.write_text(json.dumps(trade) + "\n", encoding="utf-8")
    labels = tmp_path / "dpim_labels"
    env = os.environ.copy()
    env["SQRC_KANPAN_DATA"] = str(tmp_path)
    env["SQRC_DPIM_LABELS"] = str(labels)
    env["CRYPTO_RECORDER"] = "0"
    env["SQRC_KANPAN_REPLAY"] = "1"
    port = 18811
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "scripts" / "kanpan_launcher.py"), "--day", day, "--port", str(port),
         "--root", str(tmp_path), "--feed", str(feed)],
        cwd=str(ROOT), env=env,
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def get(path):
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers={"Host": f"127.0.0.1:{port}"})
        with opener.open(req, timeout=3) as resp:
            return json.loads(resp.read())

    try:
        row = None
        deadline = time.time() + 15
        while time.time() < deadline:
            try:
                doc = get("/data")
                if doc.get("dark"):
                    row = doc["dark"][0]
                    break
            except Exception:
                time.sleep(0.2)
        assert row is not None
        assert (row.get("dpim") or {}).get("front") == "?"
        assert row.get("reason_zh") and (row.get("dpim") or {}).get("reason_zh")
        label = {
            "ticker": "SPY", "ns": row["ns"], "price": row["price"], "size": row["size"],
            "trade_id": row.get("trade_id") or "split-dark-1",
            "front": "BUY", "grade": "A", "reason": "at_ask", "reason_zh": "卖价成交",
        }
        label["key"] = print_key(label)
        merge_labels(labels, day, [label])
        hit = None
        deadline = time.time() + 8
        while time.time() < deadline:
            doc = get("/data")
            hit = (doc.get("dark") or [None])[0]
            if hit and (hit.get("dpim") or {}).get("source") == "after_close":
                break
            time.sleep(0.3)
        assert hit["dpim"]["front"] == "BUY"
        assert hit["dpim"]["reason_zh"] == "卖价成交"
        hist = get(f"/api/history?day={day}")
        hist_row = (hist.get("dark") or [None])[0]
        assert hist_row and hist_row["dpim"]["front"] == "BUY"
        agg = get(f"/api/dpim/agg?day={day}")
        assert agg.get("day") == day and "rows" in agg
        # A different trade_id must not take this label.
        other = dict(label)
        other["trade_id"] = "other-trade"
        other["key"] = print_key(other)
        other["front"] = "SELL"
        merge_labels(labels, day, [other])
        time.sleep(1.0)
        again = get("/data")["dark"][0]
        assert again["dpim"]["front"] == "BUY"
    finally:
        stop = tmp_path / "health" / "stop"
        stop.parent.mkdir(parents=True, exist_ok=True)
        stop.write_text("stop", encoding="utf-8")
        try:
            proc.wait(timeout=8)
        except Exception:
            proc.terminate()


def test_open_peak_startup_delay_is_not_a_stall():
    text = (ROOT / "scripts" / "kanpan_open_peak.py").read_text(encoding="utf-8")
    assert "startup_gaps_over_2s" in text
    assert "post_ready_stalls_s" in text
    assert "not result.get(\"ready\")" in text
    assert "After ready, a gap over 2s is a real UI stall and fails." in text
    update = (ROOT / "windows" / "window-update.ps1").read_text(encoding="utf-8-sig")
    assert "startup_wait_s=" in update
    assert "[bool]$peak.ready" in update
    assert "STARTUP_WAIT_LIMIT_S" in text
    assert "MIN_POLL_AFTER_READY_S" in text
    assert "BURST_CLIENTS = 30" in text
    assert "Remove-Item $peakOut" in update
    assert "burst_max_ms" in update
    assert "history_burst_ok" in update


def test_update_trial_keeps_a_bad_version_and_reads_exit_code():
    text = (ROOT / "windows" / "window-update.ps1").read_text(encoding="utf-8-sig")
    assert "$null = $p.Handle" in text
    assert '"--out", $peakOut' in text
    assert "新版试开失败，继续用旧版 [keep]" in text
    workflow = (ROOT / ".github" / "workflows" / "windows-window-test.yml").read_text(encoding="utf-8")
    assert "-Break" in workflow
    assert "keep" in workflow


def test_rss_mb_is_measured():
    from quant_lab.kanpan_runtime import rss_mb
    got = rss_mb()
    assert got is not None and got > 0


def test_collector_heartbeat_keeps_writing_during_replay(tmp_path):
    import threading
    from quant_lab.kanpan_collector import run_collector
    from quant_lab.kanpan_runtime import read_heartbeat

    feed = tmp_path / "feed.jsonl"
    lines = []
    for i in range(4000):
        lines.append(json.dumps({
            "kind": "trade", "symbol": "SPY261231C00600000", "underlying": "SPY",
            "price": 5.0, "size": 2200, "premium": 1_100_000, "time": i + 1, "trade_id": f"hb-{i}",
        }))
    feed.write_text("\n".join(lines) + "\n", encoding="utf-8")
    stop = tmp_path / "health" / "stop"
    thread = threading.Thread(target=run_collector, args=(DAY, str(feed), str(tmp_path), str(stop)), daemon=True)
    thread.start()
    first = None
    deadline = time.time() + 4
    while time.time() < deadline:
        doc = read_heartbeat("collector", tmp_path)
        if doc and doc.get("ts"):
            if first is None:
                first = float(doc["ts"])
            elif float(doc["ts"]) > first + 0.4:
                break
        time.sleep(0.1)
    stop.parent.mkdir(parents=True, exist_ok=True)
    stop.write_text("stop", encoding="utf-8")
    thread.join(timeout=8)
    assert first is not None
    doc = read_heartbeat("collector", tmp_path)
    assert doc and float(doc["ts"]) > first


def test_history_reads_sidecars_when_ocim01_and_quotes_are_empty(tmp_path, monkeypatch):
    """Real layout: dark jsonl and nbbo large orders, with ocim01 and nbbo_quotes empty."""
    import live_window as lw

    root = tmp_path / "live_window"
    for name in ("dark", "dark_dir", "nbbo", "dpim_labels", "dpim_store", "oi", "ocim01", "nbbo_quotes"):
        (root / name).mkdir(parents=True)
    day = "2026-12-31"
    (root / "dark" / f"{day}.jsonl").write_text(
        json.dumps({"ticker": "SPY", "ns": 1_798_740_000_000_000_000, "price": 500.0, "size": 4000,
                    "money": 2_000_000, "time": "10:00:00", "trade_id": "d1"}) + "\n",
        encoding="utf-8",
    )
    (root / "nbbo" / f"{day}.jsonl").write_text(
        json.dumps({"symbol": "SPY261231C00600000", "ns": 1_798_740_000_000_000_000, "price": 5.0, "size": 400,
                    "premium": 1_100_000, "size": 2200, "bid": 4.8, "ask": 5.0, "quote_ts": 1_798_739_999_000_000_000}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("SQRC_KANPAN_DATA", str(root))
    lw.reset_history_cache()
    source = SnapshotSource(root, "2027-01-01")
    from quant_lab import live_tape as lt

    split = lw.history_payload(source, day)
    mono_tape = lt.Tape(lw.dark_names())
    mono_tape.set_watchlist(lw.current_watchlist())
    mono_tape.nbbo_dir = root / "nbbo"
    mono_tape.dark_dir = root / "dark"
    mono_tape.ocim01_dir = root / "ocim01"
    mono = lw.history_payload(mono_tape, day)
    assert len(split.get("dark") or []) == len(mono.get("dark") or []) >= 1
    assert len(split.get("options") or []) == len(mono.get("options") or []) >= 1


def test_collector_crash_is_written_to_a_log(tmp_path, monkeypatch):
    from quant_lab import kanpan_collector as kc

    monkeypatch.delenv("SQRC_KANPAN_DATA", raising=False)
    monkeypatch.setattr(kc, "run_collector", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    try:
        kc.main(["--day", DAY, "--root", str(tmp_path)])
    except RuntimeError:
        pass
    log = tmp_path / "data" / "live_window" / "health" / "collector-error.log"
    assert log.is_file() and "boom" in log.read_text(encoding="utf-8")


def test_holiday_split_falls_back_to_last_trading_day(tmp_path, monkeypatch):
    from quant_lab.kanpan_compute import build_snapshot, _write_snapshot
    from quant_lab.kanpan_store import connect, upsert_dark
    from quant_lab.kanpan_runtime import snapshot_path

    monkeypatch.setenv("SQRC_KANPAN_DATA", str(tmp_path))
    monkeypatch.setenv("SQRC_ALPACA_TIER", "free")
    prev = "2026-12-31"
    conn = connect(prev, tmp_path)
    upsert_dark(conn, {
        "event_key": "dark|SPY|1|500|2000", "symbol": "SPY", "ticker": "SPY",
        "ts_ns": 1, "ns": 1, "price": 500.0, "size": 2000, "money": 1_000_000,
        "direction": "BUY",
    })
    conn.close()
    today = connect("2027-01-01", tmp_path)
    _write_snapshot(today, "2027-01-01", tmp_path, shed=False)
    today.close()
    doc = json.loads(snapshot_path(tmp_path).read_text(encoding="utf-8"))
    assert doc["day"] == "2027-01-01"
    assert doc["dark_fallback_day"] == prev
    assert doc["dark_count"] >= 1
    assert "免费档" in str(doc["feed_status"])
    assert build_snapshot  # imported for the snapshot builder under test


def test_holiday_fallback_reads_dark_sidecar_without_sqlite(tmp_path, monkeypatch):
    from quant_lab.kanpan_compute import _write_snapshot
    from quant_lab.kanpan_store import connect
    from quant_lab.kanpan_runtime import snapshot_path

    monkeypatch.setenv("SQRC_KANPAN_DATA", str(tmp_path))
    monkeypatch.setenv("SQRC_ALPACA_TIER", "free")
    (tmp_path / "dark").mkdir()
    (tmp_path / "dark" / "2026-12-31.jsonl").write_text(
        json.dumps({"ticker": "SPY", "ns": 2, "price": 500.0, "size": 4000, "money": 2_000_000}) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "nbbo").mkdir()
    (tmp_path / "nbbo" / "2026-12-31.jsonl").write_text(
        json.dumps({"symbol": "SPY261231C00600000", "ns": 3, "price": 5.0, "size": 2200, "premium": 1_100_000}) + "\n",
        encoding="utf-8",
    )
    today = connect("2027-01-01", tmp_path)
    _write_snapshot(today, "2027-01-01", tmp_path, shed=False)
    today.close()
    doc = json.loads(snapshot_path(tmp_path).read_text(encoding="utf-8"))
    assert doc["dark_fallback_day"] == "2026-12-31"
    assert doc["option_fallback_day"] == "2026-12-31"
    assert doc["dark_count"] >= 1
    assert doc["option_count"] >= 1
    assert "免费档" in str(doc["feed_status"])


def test_past_day_history_burst_builds_once(monkeypatch):
    import live_window as lw

    lw.reset_history_cache()
    calls = {"n": 0}

    def slow(source, day):
        calls["n"] += 1
        time.sleep(0.2)
        return {"history": True, "history_day": day, "options": [], "dark": []}

    monkeypatch.setattr(lw, "history_payload", slow)
    monkeypatch.setattr(lw, "_history_file_stamp", lambda day: ("stamp",))
    source = SnapshotSource(None, DAY)
    results = []

    def one():
        results.append(lw.history_response_bytes(source, "2026-12-24"))

    threads = [__import__("threading").Thread(target=one) for _ in range(10)]
    started = time.time()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=3)
    deadline = time.time() + 2
    while calls["n"] < 1 and time.time() < deadline:
        time.sleep(0.05)
    assert calls["n"] == 1
    assert len(results) == 10
    assert time.time() - started < 2
    assert all(code == 200 for code, _body in results)


def test_collector_counts_a_full_outbound_queue(tmp_path):
    import queue
    collector = Collector(DAY, tmp_path)
    collector.out = queue.Queue(maxsize=1)
    collector.out.put_nowait({"kind": "option"})
    row = {
        "kind": "trade", "symbol": "SPY261231C00600000", "underlying": "SPY",
        "price": 5.0, "size": 2200, "premium": 1_100_000, "time": 1, "trade_id": "drop-1",
    }
    assert collector.on_trade(row) is not None
    assert collector.dropped_trades == 1
    assert collector.persisted == 1


def test_split_history_today_reuses_a_short_cache(tmp_path, monkeypatch):
    import live_window as lw
    from quant_lab.kanpan_runtime import snapshot_path

    root = tmp_path / "data"
    snap = snapshot_path(root)
    snap.parent.mkdir(parents=True, exist_ok=True)
    snap.write_text(json.dumps({
        "day": DAY, "option_day": DAY, "now": "10:00:00", "options": [], "dark": [],
        "option_count": 0, "dark_count": 0, "feed_status": {},
    }), encoding="utf-8")
    source = SnapshotSource(root, DAY)
    source.refresh()
    lw.reset_history_cache()
    calls = {"n": 0}
    real = lw.live_state_payload

    def wrapped(src):
        calls["n"] += 1
        return real(src)

    monkeypatch.setattr(lw, "live_state_payload", wrapped)
    first = lw.history_payload(source, DAY)
    second = lw.history_payload(source, DAY)
    assert first["history_day"] == DAY and second["history"] is True
    assert calls["n"] <= 1


def test_real_size_past_day_history_burst_stays_under_two_seconds(tmp_path, monkeypatch):
    import threading
    import live_window as lw

    root = tmp_path / "live_window"
    for name in ("dark", "nbbo", "ocim01", "nbbo_quotes", "dpim_labels"):
        (root / name).mkdir(parents=True)
    day = "2026-12-31"
    dark_lines = []
    for i in range(3527):
        dark_lines.append(json.dumps({
            "ticker": "SPY", "ns": 1_798_740_000_000_000_000 + i, "price": 500.0, "size": 4000,
            "money": 2_000_000, "time": "10:00:00", "trade_id": f"d{i}",
        }))
    (root / "dark" / f"{day}.jsonl").write_text("\n".join(dark_lines) + "\n", encoding="utf-8")
    opt_lines = []
    for i in range(2195):
        opt_lines.append(json.dumps({
            "symbol": "SPY261231C00600000", "ns": 1_798_740_000_000_000_000 + i, "price": 5.0,
            "size": 2200, "premium": 1_100_000, "bid": 4.8, "ask": 5.0,
            "quote_ts": 1_798_739_999_000_000_000 + i,
        }))
    (root / "nbbo" / f"{day}.jsonl").write_text("\n".join(opt_lines) + "\n", encoding="utf-8")
    monkeypatch.setenv("SQRC_KANPAN_DATA", str(root))
    lw.reset_history_cache()
    source = SnapshotSource(root, "2027-01-01")
    cold_started = time.time()
    data_ms = []

    def read_data():
        t0 = time.time()
        lw.live_state_bytes(source)
        data_ms.append((time.time() - t0) * 1000)

    reader = threading.Thread(target=read_data)
    reader.start()
    t_req = time.time()
    code, body = lw.history_response_bytes(source, day)
    assert (time.time() - t_req) < 2
    reader.join(timeout=2)
    assert code == 200
    deadline = time.time() + 20
    while time.time() < deadline:
        hit = lw._hist_byte_cache.get(day)
        if hit and hit.get("ready"):
            body = hit["body"]
            break
        time.sleep(0.05)
    payload = json.loads(body)
    assert len(payload.get("options") or []) >= 2000
    assert len(payload.get("dark") or []) >= 3000
    assert len(body) > 1_000_000
    assert data_ms and data_ms[0] < 2000
    results = []

    def one():
        t0 = time.time()
        got = lw.history_response_bytes(source, day)
        results.append((got[0], (time.time() - t0) * 1000, len(got[1])))

    threads = [threading.Thread(target=one) for _ in range(10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=2)
    assert len(results) == 10
    assert all(code == 200 and ms < 2000 and size == len(body) for code, ms, size in results)
    assert time.time() - cold_started < 30


def test_collector_survives_missing_console(tmp_path):
    env = os.environ.copy()
    env["SQRC_KANPAN_DATA"] = str(tmp_path)
    env["SQRC_KANPAN_REPLAY"] = "1"
    feed = tmp_path / "feed.jsonl"
    feed.write_text("", encoding="utf-8")
    stop = tmp_path / "health" / "stop"
    proc = subprocess.Popen(
        [sys.executable, "-m", "quant_lab.kanpan_collector", "--day", DAY, "--feed", str(feed),
         "--root", str(tmp_path), "--stop-file", str(stop), "--kanpan-role", "collector"],
        cwd=str(ROOT), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.time() + 4
        doc = None
        while time.time() < deadline:
            path = tmp_path / "health" / "collector.json"
            if path.is_file():
                doc = json.loads(path.read_text(encoding="utf-8"))
                if doc.get("ts"):
                    break
            time.sleep(0.1)
        assert proc.poll() is None
        assert doc and doc.get("rss_mb")
    finally:
        stop.parent.mkdir(parents=True, exist_ok=True)
        stop.write_text("stop", encoding="utf-8")
        proc.wait(timeout=5)


def test_health_shows_collector_crash_reason(tmp_path, monkeypatch):
    monkeypatch.setenv("SQRC_KANPAN_DATA", str(tmp_path))
    health = tmp_path / "health"
    health.mkdir()
    (health / "collector-error.log").write_text("RuntimeError: boom\n", encoding="utf-8")
    source = SnapshotSource(tmp_path, DAY)
    got = source.stream_health()
    assert got["ok"] is False
    assert "boom" in got["page_error"]


def test_option_rows_are_ready_before_chain_scan():
    from quant_lab import live_tape as lt

    tape = lt.Tape(["SPY"])
    tape.opt_day = DAY
    tape._option_index_ok = True
    tape._opt_load_day = None
    state = tape.state()
    assert state["option_ready"] is True
    tape._option_index_ok = False
    tape.opt_day = None
    assert tape.state()["option_ready"] is True
    tape._opt_load_day = DAY
    assert tape.state()["option_ready"] is False


def test_closed_startup_rebuilds_options_from_nbbo(tmp_path, monkeypatch):
    from quant_lab import live_tape as lt

    day = "2026-12-31"
    nbbo = tmp_path / "nbbo"
    nbbo.mkdir()
    (nbbo / f"{day}.jsonl").write_text(json.dumps({
        "symbol": "SPY261231C00600000", "ns": 1_798_740_000_000_000_000, "price": 5.0,
        "size": 2200, "premium": 1_100_000, "bid": 4.8, "ask": 5.0,
        "quote_ts": 1_798_739_999_000_000_000,
    }) + "\n", encoding="utf-8")
    tape = lt.Tape(["SPY"])
    tape.set_watchlist(["SPY"])
    tape.nbbo_dir = nbbo
    tape.ocim01_dir = tmp_path / "ocim01"
    tape.replay_history = False
    tape.opt_day = day
    monkeypatch.setattr(tape, "option_live", lambda: False)
    monkeypatch.setattr(tape, "active", lambda: False)
    tape.startup_reconcile()
    assert len(tape.options.all()) >= 1
    tape.combine()
    assert tape.orders


def test_closed_hour_shard_is_not_rewritten_when_unchanged(tmp_path):
    from quant_lab.live_record_io import write_day_records

    day = "2026-12-31"
    row = {
        "symbol": "SPY261231C00600000", "ns": 1_798_740_000_000_000_000, "price": 5.0,
        "size": 2200, "trade_id": "same-1",
    }
    write_day_records(tmp_path, day, [row])
    hour_dir = tmp_path / day
    files = [path for path in hour_dir.iterdir() if path.name[:2].isdigit()]
    assert files
    before = {path.name: (path.stat().st_mtime_ns, path.stat().st_size) for path in files}
    time.sleep(0.05)
    write_day_records(tmp_path, day, [row])
    after = {path.name: (path.stat().st_mtime_ns, path.stat().st_size) for path in files if path.exists()}
    assert after == before


def test_option_flow_cache_cleanup_copies_keys():
    text = (ROOT / "scripts" / "live_window.py").read_text(encoding="utf-8")
    block = text.split("def attach_flow_views", 1)[1].split("def _ensure_unknown_reason", 1)[0]
    assert "_option_flow_lock" in block
    assert "list(cache)" in block


def test_real_hourly_layout_restores_full_day_and_dark_labels(tmp_path, monkeypatch):
    """PC layout: hourly shards, HH:MM:SS times, dpim labels, empty ocim01 and nbbo_quotes."""
    import live_window as lw
    from quant_lab.dpim_labels import print_key
    from quant_lab.kanpan_collector import Collector
    from quant_lab.kanpan_compute import _write_snapshot
    from quant_lab.kanpan_runtime import snapshot_path
    from quant_lab.kanpan_store import connect
    from quant_lab.live_record_io import write_day_records

    root = tmp_path / "live_window"
    for name in ("dark", "dark_dir", "nbbo", "dpim_labels", "dpim_store", "oi", "ocim01", "nbbo_quotes"):
        (root / name).mkdir(parents=True)
    day = "2026-12-31"
    dark_rows = []
    for i in range(3527):
        hour = 9 + (i % 8)
        ns = 1_798_718_400_000_000_000 + i * 1_000_000_000
        dark_rows.append({
            "ticker": "SPY", "ns": ns, "time": f"{hour:02d}:15:30", "price": 500.0, "size": 4000,
            "money": 2_000_000, "trade_id": f"d{i}", "side": "buy" if i % 2 == 0 else "sell",
            "bid": 499.9, "ask": 500.1, "quote_ts": ns - 100_000_000,
        })
    write_day_records(root / "dark", day, dark_rows)
    labels = []
    for row in dark_rows:
        labels.append({"key": print_key(row), "ticker": "SPY", "ns": row["ns"], "price": row["price"],
                       "size": row["size"], "trade_id": row["trade_id"], "front": "BUY" if row["side"] == "buy" else "SELL"})
    (root / "dpim_labels" / f"{day}.jsonl").write_text(
        "\n".join(json.dumps(row) for row in labels) + "\n", encoding="utf-8",
    )
    opt_rows = []
    for i in range(2195):
        hour = 9 + (i % 8)
        ns = 1_798_718_400_000_000_000 + i * 1_000_000_000
        opt_rows.append({
            "schema": "sqrc-nbbo-v1", "symbol": "SPY261231C00600000", "ns": ns, "price": 5.0,
            "size": 2200, "premium": 1_100_000, "bid": 4.8, "ask": 5.0, "quote_ts": ns - 100_000_000,
            "time": f"{hour:02d}:20:00",
        })
    write_day_records(root / "nbbo", day, opt_rows)
    monkeypatch.setenv("SQRC_KANPAN_DATA", str(root))
    monkeypatch.setenv("SQRC_ALPACA_TIER", "free")
    lw.reset_history_cache()
    source = SnapshotSource(root, "2027-01-01")
    hist = lw.history_payload(source, day)
    assert len(hist.get("options") or []) == 2195
    assert len(hist.get("dark") or []) == 3527
    fronts = {str((row.get("dpim") or {}).get("front") or row.get("direction") or "?") for row in hist.get("dark") or []}
    assert "BUY" in fronts and "SELL" in fronts
    days = lw.list_history_days(source)
    assert day in days
    today = connect("2027-01-01", root)
    _write_snapshot(today, "2027-01-01", root, shed=False)
    today.close()
    doc = json.loads(snapshot_path(root).read_text(encoding="utf-8"))
    assert doc["option_count"] == 2195
    assert doc["dark_count"] == 3527
    collector = Collector(day, root)
    saved = collector.on_dark({"ticker": "SPY", "time": "19:55:30", "price": 500.0, "size": 4000, "money": 2_000_000})
    assert saved and saved["ns"] > 10**12


def test_after_close_dry_run_prints_progress(tmp_path, capsys):
    import after_close_reconcile as acr

    class _Adapter:
        def historical_trades(self, *a, **k):
            return []

        def historical_quotes(self, *a, **k):
            return []

    (tmp_path / "nbbo" / "2026-12-31").mkdir(parents=True)
    (tmp_path / "nbbo" / "2026-12-31" / "10.jsonl").write_text(
        json.dumps({"symbol": "SPY261231C00600000", "ns": 1, "price": 5, "size": 2200}) + "\n",
        encoding="utf-8",
    )
    acr.reconcile_day("2026-12-31", tmp_path, ["SPY"], adapter=_Adapter(), dry_run=True)
    out = capsys.readouterr().out
    assert "after-close reconcile" in out
    assert "nbbo" in out


def test_private_archive_fills_afternoon_missing_from_local_shards(tmp_path, monkeypatch):
    """Local nbbo only has the morning. The private archive has the full day."""
    import io
    import live_window as lw
    import pandas as pd

    root = tmp_path / "live_window"
    for name in ("dark", "nbbo", "dpim_labels", "ocim01", "nbbo_quotes"):
        (root / name).mkdir(parents=True)
    day = "2026-12-31"
    morning_ns = 1_798_727_492_000_000_000  # 09:31:32 ET
    afternoon_ns = 1_798_747_200_000_000_000  # 14:40 ET
    (root / "nbbo" / day).mkdir()
    (root / "nbbo" / day / "09.jsonl").write_text(json.dumps({
        "symbol": "SPY261231C00600000", "ns": morning_ns, "price": 5.0, "size": 2200,
        "premium": 1_100_000, "bid": 4.8, "ask": 5.0, "quote_ts": morning_ns - 100_000_000,
    }) + "\n", encoding="utf-8")
    archive = pd.DataFrame([
        {"代码": "SPY", "合约": "SPY261231C00600000", "时间": "09:31:32", "价格": 5.0, "张数": 2200,
         "成交额": 1_100_000, "条件码": "", "组合单": "否", "成交方式": "", "推断方向": "主动买", "买价": 4.8, "卖价": 5.0},
        {"代码": "SPY", "合约": "SPY261231C00600000", "时间": "14:40:00", "价格": 5.2, "张数": 2200,
         "成交额": 1_144_000, "条件码": "", "组合单": "否", "成交方式": "", "推断方向": "主动买", "买价": 5.0, "卖价": 5.2},
    ])
    buf = io.BytesIO()
    archive.to_csv(buf, index=False)
    raw = buf.getvalue()

    def fake_attach(tape):
        tape.archive = lambda box, want: raw if box == "option_trades" and str(want)[:10] == day else None
        tape.archive_list = lambda box: [day]

    monkeypatch.setattr(lw, "attach_private_archive", fake_attach)
    monkeypatch.setenv("SQRC_KANPAN_DATA", str(root))
    lw.reset_history_cache()
    source = SnapshotSource(root, "2027-01-02")
    hist = lw.history_payload(source, day)
    times = sorted(str(row.get("time") or "") for row in hist.get("options") or [])
    assert any(stamp >= "14:00:00" for stamp in times), times
    assert len(hist.get("options") or []) == 2
    saved = list((root / "nbbo" / day).glob("*.jsonl*"))
    assert saved
    lw.reset_history_cache()
    source._snap = {"option_fallback_day": day, "dark_fallback_day": day, "options": [{}], "dark": []}
    lw.kick_history_fill(source, day)
    deadline = time.time() + 8
    while time.time() < deadline and not lw._data_fallback_bytes:
        time.sleep(0.05)
    assert lw._data_fallback_bytes
    shown = json.loads(lw._data_fallback_bytes)
    shown_times = [str(row.get("time") or "") for row in shown.get("options") or []]
    assert len(shown_times) == len(set(shown_times)) == 2
    assert any(stamp >= "14:00:00" for stamp in shown_times)
    log = (root / "health" / "history-fill.log").read_text(encoding="utf-8")
    assert "done 2026-12-31" in log
    # A later index write must not throw the finished cache away.
    (root / "index").mkdir(exist_ok=True)
    (root / "index" / f"{day}.sqlite").write_bytes(b"changed")
    code, body = lw.history_response_bytes(source, day)
    assert code == 200 and json.loads(body).get("options")


def test_history_http_returns_before_archive_sync(monkeypatch):
    import live_window as lw

    lw.reset_history_cache()

    def slow(source, day):
        time.sleep(3)
        return {"history": True, "history_day": day, "options": [{"time": "14:40:00"}], "dark": []}

    monkeypatch.setattr(lw, "history_payload", slow)
    monkeypatch.setattr(lw, "_history_file_stamp", lambda day: ("stamp",))
    source = SnapshotSource(None, "2027-01-02")
    started = time.time()
    samples = []
    for _ in range(8):
        t0 = time.time()
        code, body = lw.history_response_bytes(source, "2026-12-23")
        samples.append((time.time() - t0) * 1000)
        assert code == 200 and body
    samples.sort()
    assert samples[int(len(samples) * 0.95) - 1] < 2000
    assert time.time() - started < 2
    deadline = time.time() + 5
    ready = None
    while time.time() < deadline:
        hit = lw._hist_byte_cache.get("2026-12-23")
        if hit and hit.get("ready"):
            ready = json.loads(hit["body"])
            break
        time.sleep(0.05)
    assert ready and ready["options"]


def test_data_cache_concurrent_reads_stay_under_two_seconds(tmp_path, monkeypatch):
    import live_window as lw
    from quant_lab.kanpan_runtime import snapshot_path

    root = tmp_path / "trial-data-20270102"
    monkeypatch.setenv("SQRC_KANPAN_DATA", str(root))
    snapshot_path(root).parent.mkdir(parents=True)
    snapshot_path(root).write_text(json.dumps({
        "day": "2027-01-02", "option_fallback_day": "2026-12-31", "dark_fallback_day": "2026-12-31",
        "options": [{"time": "09:31:32", "ticker": "SPY"}], "dark": [], "option_count": 1,
    }), encoding="utf-8")
    lw.reset_history_cache()
    lw._publish_fallback_data("2026-12-31", {
        "day": "2026-12-31", "options": [{"time": "14:40:00", "ticker": "SPY", "money": 1_100_000}] * 800,
        "dark": [],
    })
    source = SnapshotSource(root, "2027-01-02")
    srv = lw.server(source, 0)
    threading = __import__("threading")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    import urllib.request
    url = f"http://127.0.0.1:{srv.server_port}/data"

    def burst(encoding):
        times = []

        def one():
            t0 = time.time()
            req = urllib.request.Request(url, headers={"Accept-Encoding": encoding})
            urllib.request.urlopen(req, timeout=3).read()
            times.append((time.time() - t0) * 1000)

        workers = [threading.Thread(target=one) for _ in range(20)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=3)
        times.sort()
        assert len(times) == 20
        assert times[int(len(times) * 0.95) - 1] < 2000

    burst("identity")
    burst("gzip")
    srv.shutdown()


def test_closed_day_page_switches_to_backfill_on_trial_layout(tmp_path, monkeypatch):
    """window data root, compute/snapshot.json, hourly shards, health log. Default /data must switch."""
    import io
    import urllib.request
    import live_window as lw
    import pandas as pd
    from quant_lab.kanpan_runtime import snapshot_path

    root = tmp_path / "trial-data-20270102"
    for name in ("dark", "nbbo", "nbbo_quotes", "ocim01", "compute", "health", "index"):
        (root / name).mkdir(parents=True)
    day = "2026-12-31"
    morning_ns = 1_798_727_492_000_000_000
    (root / "nbbo" / day).mkdir()
    (root / "nbbo" / day / "09.jsonl").write_text(json.dumps({
        "symbol": "SPY261231C00600000", "ns": morning_ns, "price": 5.0, "size": 2200,
        "premium": 1_100_000, "bid": 4.8, "ask": 5.0, "quote_ts": morning_ns - 100_000_000,
    }) + "\n", encoding="utf-8")
    (root / "dark" / day).mkdir()
    (root / "dark" / day / "09.jsonl").write_text(json.dumps({
        "ticker": "SPY", "ns": morning_ns, "time": "09:31:32", "price": 500.0, "size": 4000,
        "money": 2_000_000, "trade_id": "d1", "side": "buy",
    }) + "\n", encoding="utf-8")
    monkeypatch.setenv("SQRC_KANPAN_DATA", str(root))
    snapshot_path(root).parent.mkdir(parents=True, exist_ok=True)
    snapshot_path(root).write_text(json.dumps({
        "day": "2027-01-02", "option_day": "2027-01-02",
        "option_fallback_day": "", "dark_fallback_day": "",
        "options": [{"time": "09:31:32", "ticker": "SPY", "legs": [{"symbol": "SPY261231C00600000", "price": 5.0, "size": 2200}]}],
        "dark": [], "option_count": 1, "dark_count": 0,
    }), encoding="utf-8")
    archive = pd.DataFrame([
        {"代码": "SPY", "合约": "SPY261231C00600000", "时间": "09:31:32", "价格": 5.0, "张数": 2200,
         "成交额": 1_100_000, "条件码": "", "组合单": "否", "成交方式": "", "推断方向": "主动买", "买价": 4.8, "卖价": 5.0},
        {"代码": "SPY", "合约": "SPY261231C00600000", "时间": "14:40:00", "价格": 5.2, "张数": 2200,
         "成交额": 1_144_000, "条件码": "", "组合单": "否", "成交方式": "", "推断方向": "主动买", "买价": 5.0, "卖价": 5.2},
    ])
    buf = io.BytesIO()
    archive.to_csv(buf, index=False)
    raw = buf.getvalue()

    def fake_attach(tape):
        tape.archive = lambda box, want: raw if box == "option_trades" and str(want)[:10] == day else None
        tape.archive_list = lambda box: [day, "2026-12-30"]

    monkeypatch.setattr(lw, "attach_private_archive", fake_attach)
    lw.reset_history_cache()
    source = SnapshotSource(root, "2027-01-02")
    source._snap = {}
    srv = lw.server(source, 0)
    threading = __import__("threading")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}/data"
    first = json.loads(urllib.request.urlopen(url, timeout=3).read())
    assert first.get("option_count") in (1, 2)
    deadline = time.time() + 8
    shown = first
    while time.time() < deadline:
        shown = json.loads(urllib.request.urlopen(url, timeout=3).read())
        if int(shown.get("option_count") or 0) >= 2:
            break
        time.sleep(0.05)
    srv.shutdown()
    times = [str(row.get("time") or "") for row in shown.get("options") or []]
    assert shown.get("option_fallback_day") == day
    assert int(shown.get("option_count") or 0) == 2
    assert any(stamp >= "14:00:00" for stamp in times)
    assert lw._duplicate_order_count(shown.get("options") or []) == 0
    # A later history day must not replace the closed-day page.
    lw._hist_payload["2026-12-30"] = {"options": [{"time": "10:00:00"}], "dark": []}
    lw.kick_history_fill(source, "2026-12-30")
    time.sleep(0.2)
    again = lw.closed_day_data_bytes(source)
    assert again
    kept = json.loads(again)
    assert kept.get("option_fallback_day") == day
    assert int(kept.get("option_count") or 0) == 2
    log = (root / "health" / "history-fill.log").read_text(encoding="utf-8")
    assert "done 2026-12-31" in log
    assert "dup_orders=0" in log


def test_history_drops_whole_second_twin_of_millisecond_print(tmp_path, monkeypatch):
    import live_window as lw

    root = tmp_path / "live_window"
    for name in ("dark", "nbbo", "nbbo_quotes", "ocim01"):
        (root / name).mkdir(parents=True)
    day = "2026-12-31"
    base = 1_798_747_200_000_000_000  # 14:40:00 ET
    (root / "nbbo" / day).mkdir()
    rows = [
        {"symbol": "SPY261231C00600000", "ns": base, "price": 5.2, "size": 2200, "premium": 1_144_000,
         "bid": 5.0, "ask": 5.2, "quote_ts": base - 100_000_000},
        {"symbol": "SPY261231C00600000", "ns": base + 123_000_000, "price": 5.2, "size": 2200, "premium": 1_144_000,
         "bid": 5.0, "ask": 5.2, "quote_ts": base},
    ]
    (root / "nbbo" / day / "14.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8",
    )
    monkeypatch.setenv("SQRC_KANPAN_DATA", str(root))
    monkeypatch.setattr(lw, "attach_private_archive", lambda tape: None)
    lw.reset_history_cache()
    source = SnapshotSource(root, "2027-01-02")
    hist = lw.history_payload(source, day)
    assert len(hist.get("options") or []) == 1
    assert hist.get("option_count") == 1
    assert lw._duplicate_order_count(hist.get("options") or []) == 0


def test_history_keeps_distinct_nanosecond_prints_in_the_same_second(tmp_path, monkeypatch):
    import live_window as lw

    root = tmp_path / "live_window"
    for name in ("dark", "nbbo", "nbbo_quotes", "ocim01"):
        (root / name).mkdir(parents=True)
    day = "2026-12-31"
    base = 1_798_747_200_000_000_000
    (root / "nbbo" / day).mkdir()
    rows = [
        {"symbol": "SPY261231C00600000", "ns": base + 10_000_000, "price": 5.2, "size": 2200, "premium": 1_144_000,
         "bid": 5.0, "ask": 5.2, "quote_ts": base, "trade_id": "a"},
        {"symbol": "SPY261231C00600000", "ns": base + 20_000_000, "price": 5.2, "size": 2200, "premium": 1_144_000,
         "bid": 5.0, "ask": 5.2, "quote_ts": base, "trade_id": "b"},
    ]
    (root / "nbbo" / day / "14.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8",
    )
    monkeypatch.setenv("SQRC_KANPAN_DATA", str(root))
    monkeypatch.setattr(lw, "attach_private_archive", lambda tape: None)
    lw.reset_history_cache()
    source = SnapshotSource(root, "2027-01-02")
    hist = lw.history_payload(source, day)
    assert len(hist.get("options") or []) == 2
    assert hist.get("option_count") == 2
    assert lw._duplicate_order_count(hist.get("options") or []) == 0


def test_closed_session_day_marks_fallback_when_index_is_partial(tmp_path, monkeypatch):
    from quant_lab.kanpan_compute import _write_snapshot, connect
    from quant_lab.kanpan_runtime import snapshot_path

    root = tmp_path / "live_window"
    for name in ("dark", "nbbo", "nbbo_quotes", "ocim01", "compute", "index"):
        (root / name).mkdir(parents=True)
    day = "2026-12-31"
    ns = 1_798_727_492_000_000_000
    (root / "nbbo" / day).mkdir()
    (root / "nbbo" / day / "09.jsonl").write_text(json.dumps({
        "symbol": "SPY261231C00600000", "ns": ns, "price": 5.0, "size": 2200, "premium": 1_100_000,
        "bid": 4.8, "ask": 5.0, "quote_ts": ns - 100_000_000,
    }) + "\n", encoding="utf-8")
    monkeypatch.setenv("SQRC_KANPAN_DATA", str(root))
    monkeypatch.delenv("SQRC_KANPAN_REPLAY", raising=False)
    import quant_lab.kanpan_compute as kc
    kc._LAST_SNAP["key"] = None
    conn = connect(day, root)
    from quant_lab.kanpan_compute import migrate_jsonl
    migrate_jsonl(day, root, conn)
    _write_snapshot(conn, day, root, shed=False)
    conn.close()
    doc = json.loads(snapshot_path(root).read_text(encoding="utf-8"))
    assert doc["option_count"] >= 1
    assert doc["option_fallback_day"] == day


def test_saturday_default_data_matches_last_trading_day_history(tmp_path, monkeypatch):
    """At 2027-01-02 05:30 ET the default page must equal /api/history for 2026-12-31."""
    import io
    import urllib.request
    from datetime import datetime
    from zoneinfo import ZoneInfo
    import live_window as lw
    import pandas as pd
    from quant_lab.kanpan_runtime import snapshot_path

    root = tmp_path / "trial-data-20270102"
    for name in ("dark", "nbbo", "nbbo_quotes", "ocim01", "compute", "health", "index"):
        (root / name).mkdir(parents=True)
    day = "2026-12-31"
    morning_ns = 1_798_727_492_000_000_000
    afternoon_ns = 1_798_747_200_000_000_000
    (root / "nbbo" / day).mkdir()
    (root / "nbbo" / day / "09.jsonl").write_text(json.dumps({
        "symbol": "SPY261231C00600000", "ns": morning_ns, "price": 5.0, "size": 2200,
        "premium": 1_100_000, "bid": 4.8, "ask": 5.0, "quote_ts": morning_ns - 100_000_000,
    }) + "\n", encoding="utf-8")
    (root / "dark" / day).mkdir()
    (root / "dark" / day / "10.jsonl").write_text(
        "".join(json.dumps({
            "ticker": "SPY", "ns": morning_ns + i * 1_000_000_000, "time": "10:15:30",
            "price": 500.0, "size": 4000, "money": 2_000_000, "trade_id": f"d{i}", "side": "buy",
        }) + "\n" for i in range(3)),
        encoding="utf-8",
    )
    # A holiday folder must not become the default day.
    (root / "dark" / "2027-01-01").mkdir()
    (root / "dark" / "2027-01-01" / "10.jsonl").write_text(json.dumps({
        "ticker": "SPY", "ns": morning_ns, "time": "10:00:00", "price": 500.0, "size": 4000,
        "money": 2_000_000, "trade_id": "holiday",
    }) + "\n", encoding="utf-8")
    monkeypatch.setenv("SQRC_KANPAN_DATA", str(root))
    snapshot_path(root).parent.mkdir(parents=True, exist_ok=True)
    snapshot_path(root).write_text(json.dumps({
        "day": "2027-01-02", "option_day": "2027-01-02",
        "option_fallback_day": "2027-01-01", "dark_fallback_day": "2027-01-01",
        "option_live": False, "options": [], "dark": [{"ticker": "SPY", "time": "10:00:00"}],
        "option_count": 0, "dark_count": 1,
    }), encoding="utf-8")
    archive = pd.DataFrame([
        {"代码": "SPY", "合约": "SPY261231C00600000", "时间": "09:31:32", "价格": 5.0, "张数": 2200,
         "成交额": 1_100_000, "条件码": "", "组合单": "否", "成交方式": "", "推断方向": "主动买", "买价": 4.8, "卖价": 5.0},
        {"代码": "SPY", "合约": "SPY261231C00600000", "时间": "14:40:00", "价格": 5.2, "张数": 2200,
         "成交额": 1_144_000, "条件码": "", "组合单": "否", "成交方式": "", "推断方向": "主动买", "买价": 5.0, "卖价": 5.2},
    ])
    buf = io.BytesIO()
    archive.to_csv(buf, index=False)
    raw = buf.getvalue()

    def fake_attach(tape):
        tape.archive = lambda box, want: raw if box == "option_trades" and str(want)[:10] == day else None
        tape.archive_list = lambda box: [day, "2027-01-01"]

    frozen = datetime(2027, 1, 2, 5, 30, tzinfo=ZoneInfo("America/New_York"))
    monkeypatch.setattr(lw, "_kanpan_now", lambda: frozen)
    monkeypatch.setattr(lw, "attach_private_archive", fake_attach)
    lw.reset_history_cache()
    source = SnapshotSource(root, "2027-01-02")
    assert lw._display_history_day(source) == day
    srv = lw.server(source, 0)
    threading = __import__("threading")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"
    deadline = time.time() + 8
    hist = {}
    shown = {}
    while time.time() < deadline:
        hist = json.loads(urllib.request.urlopen(base + "/api/history?day=" + day, timeout=3).read())
        shown = json.loads(urllib.request.urlopen(base + "/data", timeout=3).read())
        if len(hist.get("options") or []) >= 2 and shown.get("options") == hist.get("options") and shown.get("dark") == hist.get("dark"):
            break
        time.sleep(0.05)
    srv.shutdown()
    assert len(hist.get("options") or []) == 2
    assert any(str(row.get("time") or "") >= "14:00:00" for row in hist.get("options") or [])
    assert len(hist.get("dark") or []) == 3
    assert shown.get("options") == hist.get("options")
    assert shown.get("dark") == hist.get("dark")
    assert shown.get("option_count") == hist.get("option_count") == 2
    assert shown.get("dark_count") == hist.get("dark_count") == 3
    assert shown.get("option_fallback_day") == day


def test_saturday_index_carryover_data_matches_history(tmp_path, monkeypatch):
    """Process day 2027-01-02, today's index holds 12/31 rows, fill already done."""
    import io
    import urllib.request
    from datetime import datetime
    from zoneinfo import ZoneInfo
    import live_window as lw
    import pandas as pd
    from quant_lab.kanpan_compute import _write_snapshot
    from quant_lab.kanpan_runtime import snapshot_path
    from quant_lab.kanpan_store import connect, upsert_dark, upsert_option

    root = tmp_path / "trial-data-20270102"
    for name in ("dark", "nbbo", "nbbo_quotes", "ocim01", "compute", "health", "index"):
        (root / name).mkdir(parents=True)
    day = "2026-12-31"
    proc_day = "2027-01-02"
    morning_ns = 1_798_727_492_000_000_000
    (root / "nbbo" / day).mkdir()
    (root / "nbbo" / day / "09.jsonl").write_text(json.dumps({
        "symbol": "SPY261231C00600000", "ns": morning_ns, "price": 5.0, "size": 2200,
        "premium": 1_100_000, "bid": 4.8, "ask": 5.0, "quote_ts": morning_ns - 100_000_000,
    }) + "\n", encoding="utf-8")
    (root / "dark" / day).mkdir()
    (root / "dark" / day / "10.jsonl").write_text(json.dumps({
        "ticker": "SPY", "ns": morning_ns, "time": "10:15:30", "price": 500.0, "size": 4000,
        "money": 2_000_000, "trade_id": "d1", "side": "buy",
    }) + "\n", encoding="utf-8")
    monkeypatch.setenv("SQRC_KANPAN_DATA", str(root))
    monkeypatch.delenv("SQRC_KANPAN_REPLAY", raising=False)
    # Today's index already contains the prior session's rows.
    conn = connect(proc_day, root)
    upsert_option(conn, {
        "event_key": "carry-opt", "symbol": "SPY261231C00600000", "underlying": "SPY", "ticker": "SPY",
        "ts_ns": morning_ns, "price": 5.0, "size": 2200, "premium": 1_100_000,
        "bid": 4.8, "ask": 5.0, "quote_ts": morning_ns - 100_000_000,
    })
    upsert_dark(conn, {
        "event_key": "carry-dark", "symbol": "SPY", "ticker": "SPY", "ts_ns": morning_ns,
        "price": 500.0, "size": 4000, "money": 2_000_000, "trade_id": "d1",
    })
    import quant_lab.kanpan_compute as kc
    kc._LAST_SNAP["key"] = None
    _write_snapshot(conn, proc_day, root, shed=False)
    conn.close()
    snap = json.loads(snapshot_path(root).read_text(encoding="utf-8"))
    assert snap["option_count"] >= 1
    assert snap["option_live"] is False
    archive = pd.DataFrame([
        {"代码": "SPY", "合约": "SPY261231C00600000", "时间": "09:31:32", "价格": 5.0, "张数": 2200,
         "成交额": 1_100_000, "条件码": "", "组合单": "否", "成交方式": "", "推断方向": "主动买", "买价": 4.8, "卖价": 5.0},
        {"代码": "SPY", "合约": "SPY261231C00600000", "时间": "14:40:00", "价格": 5.2, "张数": 2200,
         "成交额": 1_144_000, "条件码": "", "组合单": "否", "成交方式": "", "推断方向": "主动买", "买价": 5.0, "卖价": 5.2},
    ])
    buf = io.BytesIO()
    archive.to_csv(buf, index=False)
    raw = buf.getvalue()

    def fake_attach(tape):
        tape.archive = lambda box, want: raw if box == "option_trades" and str(want)[:10] == day else None
        tape.archive_list = lambda box: [day]

    frozen = datetime(2027, 1, 2, 5, 30, tzinfo=ZoneInfo("America/New_York"))
    monkeypatch.setattr(lw, "_kanpan_now", lambda: frozen)
    monkeypatch.setattr(lw, "attach_private_archive", fake_attach)
    lw.reset_history_cache()
    source = SnapshotSource(root, proc_day)
    source.refresh()
    assert source.state()["option_live"] is False
    assert lw._display_history_day(source) == day
    hist = lw.history_payload(source, day)
    assert len(hist.get("options") or []) == 2
    lw._publish_fallback_data(day, hist)
    # A finished fill must not stop the normal publisher, and /data must match history.
    srv = lw.server(source, 0)
    threading = __import__("threading")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"
    deadline = time.time() + 6
    shown = {}
    history = {}
    while time.time() < deadline:
        history = json.loads(urllib.request.urlopen(base + "/api/history?day=" + day, timeout=3).read())
        shown = json.loads(urllib.request.urlopen(base + "/data", timeout=3).read())
        if shown.get("options") == history.get("options") and shown.get("dark") == history.get("dark") and shown.get("options"):
            break
        time.sleep(0.05)
    time.sleep(0.4)
    shown_later = json.loads(urllib.request.urlopen(base + "/data", timeout=3).read())
    srv.shutdown()
    assert shown.get("options") == history.get("options")
    assert shown.get("dark") == history.get("dark")
    assert shown_later.get("options") == history.get("options")
    assert shown_later.get("dark") == history.get("dark")
    assert len(shown_later.get("options") or []) == 2
    assert len(shown_later.get("dark") or []) == 1


def test_demo_weekend_keeps_demo_rows_and_failed_trial_restores_window():
    import live_window as lw

    source = SnapshotSource(None, "2027-01-02")
    source._snap = {
        "day": "2027-01-02", "option_live": False, "options": [{"ticker": "SPY"}],
        "dark": [{"ticker": "SPY"}], "option_count": 1, "dark_count": 1,
    }
    os.environ["SQRC_KANPAN_DEMO"] = "1"
    try:
        assert lw._display_history_day(source) == ""
        assert lw.closed_day_data_bytes(source) is None
    finally:
        os.environ.pop("SQRC_KANPAN_DEMO", None)
    update = (ROOT / "windows" / "window-update.ps1").read_text(encoding="utf-8-sig")
    keep = update.split("新版试开失败", 1)[0]
    assert "旧窗口已停，正在重新打开" in keep
    assert "Open-Quiet" in keep


def test_history_keeps_compute_snapshot_option_direction(tmp_path, monkeypatch):
    """History orders must keep the same #401 label the compute snapshot already resolved."""
    import live_window as lw
    from quant_lab.kanpan_compute import _write_snapshot, migrate_jsonl
    from quant_lab.kanpan_runtime import snapshot_path
    from quant_lab.kanpan_store import connect

    root = tmp_path / "live_window"
    for name in ("dark", "nbbo", "nbbo_quotes", "ocim01", "compute", "index"):
        (root / name).mkdir(parents=True)
    day = "2026-12-31"
    # 15:57:00.400 ET. Quote is 200 ms before the trade.
    from datetime import datetime
    from zoneinfo import ZoneInfo
    ns = int(datetime(2026, 12, 31, 15, 57, 0, 400000, tzinfo=ZoneInfo("America/New_York")).timestamp() * 1_000_000_000)
    (root / "nbbo" / day).mkdir()
    (root / "nbbo" / day / "15.jsonl").write_text(json.dumps({
        "symbol": "NVDA270319P00230000", "ns": ns, "price": 5.0, "size": 1234,
        "premium": 617_000, "bid": 4.8, "ask": 5.0, "quote_ts": ns - 200_000_000,
        "right": "P",
    }) + "\n", encoding="utf-8")
    monkeypatch.setenv("SQRC_KANPAN_DATA", str(root))
    import io
    import pandas as pd
    archive = pd.DataFrame([{
        "代码": "NVDA", "合约": "NVDA270319P00230000", "时间": "15:57:00", "价格": 5.0, "张数": 1234,
        "成交额": 617_000, "条件码": "", "组合单": "否", "成交方式": "", "推断方向": "", "买价": "", "卖价": "",
    }])
    buf = io.BytesIO()
    archive.to_csv(buf, index=False)
    raw = buf.getvalue()

    def fake_attach(tape):
        tape.archive = lambda box, want: raw if box == "option_trades" and str(want)[:10] == day else None
        tape.archive_list = lambda box: [day]

    monkeypatch.setattr(lw, "attach_private_archive", fake_attach)
    conn = connect(day, root)
    migrate_jsonl(day, root, conn)
    import quant_lab.kanpan_compute as kc
    kc._LAST_SNAP["key"] = None
    _write_snapshot(conn, day, root, shed=False)
    conn.close()
    snap = json.loads(snapshot_path(root).read_text(encoding="utf-8"))
    snap_dirs = {
        (str((row.get("legs") or [{}])[0].get("symbol") or ""), int(row.get("ns") or 0)): str((row.get("flow") or {}).get("badge") or row.get("direction") or "?")
        for row in snap.get("options") or []
    }
    assert snap_dirs
    assert all(label in {"BULL", "BEAR", "NEUT"} for label in snap_dirs.values())
    lw.reset_history_cache()
    source = SnapshotSource(root, "2027-01-02")
    hist = lw.history_payload(source, day)
    matched = 0
    for row in hist.get("options") or []:
        symbol = str((row.get("legs") or [{}])[0].get("symbol") or "")
        key = (symbol, int(row.get("ns") or 0))
        if key not in snap_dirs:
            # Whole-second archive stamps still have to keep the saved label.
            key = next((item for item in snap_dirs if item[0] == symbol), None)
        if key is None:
            continue
        matched += 1
        got = str((row.get("flow") or {}).get("badge") or "?")
        assert got == snap_dirs[key], (got, snap_dirs[key], row.get("flow"), row.get("legs"))
        assert got != "?"
    assert matched >= 1
    html = (ROOT / "scripts" / "live_window_new.html").read_text(encoding="utf-8")
    assert "已收盘" in html
    assert "S.option_live===false" in html


def test_history_market_bar_is_a_list_and_dark_falls_back_to_index(tmp_path, monkeypatch):
    import live_window as lw
    from quant_lab.kanpan_store import connect, upsert_dark

    root = tmp_path / "live_window"
    for name in ("dark", "nbbo", "index", "nbbo_quotes", "ocim01"):
        (root / name).mkdir(parents=True)
    day = "2026-12-31"
    monkeypatch.setenv("SQRC_KANPAN_DATA", str(root))
    monkeypatch.setattr(lw, "attach_private_archive", lambda tape: None)
    conn = connect(day, root)
    upsert_dark(conn, {
        "event_key": "idx-dark", "symbol": "SPY", "ticker": "SPY", "ts_ns": 1_798_727_492_000_000_000,
        "price": 500.0, "size": 4000, "money": 2_000_000, "trade_id": "d1", "direction": "BUY",
    })
    conn.close()
    lw.reset_history_cache()
    source = SnapshotSource(root, "2027-01-02")
    hist = lw.history_payload(source, day)
    assert isinstance(hist.get("market_bar"), list)
    assert len(hist.get("dark") or []) == 1
    html = (ROOT / "scripts" / "live_window_new.html").read_text(encoding="utf-8")
    assert "Array.isArray(S&&S.market_bar)" in html


def test_history_reuses_saved_labels_when_quote_files_are_gone(tmp_path, monkeypatch):
    """Real PC layout: raw quote files are gone. Morning labels stay on the saved index."""
    import io
    from datetime import datetime
    from zoneinfo import ZoneInfo

    import live_window as lw
    import pandas as pd
    from quant_lab.kanpan_direction import classify_option
    from quant_lab.kanpan_store import connect, upsert_option

    root = tmp_path / "live_window"
    for name in ("dark", "nbbo", "nbbo_quotes", "ocim01", "compute", "index"):
        (root / name).mkdir(parents=True)
    day = "2026-12-31"
    ny = ZoneInfo("America/New_York")
    morning_ns = int(datetime(2026, 12, 31, 10, 15, 0, 400000, tzinfo=ny).timestamp() * 1_000_000_000)
    afternoon_ns = int(datetime(2026, 12, 31, 13, 5, 0, tzinfo=ny).timestamp() * 1_000_000_000)
    morning = classify_option({
        "symbol": "NVDA270319P00230000", "right": "P", "price": 5.0, "size": 1234,
        "premium": 617_000, "bid": 4.8, "ask": 5.0, "quote_ts": morning_ns - 200_000_000,
        "ns": morning_ns, "ts_ns": morning_ns,
    })
    assert morning["direction"] == "BEAR"
    conn = connect(day, root)
    upsert_option(conn, morning | {
        "event_key": "morning", "symbol": "NVDA270319P00230000", "underlying": "NVDA",
        "ticker": "NVDA", "ts_ns": morning_ns, "premium": 617_000,
    })
    conn.close()
    (root / "compute" / "snapshot.json").write_text(json.dumps({
        "day": "2027-01-02",
        "option_day": "2027-01-02",
        "option_fallback_day": day,
        "options": [{
            "ns": morning_ns, "ticker": "NVDA", "price": 5.0, "size": 1234,
            "direction": "BEAR", "bid": 4.8, "ask": 5.0, "quote_ts": morning_ns - 200_000_000,
            "flow": {"badge": "BEAR", "tier": "bear", "nbbo_pos": 1.0},
            "legs": [{"symbol": "NVDA270319P00230000", "right": "P", "price": 5.0, "size": 1234,
                      "bid": 4.8, "ask": 5.0, "quote_ts": morning_ns - 200_000_000}],
        }],
    }), encoding="utf-8")
    # Quote recordings the old trial looked for are absent.
    assert not any((root / "nbbo").rglob("*"))
    assert not any((root / "nbbo_quotes").rglob("*"))
    assert not any((root / "ocim01").rglob("*"))

    archive = pd.DataFrame([
        {"代码": "NVDA", "合约": "NVDA270319P00230000", "时间": "10:15:00", "价格": 5.0, "张数": 1234,
         "成交额": 617_000, "条件码": "", "组合单": "否", "成交方式": "", "推断方向": "", "买价": "", "卖价": ""},
        {"代码": "NVDA", "合约": "NVDA270319C00240000", "时间": "13:05:00", "价格": 4.0, "张数": 800,
         "成交额": 320_000, "条件码": "", "组合单": "否", "成交方式": "", "推断方向": "", "买价": "", "卖价": ""},
    ])
    buf = io.BytesIO()
    archive.to_csv(buf, index=False)
    raw = buf.getvalue()

    def fake_attach(tape):
        tape.archive = lambda box, want: raw if box == "option_trades" and str(want)[:10] == day else None
        tape.archive_list = lambda box: [day]

    monkeypatch.setenv("SQRC_KANPAN_DATA", str(root))
    monkeypatch.setattr(lw, "attach_private_archive", fake_attach)
    lw.reset_history_cache()
    source = SnapshotSource(root, "2027-01-02")
    hist = lw.history_payload(source, day)
    by_symbol = {}
    for row in hist.get("options") or []:
        symbol = str((row.get("legs") or [{}])[0].get("symbol") or "")
        by_symbol[symbol] = row
    morning_row = by_symbol["NVDA270319P00230000"]
    afternoon_row = by_symbol["NVDA270319C00240000"]
    assert (morning_row.get("flow") or {}).get("badge") == "BEAR"
    assert (afternoon_row.get("flow") or {}).get("badge") == "?"
    assert afternoon_row.get("reason") == "盘后补录，无报价"
    html = (ROOT / "scripts" / "live_window_new.html").read_text(encoding="utf-8")
    assert "r.reason" in html
    assert afternoon_ns > morning_ns


def test_history_reads_labels_from_a_later_process_day_index(tmp_path, monkeypatch):
    """12/31 labels can live in the next process day's sqlite, while that day's own index is all ?."""
    import io
    from datetime import datetime
    from zoneinfo import ZoneInfo

    import live_window as lw
    import pandas as pd
    from quant_lab.kanpan_store import connect, upsert_option

    root = tmp_path / "live_window"
    for name in ("dark", "nbbo", "nbbo_quotes", "ocim01", "compute", "index"):
        (root / name).mkdir(parents=True)
    monkeypatch.setenv("SQRC_KANPAN_DATA", str(root))
    day = "2026-12-31"
    ny = ZoneInfo("America/New_York")
    morning_ns = int(datetime(2026, 12, 31, 10, 15, 0, 400000, tzinfo=ny).timestamp() * 1_000_000_000)
    blank = {
        "event_key": "blank", "symbol": "NVDA270319P00230000", "underlying": "NVDA", "ticker": "NVDA",
        "ts_ns": morning_ns, "ns": morning_ns, "price": 5.0, "size": 1234, "premium": 617_000,
        "direction": "?", "right": "P",
    }
    labeled = {
        "event_key": "labeled", "symbol": "NVDA  270319P00230000", "underlying": "NVDA", "ticker": "NVDA",
        "ts_ns": morning_ns, "ns": morning_ns, "price": 5.00, "size": 1234, "premium": 617_000,
        "bid": 4.8, "ask": 5.0, "quote_ts": morning_ns - 200_000_000,
        "direction": "BEAR", "ocim_direction": "BEAR", "side": "bear", "right": "P",
        "trade_id": "t-morning", "flow": {"badge": "BEAR", "tier": "bear"},
    }
    same_day = connect(day, root)
    upsert_option(same_day, blank)
    same_day.close()
    later = connect("2027-01-02", root)
    upsert_option(later, labeled)
    later.close()
    (root / "compute" / "snapshot.json").write_text(json.dumps({
        "day": "2027-01-02",
        "option_day": "2027-01-02",
        "options": [{
            "ns": morning_ns, "time": "10:15:00", "ticker": "NVDA",
            "direction": "BEAR", "flow": {"badge": "BEAR", "tier": "bear"},
            "legs": [{"symbol": "NVDA270319P00230000", "right": "P", "price": 5.0, "size": 1234}],
        }],
    }), encoding="utf-8")

    archive = pd.DataFrame([
        {"代码": "NVDA", "合约": "NVDA270319P00230000", "时间": "10:15:00", "价格": 5.0, "张数": 1234,
         "成交额": 617_000, "条件码": "", "组合单": "否", "成交方式": "", "推断方向": "", "买价": "", "卖价": ""},
        {"代码": "NVDA", "合约": "NVDA270319C00240000", "时间": "13:05:00", "价格": 4.0, "张数": 800,
         "成交额": 320_000, "条件码": "", "组合单": "否", "成交方式": "", "推断方向": "", "买价": "", "卖价": ""},
    ])
    buf = io.BytesIO()
    archive.to_csv(buf, index=False)
    raw = buf.getvalue()

    def fake_attach(tape):
        tape.archive = lambda box, want: raw if box == "option_trades" and str(want)[:10] == day else None
        tape.archive_list = lambda box: [day]

    monkeypatch.setenv("SQRC_KANPAN_DATA", str(root))
    monkeypatch.setattr(lw, "attach_private_archive", fake_attach)
    lw.reset_history_cache()
    hist = lw.history_payload(SnapshotSource(root, "2027-01-02"), day)
    by_symbol = {
        str((row.get("legs") or [{}])[0].get("symbol") or ""): row
        for row in hist.get("options") or []
    }
    morning = by_symbol["NVDA270319P00230000"]
    afternoon = by_symbol["NVDA270319C00240000"]
    assert (morning.get("flow") or {}).get("badge") == "BEAR"
    assert (afternoon.get("flow") or {}).get("badge") == "?"
    assert afternoon.get("reason")
    for row in hist.get("options") or []:
        if (row.get("flow") or {}).get("badge") == "?":
            assert row.get("reason")


def test_history_keeps_saved_order_when_archive_size_is_aggregated(tmp_path, monkeypatch):
    """Archive size 8 does not replace the saved live print of size 2."""
    import io
    from datetime import datetime
    from zoneinfo import ZoneInfo

    import live_window as lw
    import pandas as pd
    from quant_lab.kanpan_store import connect, upsert_option

    root = tmp_path / "live_window"
    for name in ("dark", "nbbo", "nbbo_quotes", "ocim01", "compute", "index"):
        (root / name).mkdir(parents=True)
    monkeypatch.setenv("SQRC_KANPAN_DATA", str(root))
    day = "2026-12-31"
    ny = ZoneInfo("America/New_York")
    saved_ns = int(datetime(2026, 12, 31, 10, 15, 0, 400000, tzinfo=ny).timestamp() * 1_000_000_000)
    later = connect("2027-01-02", root)
    upsert_option(later, {
        "event_key": "mu-saved", "symbol": "MU290119P01800000", "underlying": "MU", "ticker": "MU",
        "ts_ns": saved_ns, "ns": saved_ns, "price": 1119.52, "size": 2, "premium": 223_904,
        "bid": 1119.0, "ask": 1119.52, "quote_ts": saved_ns - 100_000_000,
        "direction": "BEAR", "ocim_direction": "BEAR", "side": "bear", "right": "P",
        "trade_id": "1501", "flow": {"badge": "BEAR", "tier": "bear"},
    })
    later.close()
    archive = pd.DataFrame([{
        "代码": "MU", "合约": "MU290119P01800000", "时间": "10:15:00", "价格": 1119.52, "张数": 8,
        "成交额": 895_616, "条件码": "", "组合单": "否", "成交方式": "", "推断方向": "", "买价": "", "卖价": "",
    }])
    buf = io.BytesIO()
    archive.to_csv(buf, index=False)
    raw = buf.getvalue()

    def fake_attach(tape):
        tape.archive = lambda box, want: raw if box == "option_trades" and str(want)[:10] == day else None
        tape.archive_list = lambda box: [day]

    monkeypatch.setenv("SQRC_KANPAN_DATA", str(root))
    monkeypatch.setattr(lw, "attach_private_archive", fake_attach)
    lw.reset_history_cache()
    hist = lw.history_payload(SnapshotSource(root, "2027-01-02"), day)
    rows = hist.get("options") or []
    assert len(rows) == 1
    row = rows[0]
    leg = (row.get("legs") or [{}])[0]
    assert int(leg.get("size") or 0) == 2
    assert (row.get("flow") or {}).get("badge") == "BEAR"
    assert str(row.get("trade_id") or "") == "1501"


def test_history_drops_a_leg_repeated_across_orders(tmp_path, monkeypatch):
    import live_window as lw

    root = tmp_path / "live_window"
    for name in ("dark", "nbbo", "nbbo_quotes", "ocim01", "index"):
        (root / name).mkdir(parents=True)
    day = "2026-12-31"
    ns = 1_798_736_694_388_996_864
    (root / "nbbo" / day).mkdir()
    rows = [
        {"symbol": "MU290119P01640000", "ns": ns, "price": 958.14, "size": 10, "premium": 958_140,
         "bid": 958.0, "ask": 958.14, "quote_ts": ns - 50_000_000, "trade_id": "mu-1"},
        {"symbol": "MU290119P01640000", "ns": ns, "price": 958.14, "size": 10, "premium": 958_140,
         "bid": 958.0, "ask": 958.14, "quote_ts": ns - 50_000_000, "trade_id": "mu-1"},
    ]
    (root / "nbbo" / day / "10.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    monkeypatch.setenv("SQRC_KANPAN_DATA", str(root))
    monkeypatch.setattr(lw, "attach_private_archive", lambda tape: None)
    lw.reset_history_cache()
    hist = lw.history_payload(SnapshotSource(root, "2027-01-02"), day)
    legs = []
    for order in hist.get("options") or []:
        for leg in order.get("legs") or []:
            legs.append((leg.get("symbol"), order.get("ns"), leg.get("price"), leg.get("size")))
    assert legs.count(("MU290119P01640000", ns, 958.14, 10)) == 1
    assert lw._duplicate_order_count(hist.get("options") or []) == 0


def test_window_manifest_ships_holiday_calendar():
    files = (ROOT / "windows" / "window-files.txt").read_text(encoding="utf-8").split()
    assert "quant_lab/m01_m02_report.py" in files
    text = (ROOT / "scripts" / "kanpan_open_peak.py").read_text(encoding="utf-8")
    assert "quant_lab.m01_m02_report" in text
