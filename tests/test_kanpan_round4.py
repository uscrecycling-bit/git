"""Fourth-round regressions: lock exclusion, dark carry, reconcile, and update handoff."""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import Process, Queue
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from after_close_reconcile import fill_unknown_directions, merge_missing, reconcile_day
from quant_lab import alpaca_data as ad
from quant_lab import live_tape as lt
from quant_lab.live_record_io import append_day_records, iter_day_records
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

DAY = "2026-12-31"
PREV = "2026-12-30"
BOUNDS = (pd.Timestamp(f"{DAY} 09:30", tz=ad.NY), pd.Timestamp(f"{DAY} 16:00", tz=ad.NY))


def _lock_worker(path: str, counter: str, n: int, errors: Queue) -> None:
    os.environ["SQRC_RATE_BUDGET_PATH"] = path
    os.environ["APCA_REST_PER_MIN"] = "100000"
    from quant_lab.alpaca_rate_budget import _ExclusiveFileLock

    try:
        for _ in range(n):
            with _ExclusiveFileLock(path + ".lock"):
                current = 0
                if os.path.exists(counter):
                    current = int(Path(counter).read_text(encoding="utf-8") or "0")
                time.sleep(0.001)
                Path(counter).write_text(str(current + 1), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        errors.put(f"{type(exc).__name__}: {exc}")


def test_four_processes_share_one_exclusive_lock(tmp_path):
    path = str(tmp_path / "budget.json")
    counter = str(tmp_path / "counter.txt")
    errors: Queue = Queue()
    procs = [Process(target=_lock_worker, args=(path, counter, 40, errors)) for _ in range(4)]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(timeout=60)
        assert proc.exitcode == 0
    failed = []
    while not errors.empty():
        failed.append(errors.get_nowait())
    assert not failed, failed
    assert int(Path(counter).read_text(encoding="utf-8")) == 160
    assert PRODUCTION_WEIGHT == 0.0


def test_previous_day_dark_rows_are_not_written_into_today(tmp_path, monkeypatch):
    tape = lt.Tape(["SPY"])
    tape.dark_dir = tmp_path
    tape.reset_stock(DAY, BOUNDS)
    prev_ns = int(pd.Timestamp(f"{PREV} 15:00", tz=ad.NY).tz_convert("UTC").value)
    append_day_records(tmp_path, PREV, [{
        "ticker": "SPY", "symbol": "SPY", "ns": prev_ns, "price": 100.0, "size": 20000,
        "money": 2_000_000, "trade_id": "prev-1", "exchange": "D",
    }])
    # Mid-session: previous day must not be loaded at all.
    monkeypatch.setattr(pd.Timestamp, "now", classmethod(lambda cls, tz=None: pd.Timestamp(f"{DAY} 11:00", tz=ad.NY)))
    tape.refresh_dark_if_files_changed()
    assert not any(r.get("trade_id") == "prev-1" for r in tape.dark.all())

    # Before the open, previous-day rows may display, but only as carry_from.
    tape._dark_sidecar_seen = {}
    monkeypatch.setattr(pd.Timestamp, "now", classmethod(lambda cls, tz=None: pd.Timestamp(f"{DAY} 08:00", tz=ad.NY)))
    tape.refresh_dark_if_files_changed()
    carried = [r for r in tape.dark.all() if r.get("trade_id") == "prev-1"]
    assert carried and carried[0].get("carry_from") == PREV
    tape.persist_dark_sidecar(force=True)
    today_rows = list(iter_day_records(tmp_path, DAY))
    assert not any(r.get("trade_id") == "prev-1" for r in today_rows)


def test_reconcile_trade_requests_do_not_multiply_by_hour(tmp_path):
    calls = {"option": 0, "stock": 0}

    class Adapter:
        def historical_trades(self, symbols, start, end, *, kind="option"):
            calls[kind] = calls.get(kind, 0) + 1
            return []

        def historical_quotes(self, symbols, start, end, *, kind="option"):
            return []

        def option_contracts_for_underlyings(self, underlyings, day):
            return ["SPY270115C00500000"]

    reconcile_day(DAY, tmp_path, ["SPY"], adapter=Adapter(), dry_run=True)
    assert calls["option"] == 1
    assert calls["stock"] == 1


def test_reconcile_fills_direction_on_existing_unknown_dark_row(tmp_path):
    folder = tmp_path / "dark"
    row = {
        "ticker": "SPY", "symbol": "SPY", "ns": 100, "execution_ts": 100,
        "price": 200.0, "size": 6000, "money": 1_200_000, "trade_id": "d1",
        "direction": "?", "side": "unk",
    }
    append_day_records(folder, DAY, [row])
    filled = fill_unknown_directions(folder, DAY, [{**row, "direction": "BULL", "side": "bull", "bid": 199.0, "ask": 201.0}])
    assert filled == 1
    saved = list(iter_day_records(folder, DAY))
    assert saved[0]["direction"] == "BULL"
    assert merge_missing(folder, DAY, [{**row, "direction": "BULL"}], dry_run=True) == 0


def _budget_hammer(path: str, seconds: float, label: str, out: Queue) -> None:
    os.environ["SQRC_RATE_BUDGET_PATH"] = path
    os.environ["APCA_REST_PER_MIN"] = "180"
    from quant_lab.alpaca_rate_budget import acquire, reset_budget_for_tests, AlpacaRateBudget

    reset_budget_for_tests(AlpacaRateBudget(per_min=180))
    n = 0
    end = time.time() + seconds
    while time.time() < end:
        if acquire(timeout=0.2):
            n += 1
    out.put((label, n))


def test_window_snapshot_and_reconcile_share_180_per_minute(tmp_path, monkeypatch):
    import json
    import threading
    import urllib.request
    import live_window as lw

    path = str(tmp_path / "budget.json")
    monkeypatch.setenv("SQRC_RATE_BUDGET_PATH", path)
    monkeypatch.setenv("APCA_REST_PER_MIN", "180")
    tape = lt.Tape(["SPY"])
    tape.reset_stock(DAY, BOUNDS)
    tape.reset_option(DAY, BOUNDS)
    srv = lw.server(tape, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    stalls = []
    stop = threading.Event()

    def ui():
        last = time.time()
        while not stop.is_set():
            t0 = time.time()
            opener.open(f"http://127.0.0.1:{srv.server_port}/data", timeout=2).read()
            now = time.time()
            stalls.append(max(now - t0, now - last))
            last = now
            time.sleep(0.05)

    thread = threading.Thread(target=ui, daemon=True)
    thread.start()
    out: Queue = Queue()
    procs = [
        Process(target=_budget_hammer, args=(path, 3.0, "window", out)),
        Process(target=_budget_hammer, args=(path, 3.0, "snapshot", out)),
        Process(target=_budget_hammer, args=(path, 3.0, "reconcile", out)),
    ]
    try:
        for proc in procs:
            proc.start()
        for proc in procs:
            proc.join(timeout=30)
            assert proc.exitcode == 0
        time.sleep(0.2)
    finally:
        stop.set()
        thread.join(timeout=3)
        srv.shutdown()
        srv.server_close()
        lw.stop_data_publisher()
    recent = json.loads(Path(path).read_text(encoding="utf-8"))
    assert len(recent) <= 180
    assert max(stalls) <= 2.0
    labels = sorted(out.get_nowait()[0] for _ in range(3))
    assert labels == ["reconcile", "snapshot", "window"]


def test_calendar_failure_backs_off(monkeypatch):
    tape = lt.Tape(["SPY"])
    calls = {"n": 0}

    def boom(*_a, **_k):
        calls["n"] += 1
        raise RuntimeError("calendar down")

    monkeypatch.setattr(lt.ss, "session_schedule", boom)
    tape.previous_stock_day(DAY)
    tape.previous_stock_day(DAY)
    tape.previous_stock_day(DAY)
    assert calls["n"] == 1


def test_bootstrap_downloads_new_updater_and_migration_runs_when_unchanged():
    boot = (ROOT / "windows" / "window-update-bootstrap.ps1").read_text(encoding="utf-8-sig")
    assert "window-update.ps1" in boot
    assert "Invoke-WebRequest" in boot
    update = (ROOT / "windows" / "window-update.ps1").read_text(encoding="utf-8-sig")
    same = update.split("已经是最新", 1)[0]
    assert "Invoke-Migrate" in same
    assert "Stop-CryptoRecorder" in update
    assert "SQRCWindow.xml.bak" in update
    assert "exit 1" in update
    assert "windows/window-update-bootstrap.ps1" in (ROOT / "windows" / "window-files.txt").read_text(encoding="utf-8")
