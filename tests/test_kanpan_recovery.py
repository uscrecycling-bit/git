"""Index load recovery: commit opt_day only after success; quarantine malformed sqlite."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from quant_lab import live_tape as lt
from quant_lab.live_record_io import append_day_records
from quant_lab.ocim_v3 import disk_book as db

DAY = "2026-12-31"
NS = 1_798_722_340_000_000_000  # 2026-12-31 09:45:40 ET-ish
BOUNDS = (pd.Timestamp(f"{DAY} 09:30", tz="America/New_York"), pd.Timestamp(f"{DAY} 16:00", tz="America/New_York"))


def _rec(i=0):
    return {
        "event_key": f"googl-{i}",
        "symbol": "GOOGL270219C00315000",
        "underlying": "GOOGL",
        "execution_ts": NS + i,
        "price": 5.65,
        "size": 22100,
        "premium": 5.65 * 22100 * 100,
        "condition": "I",
        "condition_flags": {"multi_leg": False},
        "trade_id": f"g{i}",
        "exchange": "C",
    }


def _tape(tmp_path):
    tape = lt.Tape(["GOOGL"])
    tape.ocim01_dir = tmp_path / "ocim01"
    tape.nbbo_dir = tmp_path / "nbbo"
    return tape


def test_reset_option_commits_opt_day_only_after_successful_load(tmp_path, monkeypatch):
    tape = _tape(tmp_path)
    append_day_records(tape.ocim01_dir, DAY, [_rec()])
    tape.reset_option(DAY, BOUNDS)
    assert tape.opt_day == DAY
    assert tape._option_index_ok is True
    assert len(tape.options.rows) >= 1


def test_failed_index_load_does_not_commit_opt_day_and_retries(tmp_path, monkeypatch):
    tape = _tape(tmp_path)
    calls = {"n": 0}

    def boom(day=None):
        calls["n"] += 1
        if calls["n"] < 3:
            raise sqlite3.DatabaseError("database disk image is malformed")
        return 0

    monkeypatch.setattr(tape, "load_ocim01_sidecar", boom)
    monkeypatch.setattr(tape, "load_nbbo_sidecar", lambda day=None: 0)
    monkeypatch.setattr(tape, "restore_option_prints_from_ocim01", lambda: 0)
    monkeypatch.setattr(tape, "apply_persisted_nbbo", lambda: 0)
    monkeypatch.setattr(tape, "hydrate_ocim01_quotes", lambda rows=None: 0)
    monkeypatch.setattr(lt.time, "sleep", lambda s: None)
    tape.reset_option(DAY, BOUNDS)
    assert calls["n"] == 3
    assert tape.opt_day == DAY
    assert tape._option_index_ok is True


def test_exhausted_retries_leave_opt_day_unset(tmp_path, monkeypatch):
    tape = _tape(tmp_path)
    tape.opt_day = "2026-12-30"

    def boom(day=None):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(tape, "load_ocim01_sidecar", boom)
    monkeypatch.setattr(lt.time, "sleep", lambda s: None)
    tape.reset_option(DAY, BOUNDS)
    assert tape.opt_day is None
    assert tape._option_index_ok is False
    assert "期权索引" in tape.err


def test_malformed_sqlite_is_moved_aside_and_rebuilt_from_jsonl(tmp_path):
    tape = _tape(tmp_path)
    folder = Path(tape.ocim01_dir)
    append_day_records(folder, DAY, [_rec()])
    index = db.index_path(folder, DAY)
    index.write_bytes(b"this is not a sqlite database")
    tape.reset_option(DAY, BOUNDS)
    assert tape.opt_day == DAY
    assert tape._option_index_ok is True
    assert len(tape.options.rows) >= 1
    moved = list(folder.glob(f"{DAY}.index.sqlite.malformed.*"))
    assert moved, "malformed index must be moved aside, never deleted"
    assert moved[0].read_bytes().startswith(b"this is not a sqlite")
    con = sqlite3.connect(str(index))
    try:
        n = con.execute("SELECT COUNT(*) FROM large_orders").fetchone()[0]
    finally:
        con.close()
    assert n >= 1
    from quant_lab.live_record_io import iter_day_records
    raw = list(iter_day_records(folder, DAY))
    assert raw, "raw jsonl must stay in place"
    assert any(r.get("trade_id") == "g0" for r in raw)
