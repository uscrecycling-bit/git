"""Verified recording cleanup: dry-run default, archive match required, today/fresh files kept."""
from __future__ import annotations

import gzip
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from quant_lab.ocim_v3.archive import write_day_parquet  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402
from quant_lab.recording_cleanup import (  # noqa: E402
    CleanupReport,
    cleanup_live_window,
    cleanup_orderflow,
    prune_logs,
    prune_window_new,
    redact,
    run_cleanup,
    sha256_bytes,
    verify_ocim_day,
    verify_orderflow_file,
)

DAY = "2026-12-27"
TODAY = "2026-12-29"
NOW = datetime(2026, 12, 29, 21, 0, tzinfo=timezone.utc)


class FakeArchive:
    def __init__(self, files: dict[tuple[str, str], bytes] | None = None):
        self.files = files or {}

    def list_dir(self, repo: str, path: str) -> list[dict]:
        prefix = path.rstrip("/") + "/"
        names = []
        for (r, p), _ in self.files.items():
            if r != repo:
                continue
            if p.startswith(prefix) and "/" not in p[len(prefix):]:
                names.append({"name": p[len(prefix):], "type": "file"})
            elif p == path:
                names.append({"name": Path(p).name, "type": "file"})
        # unique
        seen = set()
        out = []
        for item in names:
            if item["name"] not in seen:
                seen.add(item["name"])
                out.append(item)
        return out

    def get_bytes(self, repo: str, path: str) -> bytes | None:
        return self.files.get((repo, path))


def _touch(path: Path, when: datetime, data: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    ts = when.timestamp()
    os.utime(path, (ts, ts))
    return path


def _ocim_row(i: int) -> dict:
    return {
        "event_key": f"ek{i}",
        "execution_ts": 1_798_400_000_000_000_000 + i,
        "symbol": "NVDA270115C00200000",
        "price": 10.0,
        "size": 10 + i,
    }


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0


def test_redact_strips_tokens():
    assert "ghp_" not in redact("failed ghp_abcdefghijklmnopqrstuvwxyz123456")
    assert "[redacted]" in redact("Authorization Bearer abc.def.ghi")


def test_orderflow_sha256_match_and_mismatch(tmp_path):
    payload = gzip.compress(b'{"id":1}\n{"id":2}\n', mtime=0)
    path = tmp_path / "trades_15.jsonl.gz"
    path.write_bytes(payload)
    ok, detail, method = verify_orderflow_file(path, payload)
    assert ok and method == "sha256-bytes" and sha256_bytes(payload) in detail
    ok, detail, method = verify_orderflow_file(path, gzip.compress(b'{"id":9}\n', mtime=0))
    assert not ok and "mismatch" in detail


def test_orderflow_split_parts_match_uncompressed(tmp_path):
    lines = b'{"id":1}\n{"id":2}\n{"id":3}\n'
    original = tmp_path / "trades.jsonl.gz"
    original.write_bytes(gzip.compress(lines, mtime=0))
    parts = [
        ("trades_part1.jsonl.gz", gzip.compress(b'{"id":1}\n{"id":2}\n', mtime=0)),
        ("trades_part2.jsonl.gz", gzip.compress(b'{"id":3}\n', mtime=0)),
    ]
    ok, detail, method = verify_orderflow_file(original, None, parts)
    assert ok and method == "sha256-split-parts"


def test_ocim_subset_requires_every_local_event_key():
    local = [_ocim_row(1), _ocim_row(2)]
    archive = [_ocim_row(0), _ocim_row(1), _ocim_row(2), _ocim_row(3)]
    ok, detail, method = verify_ocim_day(local, archive)
    assert ok and "event_key" in method
    ok, detail, method = verify_ocim_day(local, [_ocim_row(1)])
    assert not ok and "missing" in detail


def test_dry_run_keeps_verified_orderflow(tmp_path):
    home = tmp_path / "sqrc"
    blob = gzip.compress(b'{"id":1}\n', mtime=0)
    local = _touch(home / "bot-data" / "tmp_orderflow" / DAY / "trades_10.jsonl.gz", NOW - timedelta(hours=5), blob)
    client = FakeArchive({("uscrecycling-bit/sqrc", f"orderflow/{DAY}/trades_10.jsonl.gz"): blob})
    report = CleanupReport(dry_run=True)
    cleanup_orderflow(home / "bot-data" / "tmp_orderflow", client, today_et=TODAY, now=NOW, delete=False, report=report)
    assert local.is_file()
    assert any("dry-run: would delete" in d.reason for d in report.decisions)


def test_delete_removes_verified_orderflow_only(tmp_path):
    home = tmp_path / "sqrc"
    good = gzip.compress(b'{"id":1}\n', mtime=0)
    bad = gzip.compress(b'{"id":2}\n', mtime=0)
    kept = _touch(home / "bot-data" / "tmp_orderflow" / DAY / "trades_11.jsonl.gz", NOW - timedelta(hours=5), bad)
    gone = _touch(home / "bot-data" / "tmp_orderflow" / DAY / "trades_10.jsonl.gz", NOW - timedelta(hours=5), good)
    client = FakeArchive({("uscrecycling-bit/sqrc", f"orderflow/{DAY}/trades_10.jsonl.gz"): good})
    report = CleanupReport(dry_run=False)
    cleanup_orderflow(home / "bot-data" / "tmp_orderflow", client, today_et=TODAY, now=NOW, delete=True, report=report)
    assert not gone.exists()
    assert kept.is_file()
    assert any(d.action == "delete" and d.method == "sha256-bytes" for d in report.decisions)
    assert any(d.action == "keep" and "not found" in d.reason for d in report.decisions)


def test_today_and_fresh_orderflow_are_never_deleted(tmp_path):
    home = tmp_path / "sqrc"
    blob = gzip.compress(b'{"id":1}\n', mtime=0)
    today = _touch(home / "bot-data" / "tmp_orderflow" / TODAY / "trades_10.jsonl.gz", NOW - timedelta(hours=5), blob)
    fresh = _touch(home / "bot-data" / "tmp_orderflow" / DAY / "trades_12.jsonl.gz", NOW - timedelta(minutes=30), blob)
    client = FakeArchive({
        ("uscrecycling-bit/sqrc", f"orderflow/{TODAY}/trades_10.jsonl.gz"): blob,
        ("uscrecycling-bit/sqrc", f"orderflow/{DAY}/trades_12.jsonl.gz"): blob,
    })
    report = CleanupReport(dry_run=False)
    cleanup_orderflow(home / "bot-data" / "tmp_orderflow", client, today_et=TODAY, now=NOW, delete=True, report=report)
    assert today.is_file() and fresh.is_file()
    assert all(d.action == "skip" for d in report.decisions)


def test_ocim_delete_after_archive_subset(tmp_path):
    live = tmp_path / "live_window"
    rows = [_ocim_row(1), _ocim_row(2)]
    local = live / "ocim01" / f"{DAY}.jsonl"
    _touch(local, NOW - timedelta(hours=6), ("\n".join(json.dumps(r) for r in rows) + "\n").encode())
    shard_dir = tmp_path / "archive" / "option_ocim_trades"
    write_day_parquet(shard_dir, DAY, rows + [_ocim_row(3)], max_shard_bytes=45 * 1024 * 1024)
    parquet = next(shard_dir.glob(f"{DAY}*.parquet"))
    client = FakeArchive({("uscrecycling-bit/sqrc-data", f"option_ocim_trades/{parquet.name}"): parquet.read_bytes()})
    report = CleanupReport(dry_run=False)
    cleanup_live_window(live, client, today_et=TODAY, today_utc=TODAY, now=NOW, delete=True, report=report)
    assert not local.exists()
    assert any(d.action == "delete" and "event_key" in d.method for d in report.decisions)


def test_nbbo_is_kept_without_equivalent_archive(tmp_path):
    live = tmp_path / "live_window"
    local = _touch(live / "nbbo" / f"{DAY}.jsonl", NOW - timedelta(hours=6), b'{"symbol":"X"}\n')
    report = CleanupReport(dry_run=False)
    cleanup_live_window(live, FakeArchive(), today_et=TODAY, today_utc=TODAY, now=NOW, delete=True, report=report)
    assert local.is_file()
    assert any("NBBO" in d.reason or "option_nbbo_quotes" in d.reason for d in report.decisions)


def test_nbbo_delete_after_quote_archive_subset(tmp_path):
    from quant_lab.nbbo_archive import write_quote_archive

    live = tmp_path / "live_window"
    row = {
        "symbol": "QQQ261229C00500000",
        "ns": 1_798_400_000_000_000_000,
        "price": 1.25,
        "size": 200,
        "bid": 1.2,
        "ask": 1.3,
        "quote_ts": 1_798_400_000_000_000_000 - 80_000_000,
    }
    local = live / "nbbo" / f"{DAY}.jsonl"
    _touch(local, NOW - timedelta(hours=6), (json.dumps(row) + "\n").encode())
    out = tmp_path / "archive"
    write_quote_archive(out, DAY, [], [row])
    shard = next((out / "option_nbbo_quotes" / DAY).glob("part-*.parquet"))
    client = FakeArchive({
        ("uscrecycling-bit/sqrc-data", f"option_nbbo_quotes/{DAY}/{shard.name}"): shard.read_bytes(),
    })
    report = CleanupReport(dry_run=False)
    cleanup_live_window(live, client, today_et=TODAY, today_utc=TODAY, now=NOW, delete=True, report=report)
    assert not local.exists()
    assert any(d.action == "delete" and "event_key" in d.method for d in report.decisions)


def test_today_ocim_kept_for_restart_restore(tmp_path):
    live = tmp_path / "live_window"
    local = _touch(live / "ocim01" / f"{TODAY}.jsonl", NOW - timedelta(hours=6), b'{"event_key":"ek1"}\n')
    report = CleanupReport(dry_run=False)
    cleanup_live_window(live, FakeArchive(), today_et=TODAY, today_utc=TODAY, now=NOW, delete=True, report=report)
    assert local.is_file()
    assert any(d.action == "skip" and "today" in d.reason for d in report.decisions)


def test_prune_logs_and_window_new(tmp_path):
    logs = tmp_path / "logs"
    old = _touch(logs / "window-update.log", NOW - timedelta(days=40), b"old")
    recent = _touch(logs / "window.log", NOW - timedelta(days=2), b"new")
    cleanup_log = _touch(logs / "recording-cleanup.log", NOW - timedelta(days=40), b"keep me")
    report = CleanupReport(dry_run=False)
    prune_logs(logs, now=NOW, delete=True, report=report)
    assert not old.exists()
    assert recent.is_file() and cleanup_log.is_file()

    stale = tmp_path / "window.new"
    stale.mkdir()
    _touch(stale / "scripts" / "live_window.py", NOW - timedelta(hours=5), b"x")
    # Creating the file also updates its parent directory mtime.
    # The cleanup deliberately checks ALL descendants, not just files.
    old_ts = (NOW - timedelta(hours=5)).timestamp()
    for directory in (stale / "scripts", stale):
        os.utime(directory, (old_ts, old_ts))
    report2 = CleanupReport(dry_run=False)
    prune_window_new(stale, now=NOW, delete=True, report=report2)
    assert not stale.exists()

    # A recent nested directory protects a possibly active staging operation.
    stale.mkdir()
    _touch(stale / "scripts" / "live_window.py", NOW - timedelta(hours=5))
    os.utime(stale, (old_ts, old_ts))
    recent_ts = (NOW - timedelta(minutes=10)).timestamp()
    os.utime(stale / "scripts", (recent_ts, recent_ts))
    prune_window_new(stale, now=NOW, delete=True, report=CleanupReport(dry_run=False))
    assert stale.exists()


def test_run_cleanup_writes_log_and_covers_window_old(tmp_path):
    home = tmp_path / "sqrc"
    blob = gzip.compress(b'{"id":1}\n', mtime=0)
    live = _touch(
        home / "window.old" / "data" / "live_window" / "ocim01" / f"{DAY}.jsonl",
        NOW - timedelta(hours=8),
        (json.dumps(_ocim_row(1)) + "\n").encode(),
    )
    shard_dir = tmp_path / "pq" / "option_ocim_trades"
    write_day_parquet(shard_dir, DAY, [_ocim_row(1)], max_shard_bytes=45 * 1024 * 1024)
    parquet = next(shard_dir.glob(f"{DAY}*.parquet"))
    client = FakeArchive({("uscrecycling-bit/sqrc-data", f"option_ocim_trades/{parquet.name}"): parquet.read_bytes()})
    log_path = home / "logs" / "recording-cleanup.log"
    report = run_cleanup(home=home, delete=False, now=NOW, client=client, log_path=log_path)
    assert live.is_file()
    text = log_path.read_text(encoding="utf-8")
    assert "dry-run" in text and "ghp_" not in text
    assert any("would delete" in d.reason for d in report.decisions)
    # unused blob keeps linter quiet if archive layout changes
    assert blob
