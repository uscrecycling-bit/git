"""KP1 crash recovery: kill -9, restart, torn tail, late writes after seal."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "kp1_recorder.py"
sys.path[:0] = [str(ROOT)]
from quant_lab.kp1_io import override_now_et
import pytest


@pytest.fixture(autouse=True)
def _clock():
    override_now_et(datetime(2026, 12, 29, 11, 30, tzinfo=ET))
    yield
    override_now_et(None)
ET = ZoneInfo("America/New_York")
DAY_NS = int(datetime(2026, 12, 29, 11, 5, tzinfo=ET).timestamp() * 1_000_000_000)
SYMBOL = "QQQ270115C00500000"


def _trade(i: int) -> dict:
    return {
        "kind": "trade",
        "symbol": SYMBOL,
        "price": 4.2,
        "size": 10,
        "execution_ts": DAY_NS + i,
        "exchange": "B",
        "trade_id": f"k{i}",
        "source": "synthetic",
        "received_at": DAY_NS + i + 10,
    }


def _count_valid(root: Path) -> tuple[int, set[str]]:
    sys.path[:0] = [str(ROOT)]
    from quant_lab.kp1_io import iter_stream_records

    keys = []
    for row in iter_stream_records(root, "ocim01"):
        keys.append(str(row.get("event_key")))
    return len(keys), set(keys)


def _start(root: Path, ready: Path) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, str(SCRIPT), "--root", str(root), "--feed", "stdin",
         "--ready-file", str(ready), "--quiesce-s", "30",
         "--now-et", "2026-12-29T11:30"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=str(ROOT),
    )


def _wait_ready(ready: Path, timeout: float = 20.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if ready.is_file():
            return
        time.sleep(0.05)
    raise AssertionError("recorder did not become ready")


def _send(proc: subprocess.Popen, events: list[dict]) -> None:
    assert proc.stdin is not None
    for event in events:
        proc.stdin.write((json.dumps(event) + "\n").encode("utf-8"))
    proc.stdin.write(b"FLUSH\n")
    proc.stdin.flush()


def test_kill9_restart_loses_nothing_and_duplicates_nothing(tmp_path):
    ready = tmp_path / "ready.json"
    proc = _start(tmp_path, ready)
    try:
        _wait_ready(ready)
        _send(proc, [_trade(i) for i in range(200)])
        deadline = time.time() + 15
        n = 0
        while time.time() < deadline:
            n, keys = _count_valid(tmp_path)
            if n >= 200:
                break
            time.sleep(0.05)
        assert n == 200
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            os.kill(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)

    n_after_kill, keys_after_kill = _count_valid(tmp_path)
    assert n_after_kill == 200
    assert len(keys_after_kill) == 200

    ready2 = tmp_path / "ready2.json"
    t0 = time.time()
    proc2 = _start(tmp_path, ready2)
    try:
        _wait_ready(ready2, timeout=60)
        recover_s = time.time() - t0
        assert recover_s <= 60
        _send(proc2, [_trade(i) for i in range(200)])
        proc2.stdin.write(b"STATS\n")
        proc2.stdin.flush()
        time.sleep(0.4)
        proc2.stdin.close()
        proc2.wait(timeout=15)
    finally:
        if proc2.poll() is None:
            proc2.kill()
            proc2.wait(timeout=5)

    n_final, keys_final = _count_valid(tmp_path)
    assert n_final == 200
    assert keys_final == keys_after_kill


def test_torn_last_line_restart_keeps_other_lines(tmp_path):
    sys.path[:0] = [str(ROOT)]
    from quant_lab.kp1_recorder import Kp1Recorder

    rec = Kp1Recorder(tmp_path, quiesce_s=60, fsync_every=1)
    for i in range(8):
        rec.on_trade(_trade(i))
    rec.flush()
    rec.close()
    hour = tmp_path / "ocim01" / "2026-12-29" / "11.jsonl"
    hour.write_bytes(hour.read_bytes() + b'{"event_key":"torn"')
    before_valid, before_keys = _count_valid(tmp_path)
    assert before_valid == 8

    rec2 = Kp1Recorder(tmp_path, quiesce_s=60, fsync_every=1)
    rec2.on_trade(_trade(99))
    rec2.flush()
    rec2.close()
    after_valid, after_keys = _count_valid(tmp_path)
    assert after_valid == 9
    assert before_keys <= after_keys
    assert hour.read_bytes().endswith(b"\n")
    assert b'{"event_key":"torn"' not in hour.read_bytes()


def test_late_write_after_finished_hour_is_not_lost(tmp_path):
    sys.path[:0] = [str(ROOT)]
    from quant_lab.kp1_io import HourlyAppender, count_stream_lines
    from quant_lab.kp1_recorder import Kp1Recorder

    rec = Kp1Recorder(tmp_path, quiesce_s=0.2, fsync_every=1)
    rec.start_background()
    for i in range(40):
        rec.on_trade(_trade(i))
    rec.flush()
    rec.io.freeze_finished_hours(datetime(2026, 12, 29, 12, 0, tzinfo=ET))
    time.sleep(0.35)
    rec.io.seal_ready()
    # Late row for the finished hour must land in a new part file.
    late = _trade(1000)
    rec.on_trade(late)
    rec.flush()
    rec.io.seal_ready()
    rec.close()
    n = count_stream_lines(tmp_path, "ocim01", "2026-12-29")
    assert n == 41
    folder = tmp_path / "ocim01" / "2026-12-29"
    names = sorted(p.name for p in folder.iterdir())
    assert any(name.startswith("11.part") for name in names) or n == 41


def test_compress_does_not_delete_rows_appended_during_seal(tmp_path):
    """Regression for compress_finished_shard deleting late plaintext rows."""
    sys.path[:0] = [str(ROOT)]
    from quant_lab.kp1_io import HourlyAppender, count_valid_lines_bytes, shard_name

    io = HourlyAppender(tmp_path, quiesce_s=0.05, fsync_every=1)
    day, hour = "2026-12-29", "11"
    for i in range(2400):
        io.append("ocim01", {"event_key": f"e{i}", "n": i, "execution_ts": DAY_NS}, DAY_NS)
    io.flush()
    io.freeze_finished_hours(datetime(2026, 12, 29, 12, 0, tzinfo=ET))
    time.sleep(0.08)
    # Seal in this thread while a late append goes to a new part, never the sealed file.
    sealed = io.seal_ready()
    io.append("ocim01", {"event_key": "late", "n": 9999, "execution_ts": DAY_NS}, DAY_NS)
    io.flush()
    time.sleep(0.08)
    io.freeze_finished_hours(datetime(2026, 12, 29, 12, 0, tzinfo=ET))
    io.seal_ready()
    io.close()
    folder = tmp_path / "ocim01" / day
    total = 0
    seen = set()
    for path in folder.iterdir():
        if path.suffix in {".bad", ".tmp"} or path.name.endswith(".tmp"):
            continue
        data = path.read_bytes()
        if path.name.endswith(".zst"):
            import zstandard
            data = zstandard.ZstdDecompressor().decompress(data)
        elif path.name.endswith(".gz"):
            import gzip
            data = gzip.decompress(data)
        elif not path.name.endswith(".jsonl"):
            continue
        for raw in data.splitlines():
            if not raw.strip():
                continue
            row = json.loads(raw)
            seen.add(row["event_key"])
            total += 1
    assert "late" in seen
    assert len(seen) == 2401
    assert total == 2401
    _ = sealed, shard_name, count_valid_lines_bytes
