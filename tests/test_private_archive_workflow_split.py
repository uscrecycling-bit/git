from __future__ import annotations

import gzip
import json
import re
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from quant_lab.ocim_v3 import archive
from quant_lab.ocim_v3.oi_snapshot import option_oi_input_snapshot
from scripts.check_staged_blob_sizes import validate_sizes
from scripts.verify_option_archive import verify_raw_stage
import scripts.verify_option_archive as verify_module


ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "option-trades-store.yml"
LEGACY_OI = ROOT / ".github" / "workflows" / "option-oi.yml"


def test_raw_archive_is_committed_before_tickets_and_oi_uses_legacy_lock():
    text = WORKFLOW.read_text(encoding="utf-8")
    sections = {name: body for name, body in re.findall(r"(?ms)^  ([a-z_]+):\n(.*?)(?=^  [a-z_]+:\n|\Z)", text.split("\njobs:\n", 1)[1])}
    raw, tickets, oi = (sections[name] for name in ("options_raw", "option_tickets", "open_interest"))
    assert "verify_option_archive.py" in raw
    assert "option_tickets_store.py" not in raw
    assert "check_staged_blob_sizes.py" in raw
    assert "needs: options_raw" in tickets and "option_tickets_store.py" in tickets
    assert "needs: options_raw" in oi and "option_oi_snapshot.py" in oi
    assert "group: option-trades-store" in oi
    assert "group: option-trades-store" in LEGACY_OI.read_text(encoding="utf-8")
    assert "RAW_MANIFEST_SHA256" in oi and "pyarrow" in raw
    assert "archive_commit: ${{ steps.publish.outputs.commit_sha }}" in raw
    assert "RAW_ARCHIVE_COMMIT" in tickets and "option_tickets_snapshot.py" in tickets
    assert "option_tickets_store.py private \"$RAW_ARCHIVE_DAY\"" in tickets
    assert "--expected-manifest-sha256" in tickets and "--expected-manifest-sha256" in oi


def test_current_archive_is_split_checked_and_incremental_replay_is_idempotent(tmp_path):
    rows = [{"event_key": f"evt-{i}", "symbol": "TEST", "execution_ts": i + 1000, "payload": "x" * 20} for i in range(5)]
    first = archive.write_archive(
        tmp_path, "2026-12-28", trades=rows, quotes=[], matches=[], combos=[],
        format="jsonl.gz", max_shard_bytes=600,
    )
    checked = archive.verify_archive(tmp_path, "2026-12-28")
    assert checked["manifest_sha256"]
    assert archive.read_day_table(tmp_path / "option_ocim_trades", "2026-12-28") == rows
    replay = archive.write_archive(
        tmp_path, "2026-12-28", trades=rows, quotes=[], matches=[], combos=[],
        format="jsonl.gz", max_shard_bytes=600,
    )
    assert replay["idempotent"] is True
    added = {"event_key": "incremental", "symbol": "TEST", "execution_ts": 2000}
    archive.write_archive(
        tmp_path, "2026-12-28", trades=[added], quotes=[], matches=[], combos=[],
        format="jsonl.gz", max_shard_bytes=600,
    )
    expected = rows + [added]
    assert archive.read_day_table(tmp_path / "option_ocim_trades", "2026-12-28") == expected
    replay_added = archive.write_archive(
        tmp_path, "2026-12-28", trades=[added], quotes=[], matches=[], combos=[],
        format="jsonl.gz", max_shard_bytes=600,
    )
    assert replay_added["idempotent"] is True
    assert archive.read_day_table(tmp_path / "option_ocim_trades", "2026-12-28") == expected


def test_reader_supports_legacy_single_file_manifest(tmp_path):
    day = "2026-12-28"
    table = "option_ocim_trades"
    path = tmp_path / table / f"{day}.jsonl.gz"
    path.parent.mkdir(parents=True)
    rows = [{"symbol": "TEST", "execution_ts": 1}]
    blob = gzip.compress((json.dumps(rows[0]) + "\n").encode(), mtime=0)
    path.write_bytes(blob)
    manifest = {
        "schema_version": "sqrc-ocim-01-archive-v1",
        "day": day,
        "files": {table: {"path": f"{table}/{day}.jsonl.gz", "rows": 1, "sha256": archive.sha256_bytes(blob)}},
    }
    box = tmp_path / "option_ocim_quality"
    box.mkdir()
    (box / f"{day}.manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert archive.read_day_table(tmp_path / table, day) == rows


def test_manifest_corruption_blocks_raw_stage(tmp_path, monkeypatch):
    monkeypatch.setattr(verify_module.ss, "session_schedule", lambda *_: {"2026-12-28": {"open": 1, "close": 2}})
    monkeypatch.setenv("APCA_API_KEY_ID", "test-only")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "test-only")
    day = "2026-12-28"
    (tmp_path / "option_trades").mkdir()
    pd.DataFrame([{"日期": day, "合约": "TEST261231C00100000"}]).to_csv(tmp_path / "option_trades" / f"{day}.csv", index=False)
    archive.write_archive(tmp_path, day, trades=[{"event_key": "a"}], quotes=[], matches=[], combos=[], format="jsonl.gz")
    manifest = json.loads((tmp_path / "option_ocim_quality" / f"{day}.manifest.json").read_text(encoding="utf-8"))
    entry = manifest["files"]["option_ocim_trades"]
    shard = entry["shards"][0]
    path = tmp_path / "option_ocim_trades" / shard["path"]
    original_blob = path.read_bytes()
    path.write_bytes(original_blob + b"bad")
    with pytest.raises(ValueError, match="checksum"):
        verify_raw_stage(tmp_path, day)
    path.write_bytes(original_blob)
    with pytest.raises(ValueError, match="manifest SHA"):
        verify_raw_stage(tmp_path, day, "0" * 64)


def test_first_new_day_snapshot_covers_current_contract_and_rejects_stale_input(tmp_path):
    day = "2026-12-29"
    archive.write_archive(
        tmp_path, day, trades=[{"event_key": "fresh-trade", "symbol": "NEW261231C00100000"}],
        quotes=[], matches=[], combos=[], format="jsonl.gz",
    )
    box = tmp_path / "option_trades"
    box.mkdir()
    pd.DataFrame([{"日期": day, "合约": "NEW261231C00100000", "代码": "NEW", "张数": 3}]).to_csv(box / f"{day}.csv", index=False)
    manifest = tmp_path / "option_ocim_quality" / f"{day}.manifest.json"
    result = option_oi_input_snapshot(tmp_path, day, archive.sha256_file(manifest))
    assert result["archive_day"] == day and result["coverage_dates"] == [day]
    assert result["input_snapshot_sha256"]
    frame = pd.read_csv(box / f"{day}.csv")
    assert "NEW261231C00100000" in frame["合约"].tolist()
    with pytest.raises(ValueError, match="stale"):
        option_oi_input_snapshot(tmp_path, "2026-12-30", archive.sha256_file(manifest))


def test_staged_object_size_guard_fails_closed():
    validate_sizes([("small.csv", 10)], maximum=100)
    with pytest.raises(ValueError, match="exceed"):
        validate_sizes([("big.gz", 101)], maximum=100)


def test_rebase_retry_allows_two_independent_private_pushes(tmp_path):
    """No secrets: two writers rebase and retain both independent private changes."""
    remote = tmp_path / "remote.git"
    a, b = tmp_path / "a", tmp_path / "b"
    subprocess.run(["git", "init", "--bare", "--initial-branch=main", str(remote)], check=True, capture_output=True)
    subprocess.run(["git", "clone", str(remote), str(a)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(a), "config", "user.name", "test"], check=True)
    subprocess.run(["git", "-C", str(a), "config", "user.email", "test@example.invalid"], check=True)
    (a / "base.txt").write_text("base", encoding="utf-8")
    subprocess.run(["git", "-C", str(a), "add", "base.txt"], check=True)
    subprocess.run(["git", "-C", str(a), "commit", "-m", "base"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(a), "push", "-u", "origin", "main"], check=True, capture_output=True)
    subprocess.run(["git", "clone", str(remote), str(b)], check=True, capture_output=True)
    for clone in (a, b):
        subprocess.run(["git", "-C", str(clone), "config", "user.name", "test"], check=True)
        subprocess.run(["git", "-C", str(clone), "config", "user.email", "test@example.invalid"], check=True)
    (a / "a.txt").write_text("a", encoding="utf-8")
    subprocess.run(["git", "-C", str(a), "add", "a.txt"], check=True)
    subprocess.run(["git", "-C", str(a), "commit", "-m", "writer a"], check=True, capture_output=True)
    (b / "b.txt").write_text("b", encoding="utf-8")
    subprocess.run(["git", "-C", str(b), "add", "b.txt"], check=True)
    subprocess.run(["git", "-C", str(b), "commit", "-m", "writer b"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(a), "push"], check=True, capture_output=True)
    rejected = subprocess.run(["git", "-C", str(b), "push"], capture_output=True)
    assert rejected.returncode != 0
    subprocess.run(["git", "-C", str(b), "pull", "--rebase"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(b), "push"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(a), "pull", "--ff-only"], check=True, capture_output=True)
    assert (a / "a.txt").read_text(encoding="utf-8") == "a"
    assert (a / "b.txt").read_text(encoding="utf-8") == "b"

def test_missing_required_manifest_table_fails_closed(tmp_path):
    day = "2026-12-28"
    archive.write_archive(tmp_path, day, trades=[{"event_key": "a", "execution_ts": 10}], quotes=[], matches=[], combos=[], format="jsonl.gz")
    manifest_path = tmp_path / "option_ocim_quality" / f"{day}.manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["files"]["option_ocim_quotes"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="required table entry missing"):
        archive.verify_archive(tmp_path, day)


def test_duplicate_shard_path_and_bad_time_range_fail_closed(tmp_path):
    day = "2026-12-28"
    archive.write_archive(tmp_path, day, trades=[{"event_key": "a", "execution_ts": 10}], quotes=[], matches=[], combos=[], format="jsonl.gz")
    manifest_path = tmp_path / "option_ocim_quality" / f"{day}.manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = manifest["files"]["option_ocim_trades"]
    entry["shards"].append(dict(entry["shards"][0]))
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate archive shard path"):
        archive.verify_archive(tmp_path, day)
    entry["shards"].pop()
    entry["shards"][0]["first_ts"] = 11
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="time range mismatch"):
        archive.verify_archive(tmp_path, day)


def test_duplicate_event_key_across_shards_fails_closed(tmp_path):
    import hashlib

    day = "2026-12-28"
    def payload(seed):
        return "".join(hashlib.sha256(f"{seed}:{i}".encode()).hexdigest() for i in range(100))
    archive.write_archive(
        tmp_path, day,
        trades=[
            {"event_key": "duplicate", "execution_ts": 10, "payload": payload(1)},
            {"event_key": "duplicate", "execution_ts": 20, "payload": payload(2)},
        ],
        quotes=[], matches=[], combos=[], format="jsonl.gz", max_shard_bytes=5000,
    )
    manifest = json.loads((tmp_path / "option_ocim_quality" / f"{day}.manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["files"]["option_ocim_trades"]["shards"]) == 2
    with pytest.raises(ValueError, match="duplicate event_key"):
        archive.verify_archive(tmp_path, day)


def test_ticket_snapshot_records_raw_commit_and_input_hashes(tmp_path, monkeypatch):
    from quant_lab.ocim_v3.ticket_snapshot import option_tickets_input_snapshot

    day = "2026-12-28"
    archive.write_archive(tmp_path, day, trades=[{"event_key": "a", "execution_ts": 10}], quotes=[], matches=[], combos=[], format="jsonl.gz")
    (tmp_path / "option_trades").mkdir()
    pd.DataFrame([{"日期": day, "合约": "TEST261231C00100000"}]).to_csv(tmp_path / "option_trades" / f"{day}.csv", index=False)
    (tmp_path / "option_market").mkdir()
    pd.DataFrame([{"日期": day, "代码": "TEST"}]).to_csv(tmp_path / "option_market" / f"{day}.csv", index=False)
    monkeypatch.setattr("subprocess.check_output", lambda *args, **kwargs: "private-sha\n")
    result = option_tickets_input_snapshot(tmp_path, day, archive.sha256_file(tmp_path / "option_ocim_quality" / f"{day}.manifest.json"), "raw-sha")
    assert result["raw_archive_commit"] == "raw-sha"
    assert result["private_input_commit"] == "private-sha"
    assert result["input_files"]["option_trades/2026-12-28.csv"] is not None
    assert result["input_snapshot_sha256"]
