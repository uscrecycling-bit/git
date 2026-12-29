"""Hourly ET recording shards: rotation, compress, crash recovery, mixed readers."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab.live_record_io import (  # noqa: E402
    append_day_records,
    compress_finished_shard,
    current_hour_shard_path,
    iter_day_records,
    list_closed_hour_files,
    list_day_files,
    list_day_storage_files,
    load_closed_hour_records,
    load_day_records,
    load_sidecar,
    override_now_et,
    sweep_finished_shards,
    wait_compress,
    write_day_records,
)
from quant_lab.ocim_v3.archive import write_day_parquet  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402
from quant_lab.ocim_v3.recording import RECORD_FIELDS, append_jsonl, build_record  # noqa: E402
from quant_lab.recording_cleanup import CleanupReport, cleanup_live_window  # noqa: E402

ET = ZoneInfo("America/New_York")
DAY = "2026-12-28"
SYM = "NVDA270115C00200000"
NS = 1_798_473_600_000_000_123  # 2026-12-28 11:00 ET


@pytest.fixture(autouse=True)
def _reset_clock():
    override_now_et(None)
    yield
    override_now_et(None)


def _full_record(i: int, ns: int | None = None) -> dict:
    stamp = NS + i * 1_000_000 if ns is None else ns
    return build_record(
        source="synthetic",
        symbol=SYM,
        price=10.10,
        size=1500,
        execution_ts=stamp,
        received_at=stamp + 40,
        condition="f",
        exchange="C",
        trade_id=f"t{i}",
        bid=9.90,
        ask=10.10,
        bid_size=12,
        ask_size=15,
        quote_ts=stamp - 80_000_000,
        underlying="NVDA",
        underlying_price=138.42,
        iv=0.412,
        delta=0.51,
        gamma=0.02,
        vega=0.18,
        theta=-0.04,
        oi=4200,
        oi_asof="2026-12-27",
    )


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0


def test_current_hour_stays_plain_and_rotates_on_et_boundary(tmp_path):
    override_now_et(datetime(2026, 12, 28, 10, 15, tzinfo=ET))
    append_day_records(tmp_path, DAY, [_full_record(1)])
    plain = tmp_path / DAY / "10.jsonl"
    assert plain.is_file()
    assert not (tmp_path / DAY / "10.jsonl.zst").exists()
    assert current_hour_shard_path(tmp_path, DAY) == plain

    override_now_et(datetime(2026, 12, 28, 11, 0, tzinfo=ET))
    append_day_records(tmp_path, DAY, [_full_record(2)])
    assert wait_compress()
    assert (tmp_path / DAY / "10.jsonl.zst").is_file()
    assert not (tmp_path / DAY / "10.jsonl").exists()
    assert (tmp_path / DAY / "11.jsonl").is_file()
    assert not (tmp_path / DAY / "11.jsonl.zst").exists()
    rows = load_day_records(tmp_path, DAY)
    assert [r["trade_id"] for r in rows] == ["t1", "t2"]
    for field in RECORD_FIELDS:
        assert field in rows[0]


def test_dst_spring_forward_skips_missing_hour(tmp_path):
    # 2026-03-08 02:00 ET does not exist. 01:30 is still hour 01; 03:00 closes it.
    day = "2026-03-08"
    override_now_et(datetime(2026, 3, 8, 1, 30, tzinfo=ET))
    append_day_records(tmp_path, day, [_full_record(1)])
    assert (tmp_path / day / "01.jsonl").is_file()
    override_now_et(datetime(2026, 3, 8, 3, 0, tzinfo=ET))
    append_day_records(tmp_path, day, [_full_record(2)])
    assert wait_compress()
    assert (tmp_path / day / "01.jsonl.zst").is_file()
    assert not (tmp_path / day / "02.jsonl").exists()
    assert (tmp_path / day / "03.jsonl").is_file()
    assert [r["trade_id"] for r in load_day_records(tmp_path, day)] == ["t1", "t2"]


def test_dst_fall_back_keeps_repeated_hour_open(tmp_path):
    # 2026-11-01 01:00 happens twice. Both wall-clock 01 hours stay in 01.jsonl.
    day = "2026-11-01"
    first = datetime(2026, 11, 1, 1, 30, tzinfo=ET, fold=0)
    second = datetime(2026, 11, 1, 1, 30, tzinfo=ET, fold=1)
    override_now_et(first)
    append_day_records(tmp_path, day, [_full_record(1)])
    override_now_et(second)
    append_day_records(tmp_path, day, [_full_record(2)])
    assert (tmp_path / day / "01.jsonl").is_file()
    assert not (tmp_path / day / "01.jsonl.zst").exists()
    override_now_et(datetime(2026, 11, 1, 2, 0, tzinfo=ET))
    append_day_records(tmp_path, day, [_full_record(3)])
    assert wait_compress()
    assert (tmp_path / day / "01.jsonl.zst").is_file()
    assert [r["trade_id"] for r in load_day_records(tmp_path, day)] == ["t1", "t2", "t3"]


def test_compress_then_delete_only_after_verify(tmp_path):
    override_now_et(datetime(2026, 12, 28, 10, 5, tzinfo=ET))
    recs = [_full_record(i) for i in range(5)]
    append_day_records(tmp_path, DAY, recs)
    plain = tmp_path / DAY / "10.jsonl"
    original = plain.read_bytes()
    override_now_et(datetime(2026, 12, 28, 11, 0, tzinfo=ET))
    assert compress_finished_shard(tmp_path, DAY, "10")
    zst = tmp_path / DAY / "10.jsonl.zst"
    assert zst.is_file()
    assert not plain.exists()
    restored = b"".join(
        (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        for row in load_day_records(tmp_path, DAY)
    )
    assert restored == original
    assert len(load_day_records(tmp_path, DAY)) == 5


def test_crash_leaves_plain_and_startup_sweep_compresses(tmp_path):
    override_now_et(datetime(2026, 12, 28, 10, 5, tzinfo=ET))
    append_day_records(tmp_path, DAY, [_full_record(1), _full_record(2)])
    plain = tmp_path / DAY / "10.jsonl"
    override_now_et(datetime(2026, 12, 28, 11, 0, tzinfo=ET))
    # Simulate an interrupted compress: leftover tmp + unfinished zst, plain still present.
    (tmp_path / DAY / "10.jsonl.zst.tmp").write_bytes(b"partial")
    (tmp_path / DAY / "10.jsonl.zst").write_bytes(b"not-valid-zstd")
    assert plain.is_file()
    rows = load_day_records(tmp_path, DAY)
    assert [r["trade_id"] for r in rows] == ["t1", "t2"]
    sweep_finished_shards(tmp_path)
    assert wait_compress()
    # Unreadable compressed sibling: fail closed, keep the plain shard.
    assert plain.is_file()
    assert (tmp_path / DAY / "10.jsonl.zst").is_file()
    assert not (tmp_path / DAY / "10.jsonl.zst.tmp").exists()
    assert [r["trade_id"] for r in load_day_records(tmp_path, DAY)] == ["t1", "t2"]


def test_mixed_legacy_and_hourly_shards_keep_every_record(tmp_path):
    legacy = [_full_record(1)]
    append_jsonl(tmp_path / f"{DAY}.jsonl", legacy)
    override_now_et(datetime(2026, 12, 28, 11, 10, tzinfo=ET))
    append_day_records(tmp_path, DAY, [_full_record(2)])
    override_now_et(datetime(2026, 12, 28, 12, 0, tzinfo=ET))
    append_day_records(tmp_path, DAY, [_full_record(3)])
    assert wait_compress()
    ids = [r["trade_id"] for r in load_sidecar(tmp_path / f"{DAY}.jsonl")]
    assert ids == ["t1", "t2", "t3"]
    streamed = [r["trade_id"] for r in iter_day_records(tmp_path, DAY)]
    assert streamed == ids
    single = tmp_path / "single.jsonl"
    append_jsonl(single, [_full_record(1), _full_record(2), _full_record(3)])
    assert len(load_day_records(tmp_path, DAY)) == len(single.read_text(encoding="utf-8").splitlines())


def test_gzip_fallback_when_zstd_missing(tmp_path, monkeypatch):
    monkeypatch.setattr("quant_lab.live_record_io.zstd_available", lambda: False)
    override_now_et(datetime(2026, 12, 28, 10, 5, tzinfo=ET))
    append_day_records(tmp_path, DAY, [_full_record(1)])
    override_now_et(datetime(2026, 12, 28, 11, 0, tzinfo=ET))
    append_day_records(tmp_path, DAY, [_full_record(2)])
    assert wait_compress()
    assert (tmp_path / DAY / "10.jsonl.gz").is_file()
    assert not (tmp_path / DAY / "10.jsonl").exists()
    assert [r["trade_id"] for r in load_day_records(tmp_path, DAY)] == ["t1", "t2"]


def test_closed_hours_are_eligible_for_intraday_archive(tmp_path):
    override_now_et(datetime(2026, 12, 28, 10, 5, tzinfo=ET))
    append_day_records(tmp_path, DAY, [_full_record(1)])
    override_now_et(datetime(2026, 12, 28, 11, 0, tzinfo=ET))
    append_day_records(tmp_path, DAY, [_full_record(2)])
    assert wait_compress()
    closed = list_closed_hour_files(tmp_path, DAY)
    assert closed and all(p.name.startswith("10.") for p in closed)
    assert [r["trade_id"] for r in load_closed_hour_records(tmp_path, DAY)] == ["t1"]
    assert [r["trade_id"] for r in load_day_records(tmp_path, DAY)] == ["t1", "t2"]


def test_hydrate_and_restart_read_hourly_shards(tmp_path):
    from quant_lab import alpaca_data as ad
    from quant_lab import live_tape as lt

    override_now_et(datetime(2026, 12, 28, 11, 10, tzinfo=ET))
    rec = _full_record(1)
    rec["trade_id"] = "hyd-1"
    rec["condition"] = ""
    rec["condition_flags"] = {}
    append_day_records(tmp_path / "ocim01", DAY, [rec])
    bounds = (pd.Timestamp(f"{DAY} 09:30", tz=ad.NY), pd.Timestamp(f"{DAY} 16:00", tz=ad.NY))
    tape = lt.Tape(["NVDA"])
    tape.nbbo_dir = tmp_path / "nbbo"
    tape.dark_dir = tmp_path / "dark"
    tape.ocim01_dir = tmp_path / "ocim01"
    tape.paths = {"NVDA": pd.Series([140.0], index=[bounds[0]])}
    tape.ratio = {}
    tape.set_watchlist(["NVDA"])
    tape.option_live = lambda: False
    tape.active = lambda: False
    tape._allow_rest_snapshot = False
    tape.reset_stock(DAY, bounds)
    tape.reset_option(DAY, bounds)
    restored = tape.options.all()
    assert restored, "restart must restore large orders from hourly shards"
    assert restored[0]["q"][0] == 9.90 and restored[0]["q"][1] == 10.10
    raw = list(tape.iter_ocim01_raw())
    assert raw and raw[0]["trade_id"] == "hyd-1"
    assert raw[0]["iv"] == 0.412 and raw[0]["oi"] == 4200


class _FakeArchive:
    def __init__(self, files):
        self.files = files

    def list_dir(self, repo: str, path: str) -> list[dict]:
        prefix = path.rstrip("/") + "/"
        names = []
        for (r, p), _ in self.files.items():
            if r == repo and p.startswith(prefix) and "/" not in p[len(prefix):]:
                names.append({"name": p[len(prefix):], "type": "file"})
        return names

    def get_bytes(self, repo: str, path: str):
        return self.files.get((repo, path))


def test_cleanup_treats_day_as_all_hourly_shards(tmp_path):
    live = tmp_path / "live_window"
    ocim = live / "ocim01"
    rows = []
    for i in range(2):
        rec = _full_record(i)
        rec["event_key"] = f"ek{i}"
        rows.append(rec)
    override_now_et(datetime(2026, 12, 27, 10, 5, tzinfo=ET))
    append_day_records(ocim, "2026-12-27", rows[:1])
    override_now_et(datetime(2026, 12, 27, 11, 5, tzinfo=ET))
    append_day_records(ocim, "2026-12-27", rows[1:])
    override_now_et(datetime(2026, 12, 27, 12, 0, tzinfo=ET))
    sweep_finished_shards(ocim)
    assert wait_compress()
    assert (ocim / "2026-12-27" / "10.jsonl.zst").is_file()
    assert (ocim / "2026-12-27" / "11.jsonl.zst").is_file()
    shard_dir = tmp_path / "archive" / "option_ocim_trades"
    write_day_parquet(shard_dir, "2026-12-27", rows, max_shard_bytes=45 * 1024 * 1024)
    parquet = next(shard_dir.glob("2026-12-27*.parquet"))
    client = _FakeArchive({("uscrecycling-bit/sqrc-data", f"option_ocim_trades/{parquet.name}"): parquet.read_bytes()})
    now = datetime(2026, 12, 29, 21, 0, tzinfo=timezone.utc)
    for path in list_day_storage_files(ocim, "2026-12-27"):
        ts = (now - timedelta(hours=6)).timestamp()
        path.touch()
        import os
        os.utime(path, (ts, ts))
    report = CleanupReport(dry_run=False)
    cleanup_live_window(live, client, today_et="2026-12-29", today_utc="2026-12-29", now=now, delete=True, report=report)
    leftover = [p for p in list_day_storage_files(ocim, "2026-12-27") if p.exists() and p.name != ".full"]
    assert leftover == []
    assert any(d.action == "delete" for d in report.decisions)


def test_cleanup_never_deletes_today_or_open_hour(tmp_path):
    live = tmp_path / "live_window"
    ocim = live / "ocim01"
    override_now_et(datetime(2026, 12, 29, 14, 10, tzinfo=ET))
    rec = _full_record(1)
    rec["event_key"] = "today-1"
    append_day_records(ocim, "2026-12-29", [rec])
    report = CleanupReport(dry_run=False)
    now = datetime(2026, 12, 29, 19, 10, tzinfo=timezone.utc)
    cleanup_live_window(live, _FakeArchive({}), today_et="2026-12-29", today_utc="2026-12-29", now=now, delete=True, report=report)
    assert (ocim / "2026-12-29" / "14.jsonl").is_file()
    assert any(d.action == "skip" and "today" in d.reason for d in report.decisions)


def test_reader_follows_compressed_sibling_if_plain_vanishes(tmp_path):
    override_now_et(datetime(2026, 12, 28, 10, 5, tzinfo=ET))
    append_day_records(tmp_path, DAY, [_full_record(1), _full_record(2)])
    plain = tmp_path / DAY / "10.jsonl"
    assert plain.is_file()
    override_now_et(datetime(2026, 12, 28, 11, 0, tzinfo=ET))
    assert compress_finished_shard(tmp_path, DAY, "10")
    assert not plain.exists()
    # A reader that listed the plain path before compress must still see every row.
    rows = load_sidecar(plain)
    assert [r["trade_id"] for r in rows] == ["t1", "t2"]
    streamed = [r["trade_id"] for r in iter_day_records(tmp_path, DAY)]
    assert streamed == ["t1", "t2"]


def test_rewrite_snapshot_does_not_duplicate_legacy(tmp_path):
    append_jsonl(tmp_path / f"{DAY}.jsonl", [_full_record(1)])
    write_day_records(tmp_path, DAY, [_full_record(1), _full_record(2)])
    ids = [r["trade_id"] for r in load_day_records(tmp_path, DAY)]
    assert ids == ["t1", "t2"]
