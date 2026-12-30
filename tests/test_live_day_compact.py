"""After-close compact of finished 看盘 day JSONL into hourly gzip shards."""
from __future__ import annotations

import gzip
import json
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab.live_day_compact import (  # noqa: E402
    canonical_hash,
    compact_day,
    compact_live_window,
    in_market_hours_gate,
    set_crash_hook,
)
from quant_lab.live_record_io import (  # noqa: E402
    iter_day_records,
    list_day_files,
    load_day_records,
    load_sidecar,
    override_now_et,
)
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402
from quant_lab.ocim_v3.disk_book import DiskOcimBook, index_path  # noqa: E402
from quant_lab.ocim_v3.recording import append_jsonl, build_record  # noqa: E402

ET = ZoneInfo("America/New_York")
DAY = "2026-12-28"
TODAY = "2026-12-30"
SYM = "NVDA270115C00200000"
# 2026-12-28 11:00 ET and 12:00 ET
NS_10 = 1_798_473_600_000_000_123
NS_11 = NS_10 + 3_600_000_000_000


@pytest.fixture(autouse=True)
def _reset():
    override_now_et(None)
    set_crash_hook(None)
    yield
    override_now_et(None)
    set_crash_hook(None)


def _after_close() -> datetime:
    return datetime(2026, 12, 30, 18, 0, tzinfo=ET)


def _rec(i: int, ns: int) -> dict:
    return build_record(
        source="synthetic",
        symbol=SYM,
        price=10.10,
        size=1500,
        execution_ts=ns + i * 1_000_000,
        received_at=ns + i * 1_000_000 + 40,
        condition="f",
        exchange="C",
        trade_id=f"t{i}",
        bid=9.90,
        ask=10.10,
        bid_size=12,
        ask_size=15,
        quote_ts=ns + i * 1_000_000 - 80_000_000,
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


def _write_day(store: Path, rows: list[dict], day: str = DAY) -> Path:
    store.mkdir(parents=True, exist_ok=True)
    path = store / f"{day}.jsonl"
    append_jsonl(path, rows)
    return path


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0


def test_round_trip_counts_hashes_and_archive(tmp_path):
    store = tmp_path / "ocim01"
    rows = [_rec(1, NS_10), _rec(2, NS_10), _rec(3, NS_11)]
    original = _write_day(store, rows)
    before = load_day_records(store, DAY)
    got = compact_day(store, DAY, now=_after_close())
    assert got["ok"] and got["reason"] == "compacted"
    assert not original.exists()
    archived = store / "_raw_archive" / f"{DAY}.jsonl"
    assert archived.is_file()
    assert archived.read_text(encoding="utf-8") == "".join(
        json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows
    )
    shards = sorted((store / DAY).glob("*.jsonl.gz"))
    assert {p.name for p in shards} == {"11.jsonl.gz", "12.jsonl.gz"}
    manifest = json.loads((store / DAY / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "verified"
    assert manifest["source_count"] == 3
    assert sum(item["count"] for item in manifest["shards"]) == 3
    restored = []
    for path in shards:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            restored.extend(json.loads(line) for line in fh if line.strip())
        assert path.stat().st_size < 100 * 1024 * 1024
    assert len(restored) == 3
    assert canonical_hash(restored) == canonical_hash(before)
    assert canonical_hash(restored) == manifest["canonical_sha256"]
    after = load_day_records(store, DAY)
    assert [r["trade_id"] for r in after] == [r["trade_id"] for r in before]
    assert [r["trade_id"] for r in load_sidecar(store / f"{DAY}.jsonl")] == ["t1", "t2", "t3"]
    assert [r["trade_id"] for r in iter_day_records(store, DAY)] == ["t1", "t2", "t3"]


def test_reader_parity_shards_versus_original(tmp_path):
    store = tmp_path / "ocim01"
    rows = [_rec(i, NS_10 if i < 4 else NS_11) for i in range(1, 7)]
    _write_day(store, rows)
    original_rows = list(load_day_records(store, DAY))
    compact_day(store, DAY, now=_after_close())
    shard_rows = list(load_day_records(store, DAY))
    assert canonical_hash(shard_rows) == canonical_hash(original_rows)
    assert len(shard_rows) == len(original_rows)


def test_fallback_to_archive_when_shards_missing(tmp_path):
    store = tmp_path / "ocim01"
    rows = [_rec(1, NS_10), _rec(2, NS_11)]
    _write_day(store, rows)
    compact_day(store, DAY, now=_after_close())
    for path in (store / DAY).glob("*.jsonl.gz"):
        path.unlink()
    (store / DAY / "manifest.json").unlink()
    files = list_day_files(store, DAY)
    assert any("_raw_archive" in str(p) for p in files)
    assert [r["trade_id"] for r in load_day_records(store, DAY)] == ["t1", "t2"]


def test_crash_in_the_middle_leaves_original(tmp_path):
    store = tmp_path / "ocim01"
    rows = [_rec(1, NS_10), _rec(2, NS_11)]
    original = _write_day(store, rows)
    before = original.read_bytes()

    def boom(stage: str) -> None:
        if stage.startswith("wrote:"):
            raise RuntimeError("killed")

    set_crash_hook(boom)
    got = compact_day(store, DAY, now=_after_close())
    assert got["ok"] is False
    assert original.is_file()
    assert original.read_bytes() == before
    assert not (store / "_raw_archive" / f"{DAY}.jsonl").exists()
    assert [r["trade_id"] for r in load_day_records(store, DAY)] == ["t1", "t2"]


def test_resume_after_crash_then_idempotent(tmp_path):
    store = tmp_path / "ocim01"
    rows = [_rec(1, NS_10), _rec(2, NS_11)]
    original = _write_day(store, rows)

    def boom(stage: str) -> None:
        if stage == "verified":
            raise RuntimeError("killed")

    set_crash_hook(boom)
    assert compact_day(store, DAY, now=_after_close())["ok"] is False
    assert original.is_file()
    set_crash_hook(None)
    first = compact_day(store, DAY, now=_after_close())
    assert first["ok"] and first["reason"] == "compacted"
    second = compact_day(store, DAY, now=_after_close())
    assert second["ok"] and second["reason"] == "already_compacted"
    assert (store / "_raw_archive" / f"{DAY}.jsonl").is_file()
    assert [r["trade_id"] for r in load_day_records(store, DAY)] == ["t1", "t2"]


def test_today_file_is_skipped(tmp_path):
    store = tmp_path / "ocim01"
    path = _write_day(store, [_rec(1, NS_10)], day=TODAY)
    before = path.read_bytes()
    got = compact_day(store, TODAY, now=_after_close())
    assert got["skipped"] and got["reason"] == "today_or_future"
    assert path.read_bytes() == before
    assert not (store / TODAY).exists()


def test_market_hours_gate_blocks_trading_day(tmp_path):
    store = tmp_path / "ocim01"
    path = _write_day(store, [_rec(1, NS_10)])
    noon = datetime(2026, 12, 30, 12, 0, tzinfo=ET)
    assert in_market_hours_gate(noon)
    report = compact_live_window(tmp_path, now=noon, stores=("ocim01",))
    assert report["skipped"] == "market_hours"
    assert path.is_file()
    weekend = datetime(2026, 12, 27, 12, 0, tzinfo=ET)  # Sunday
    assert not in_market_hours_gate(weekend)
    after = datetime(2026, 12, 30, 16, 21, tzinfo=ET)
    assert not in_market_hours_gate(after)
    got = compact_day(store, DAY, now=after)
    assert got["ok"] and got["reason"] == "compacted"


def test_nbbo_quotes_excluded(tmp_path):
    quotes = tmp_path / "nbbo_quotes"
    day_dir = quotes / DAY
    day_dir.mkdir(parents=True)
    raw = day_dir / "quotes.jsonl"
    raw.write_text('{"symbol":"X"}\n', encoding="utf-8")
    report = compact_live_window(tmp_path, now=_after_close(), stores=("nbbo_quotes", "ocim01"))
    assert any(item.get("reason") == "excluded_nbbo_quotes" for item in report["results"])
    assert raw.is_file()
    assert raw.read_text(encoding="utf-8") == '{"symbol":"X"}\n'
    assert not (quotes / "_raw_archive").exists()


def test_dry_run_writes_nothing(tmp_path):
    store = tmp_path / "ocim01"
    path = _write_day(store, [_rec(1, NS_10), _rec(2, NS_11)])
    before = path.read_bytes()
    got = compact_day(store, DAY, now=_after_close(), dry_run=True)
    assert got["ok"] and got["reason"] == "dry_run"
    assert path.read_bytes() == before
    assert not (store / DAY).exists()
    assert not (store / "_raw_archive").exists()


def test_day_index_sqlite_rebuilds_from_shards(tmp_path):
    store = tmp_path / "ocim01"
    rows = [_rec(1, NS_10), _rec(2, NS_11)]
    _write_day(store, rows)

    class Tape:
        ocim01_dir = store
        opt_day = DAY

    book = DiskOcimBook(Tape())
    assert book.rebuild_index() == 2
    compact_day(store, DAY, now=_after_close())
    book._index_ready_day = None
    assert book.rebuild_index() == 2
    con = sqlite3.connect(str(index_path(store, DAY)))
    try:
        n = con.execute("SELECT COUNT(*) FROM large_orders").fetchone()[0]
    finally:
        con.close()
    assert n == 2


def test_dark_store_compacts_too(tmp_path):
    store = tmp_path / "dark"
    store.mkdir()
    path = store / f"{DAY}.jsonl"
    rows = [
        {"ticker": "NVDA", "ns": NS_10, "price": 10.0, "size": 100000, "trade_id": "d1"},
        {"ticker": "NVDA", "ns": NS_11, "price": 10.1, "size": 100000, "trade_id": "d2"},
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    got = compact_day(store, DAY, now=_after_close())
    assert got["ok"]
    assert [r["trade_id"] for r in load_sidecar(path)] == ["d1", "d2"]


def test_cli_dry_run(tmp_path):
    from compact_finished_days import main

    store = tmp_path / "ocim01"
    _write_day(store, [_rec(1, NS_10)])
    rc = main(["--root", str(tmp_path), "--day", DAY, "--dry-run", "--now", "2026-12-30T18:00:00-05:00"])
    assert rc == 0
    assert (store / f"{DAY}.jsonl").is_file()
