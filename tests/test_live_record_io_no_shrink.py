"""Recorder rewrites must merge, never shrink, and keep Windows-safe replace."""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab.live_record_io import (  # noqa: E402
    _encode_lines,
    append_day_records,
    compress_finished_shard,
    load_day_records,
    merge_hour_records,
    override_now_et,
    refuse_row_shrink,
    wait_compress,
    write_day_records,
)

ET = ZoneInfo("America/New_York")
DAY = "2026-12-28"


@pytest.fixture(autouse=True)
def _reset_clock():
    override_now_et(None)
    yield
    override_now_et(None)


def _ns(hour: int, i: int = 0) -> int:
    return int(datetime(2026, 12, 28, hour, 5, tzinfo=ET).timestamp() * 1_000_000_000) + i


def _trade(i: int, hour: int = 10, **extra) -> dict:
    row = {
        "trade_id": f"t{i}",
        "execution_ts": _ns(hour, i),
        "symbol": "NVDA",
        "price": 10.0,
        "size": 1,
    }
    row.update(extra)
    return row


def _quote(i: int, hour: int = 2) -> dict:
    return {
        "symbol": "NVDA270115C00200000",
        "quote_ts": _ns(hour, i),
        "bid": 9.9,
        "ask": 10.1,
        "bid_size": 1,
        "ask_size": 2,
    }


def _finished_day_clock() -> None:
    override_now_et(datetime(2026, 12, 29, 10, 0, tzinfo=ET))


def test_compress_merges_existing_zst_with_later_plain_appends(tmp_path):
    _finished_day_clock()
    append_day_records(tmp_path, DAY, [_trade(i) for i in range(20)])
    assert wait_compress()
    zst = tmp_path / DAY / "10.jsonl.zst"
    assert zst.is_file()
    assert not (tmp_path / DAY / "10.jsonl").exists()

    append_day_records(tmp_path, DAY, [_trade(100 + i) for i in range(3)])
    assert wait_compress()
    plain = tmp_path / DAY / "10.jsonl"
    rows = load_day_records(tmp_path, DAY)
    assert [r["trade_id"] for r in rows] == [f"t{i}" for i in range(20)] + [f"t{100 + i}" for i in range(3)]
    assert zst.is_file()
    assert not plain.exists()

    # Same merge if a leftover plain file is compressed after the hour already has a .zst.
    plain.write_bytes(_encode_lines([_trade(200), _trade(201)]))
    assert zst.is_file() and plain.is_file()
    assert len(load_day_records(tmp_path, DAY)) == 25
    assert compress_finished_shard(tmp_path, DAY, "10")
    rows = load_day_records(tmp_path, DAY)
    assert [r["trade_id"] for r in rows][-2:] == ["t200", "t201"]
    assert len(rows) == 25
    assert not plain.exists()


def test_compress_keeps_both_files_when_merge_would_shrink(tmp_path, monkeypatch, caplog):
    _finished_day_clock()
    append_day_records(tmp_path, DAY, [_trade(i) for i in range(8)])
    assert wait_compress()
    zst = tmp_path / DAY / "10.jsonl.zst"
    plain = tmp_path / DAY / "10.jsonl"
    plain.write_bytes(_encode_lines([_trade(50), _trade(51)]))
    zst_before = zst.read_bytes()
    plain_before = plain.read_bytes()

    monkeypatch.setattr(
        "quant_lab.live_record_io._merge_jsonl_lines",
        lambda first, second: list(second),
    )
    with caplog.at_level("WARNING"):
        assert compress_finished_shard(tmp_path, DAY, "10") is False
    assert zst.read_bytes() == zst_before
    assert plain.read_bytes() == plain_before
    assert "refusing rewrite that would shrink" in caplog.text
    assert len(load_day_records(tmp_path, DAY)) == 10


def test_write_day_records_partial_list_keeps_other_hours_and_rows(tmp_path):
    _finished_day_clock()
    rows = [_trade(i, hour=10) for i in range(10)] + [_trade(100 + i, hour=11) for i in range(10)]
    write_day_records(tmp_path, DAY, rows)
    assert len(load_day_records(tmp_path, DAY)) == 20
    assert (tmp_path / DAY / "10.jsonl.zst").is_file()
    assert (tmp_path / DAY / "11.jsonl.zst").is_file()

    write_day_records(tmp_path, DAY, [_trade(100, hour=11)])
    kept = load_day_records(tmp_path, DAY)
    assert len(kept) == 20
    assert (tmp_path / DAY / "10.jsonl.zst").is_file()
    assert {r["trade_id"] for r in kept} == {f"t{i}" for i in range(10)} | {f"t{100 + i}" for i in range(10)}


def test_write_day_records_newer_trade_id_wins_and_quotes_dedupe_by_line(tmp_path):
    from quant_lab.live_record_io import pick_preferred_records

    _finished_day_clock()
    write_day_records(tmp_path, DAY, [_trade(1, side="unk"), _trade(2, side="unk")])
    write_day_records(tmp_path, DAY, [_trade(1, side="buy")])
    stored = load_day_records(tmp_path, DAY, collapse=False)
    assert len(stored) == 3
    rows = pick_preferred_records(stored, lambda r: r.get("trade_id"))
    assert set(rows) == {"t1", "t2"}
    assert rows["t1"]["side"] == "buy"
    assert rows["t2"]["side"] == "unk"

    quotes = tmp_path / "quotes"
    write_day_records(quotes, DAY, [_quote(1), _quote(2)])
    write_day_records(quotes, DAY, [_quote(2), _quote(3)])
    loaded = load_day_records(quotes, DAY)
    assert len(loaded) == 3
    assert [q["quote_ts"] for q in loaded] == [_quote(1)["quote_ts"], _quote(2)["quote_ts"], _quote(3)["quote_ts"]]


def test_rewrite_guard_refuses_shrink_unless_allow_shrink(tmp_path, monkeypatch, caplog):
    _finished_day_clock()
    write_day_records(tmp_path, DAY, [_trade(i) for i in range(6)])
    original = load_day_records(tmp_path, DAY)
    assert len(original) == 6

    monkeypatch.setattr(
        "quant_lab.live_record_io.merge_hour_records",
        lambda existing, incoming: list(incoming),
    )
    with caplog.at_level("WARNING"):
        write_day_records(tmp_path, DAY, [_trade(0)])
    assert [r["trade_id"] for r in load_day_records(tmp_path, DAY)] == [r["trade_id"] for r in original]
    assert "refusing rewrite that would shrink" in caplog.text

    write_day_records(tmp_path, DAY, [_trade(0)], allow_shrink=True)
    shrunk = load_day_records(tmp_path, DAY)
    assert [r["trade_id"] for r in shrunk] == ["t0"]


def test_successful_os_replace_does_not_drop_merged_rows(tmp_path, monkeypatch):
    """Windows fsync fix made os.replace succeed; that path must keep every row."""
    replaced: list[tuple[str, str]] = []
    real_replace = os.replace

    def tracking_replace(src, dst):
        replaced.append((str(src), str(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", tracking_replace)
    monkeypatch.setattr("quant_lab.live_record_io.os.replace", tracking_replace)

    _finished_day_clock()
    append_day_records(tmp_path, DAY, [_trade(i) for i in range(12)])
    assert wait_compress()
    assert (tmp_path / DAY / "10.jsonl.zst").is_file()
    (tmp_path / DAY / "10.jsonl").write_bytes(_encode_lines([_trade(80), _trade(81)]))
    assert compress_finished_shard(tmp_path, DAY, "10")
    assert replaced, "compress must replace the destination after a successful flush"
    assert len(load_day_records(tmp_path, DAY)) == 14

    write_day_records(tmp_path, DAY, [_trade(80, note="updated")])
    raw = load_day_records(tmp_path, DAY, collapse=False)
    assert len(raw) == 15
    stored = load_day_records(tmp_path, DAY)
    assert len(stored) == 14
    assert any(r["trade_id"] == "t80" and r.get("note") == "updated" for r in stored)
    assert any(dst.endswith("10.jsonl") or dst.endswith("10.jsonl.zst") for _, dst in replaced)


def test_windows_writable_fsync_then_replace_keeps_history(tmp_path, monkeypatch):
    import stat

    real_fsync = os.fsync

    def windows_fsync(fd):
        mode = os.fstat(fd).st_mode
        if stat.S_ISREG(mode):
            try:
                import fcntl
            except ImportError:
                fcntl = None
            if fcntl is not None:
                flags = fcntl.fcntl(fd, fcntl.F_GETFL)
                if (flags & os.O_ACCMODE) == os.O_RDONLY:
                    raise OSError(9, "Bad file descriptor")
        return real_fsync(fd)

    monkeypatch.setattr(os, "fsync", windows_fsync)
    monkeypatch.setattr("quant_lab.live_record_io.os.fsync", windows_fsync)

    _finished_day_clock()
    write_day_records(tmp_path, DAY, [_trade(i) for i in range(9)])
    write_day_records(tmp_path, DAY, [_quote(1)])
    # Quote lands in hour 02; trade hour 10 must remain.
    rows = load_day_records(tmp_path, DAY)
    assert len(rows) == 10
    assert (tmp_path / DAY / "10.jsonl.zst").is_file()
    assert (tmp_path / DAY / "02.jsonl.zst").is_file()


def test_merge_and_guard_helpers():
    existing = [_trade(1, side="unk"), {"symbol": "X", "quote_ts": 1}]
    incoming = [_trade(1, side="sell"), {"symbol": "X", "quote_ts": 1}, {"symbol": "X", "quote_ts": 2}]
    merged = merge_hour_records(existing, incoming)
    assert [r.get("side") for r in merged if r.get("trade_id") == "t1"] == ["unk", "sell"]
    assert [r.get("quote_ts") for r in merged if "quote_ts" in r] == [1, 2]
    assert refuse_row_shrink("hour", 3, 2) is True
    assert refuse_row_shrink("hour", 3, 2, allow_shrink=True) is False
    assert refuse_row_shrink("hour", 3, 3) is False


def _dark(i: int, hour: int = 10, **extra) -> dict:
    row = {
        "ticker": extra.pop("ticker", "SPY"),
        "ns": _ns(hour, i),
        "price": 100.0,
        "size": 20000.0,
        "exchange": extra.pop("exchange", "D"),
        "trade_id": extra.pop("trade_id", ""),
        "side": extra.pop("side", "unk"),
    }
    row.update(extra)
    return row


def test_compress_fails_closed_when_existing_zst_cannot_be_read(tmp_path, monkeypatch, caplog):
    _finished_day_clock()
    append_day_records(tmp_path, DAY, [_trade(i) for i in range(100)])
    assert wait_compress()
    zst = tmp_path / DAY / "10.jsonl.zst"
    plain = tmp_path / DAY / "10.jsonl"
    plain.write_bytes(_encode_lines([_trade(200), _trade(201)]))
    zst_before = zst.read_bytes()
    plain_before = plain.read_bytes()

    real_read = Path.read_bytes

    def boom(path):
        if str(path).endswith(".zst"):
            raise OSError(13, "simulated Windows file lock")
        return real_read(path)

    monkeypatch.setattr(Path, "read_bytes", boom)
    with caplog.at_level("WARNING"):
        assert compress_finished_shard(tmp_path, DAY, "10") is False
    monkeypatch.undo()
    assert zst.read_bytes() == zst_before
    assert plain.read_bytes() == plain_before
    assert plain.is_file()
    assert "could not be read completely" in caplog.text
    assert len(load_day_records(tmp_path, DAY)) == 102


def test_compress_fails_closed_on_truncated_zst(tmp_path, caplog):
    _finished_day_clock()
    append_day_records(tmp_path, DAY, [_trade(i) for i in range(100)])
    assert wait_compress()
    zst = tmp_path / DAY / "10.jsonl.zst"
    plain = tmp_path / DAY / "10.jsonl"
    plain.write_bytes(_encode_lines([_trade(200), _trade(201)]))
    zst.write_bytes(zst.read_bytes()[: max(8, zst.stat().st_size // 3)])
    zst_before = zst.read_bytes()
    plain_before = plain.read_bytes()
    with caplog.at_level("WARNING"):
        assert compress_finished_shard(tmp_path, DAY, "10") is False
    assert zst.read_bytes() == zst_before
    assert plain.read_bytes() == plain_before
    assert plain.is_file()
    assert "could not be read completely" in caplog.text


def test_write_day_records_fails_closed_on_partial_hour_read(tmp_path, monkeypatch, caplog):
    _finished_day_clock()
    write_day_records(tmp_path, DAY, [_trade(i) for i in range(98)])
    zst = tmp_path / DAY / "10.jsonl.zst"
    before = zst.read_bytes()

    monkeypatch.setattr(
        "quant_lab.live_record_io._strict_load_hour_disk_rows",
        lambda folder, hour: None,
    )
    with caplog.at_level("WARNING"):
        write_day_records(tmp_path, DAY, [_trade(i) for i in range(12)])
    monkeypatch.undo()
    assert zst.read_bytes() == before
    assert len(load_day_records(tmp_path, DAY)) == 98
    assert "could not be read completely" in caplog.text


def test_same_trade_id_on_different_symbols_are_kept(tmp_path):
    _finished_day_clock()
    a = _trade(1, symbol="NVDA", trade_id="shared")
    b = _trade(2, symbol="AMD", trade_id="shared")
    write_day_records(tmp_path, DAY, [a, b])
    write_day_records(tmp_path, DAY, [_trade(1, symbol="NVDA", trade_id="shared", side="buy")])
    raw = load_day_records(tmp_path, DAY, collapse=False)
    assert len(raw) == 3
    rows = load_day_records(tmp_path, DAY)
    assert len(rows) == 2
    nvda = next(r for r in rows if r["symbol"] == "NVDA")
    assert nvda.get("side") == "buy"
    assert any(r["symbol"] == "AMD" and r["trade_id"] == "shared" for r in rows)


def test_dark_rows_without_id_update_in_place(tmp_path):
    _finished_day_clock()
    first = [_dark(i, side="unk") for i in range(5)]
    write_day_records(tmp_path, DAY, first)
    updated = [_dark(i, side="buy", dir_source="nbbo") for i in range(5)]
    write_day_records(tmp_path, DAY, updated)
    raw = load_day_records(tmp_path, DAY, collapse=False)
    assert len(raw) == 10
    rows = load_day_records(tmp_path, DAY)
    assert len(rows) == 5
    assert all(r["side"] == "buy" and r["dir_source"] == "nbbo" for r in rows)


def test_compress_dedupes_exact_duplicate_lines_in_zst(tmp_path):
    _finished_day_clock()
    rows = [_trade(i) for i in range(4)]
    write_day_records(tmp_path, DAY, rows)
    zst = tmp_path / DAY / "10.jsonl.zst"
    plain = tmp_path / DAY / "10.jsonl"
    dup_payload = _encode_lines(rows + rows)
    import zstandard
    zst.write_bytes(zstandard.ZstdCompressor(level=3).compress(dup_payload))
    plain.write_bytes(_encode_lines([_trade(9)]))
    assert compress_finished_shard(tmp_path, DAY, "10")
    loaded = load_day_records(tmp_path, DAY)
    assert [r["trade_id"] for r in loaded] == ["t0", "t1", "t2", "t3", "t9"]
    assert not plain.exists()


def _ocim_twin(occurrence: int, event_key: str) -> dict:
    return {
        "symbol": "NVDA270115C00200000",
        "execution_ts": _ns(10, 1),
        "price": 10.10,
        "size": 1500,
        "exchange": "C",
        "trade_id": "",
        "occurrence_index": occurrence,
        "event_key": event_key,
    }


def test_rewrite_keeps_trades_that_differ_only_by_event_key(tmp_path):
    _finished_day_clock()
    rows = [
        _ocim_twin(0, "ek-0"),
        _ocim_twin(1, "ek-1"),
        _ocim_twin(2, "ek-2"),
    ]
    write_day_records(tmp_path, DAY, rows)
    loaded = load_day_records(tmp_path, DAY)
    assert len(loaded) == 3
    assert [r["event_key"] for r in loaded] == ["ek-0", "ek-1", "ek-2"]
    write_day_records(tmp_path, DAY, rows)
    assert len(load_day_records(tmp_path, DAY)) == 3


def test_half_line_hour_keeps_legacy_visible_and_skips_full_mark(tmp_path):
    _finished_day_clock()
    legacy = []
    for i in range(5):
        legacy.append(_trade(i, hour=10))
        legacy.append(_trade(100 + i, hour=11))
    legacy_path = tmp_path / f"{DAY}.jsonl"
    legacy_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in legacy),
        encoding="utf-8",
    )
    hour_dir = tmp_path / DAY
    hour_dir.mkdir()
    complete = _trade(50, hour=10)
    (hour_dir / "10.jsonl").write_text(
        json.dumps(complete, ensure_ascii=False, separators=(",", ":")) + "\n" + '{"trade_id":"partial"',
        encoding="utf-8",
    )
    before = len(load_day_records(tmp_path, DAY))
    assert before >= 11
    write_day_records(tmp_path, DAY, legacy)
    after = len(load_day_records(tmp_path, DAY))
    assert after >= before
    assert not (hour_dir / ".full").exists()
    assert legacy_path.is_file()


def test_trailing_half_line_is_quarantined_and_complete_rows_kept(tmp_path):
    _finished_day_clock()
    rows = [_trade(i) for i in range(4)]
    hour_dir = tmp_path / DAY
    hour_dir.mkdir()
    plain = hour_dir / "10.jsonl"
    plain.write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows)
        + '{"trade_id":"cut"',
        encoding="utf-8",
    )
    assert compress_finished_shard(tmp_path, DAY, "10")
    bad = hour_dir / "10.jsonl.bad"
    assert bad.is_file()
    assert "cut" in bad.read_text(encoding="utf-8")
    loaded = load_day_records(tmp_path, DAY)
    assert [r["trade_id"] for r in loaded] == ["t0", "t1", "t2", "t3"]
    assert not plain.exists()


def test_quarantine_replace_failure_keeps_all_complete_lines(tmp_path, monkeypatch):
    from quant_lab.live_record_io import _quarantine_trailing_partial_line

    _finished_day_clock()
    rows = [_trade(i) for i in range(1000)]
    hour_dir = tmp_path / DAY
    hour_dir.mkdir()
    plain = hour_dir / "10.jsonl"
    original = (
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows)
        + '{"trade_id":"cut"'
    )
    plain.write_text(original, encoding="utf-8")

    real_replace = os.replace

    def boom(src, dst):
        if str(dst).endswith("10.jsonl"):
            raise OSError(5, "simulated replace failure")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", boom)
    monkeypatch.setattr("quant_lab.live_record_io.os.replace", boom)
    assert _quarantine_trailing_partial_line(plain) is False
    text = plain.read_text(encoding="utf-8")
    assert text == original
    complete = [line for line in text.splitlines() if line.startswith("{") and line.endswith("}")]
    assert len(complete) == 1000
    assert (hour_dir / "10.jsonl.bad").is_file()
    assert "cut" in (hour_dir / "10.jsonl.bad").read_text(encoding="utf-8")


def test_two_partial_line_quarantines_both_stay_in_bad(tmp_path):
    from quant_lab.live_record_io import _quarantine_trailing_partial_line

    _finished_day_clock()
    hour_dir = tmp_path / DAY
    hour_dir.mkdir()
    plain = hour_dir / "10.jsonl"
    first = json.dumps(_trade(1), ensure_ascii=False, separators=(",", ":")) + "\n" + '{"trade_id":"cut-one"'
    plain.write_text(first, encoding="utf-8")
    assert _quarantine_trailing_partial_line(plain) is True
    second = plain.read_text(encoding="utf-8") + json.dumps(_trade(2), ensure_ascii=False, separators=(",", ":")) + "\n" + '{"trade_id":"cut-two"'
    plain.write_text(second, encoding="utf-8")
    assert _quarantine_trailing_partial_line(plain) is True
    bad = (hour_dir / "10.jsonl.bad").read_text(encoding="utf-8")
    assert "cut-one" in bad
    assert "cut-two" in bad
    kept = [json.loads(line)["trade_id"] for line in plain.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert kept == ["t1", "t2"]


def _hour_line_count(directory: Path, day: str, hour: str) -> int:
    folder = directory / day
    zst = folder / f"{hour}.jsonl.zst"
    plain = folder / f"{hour}.jsonl"
    if plain.is_file():
        return len([line for line in plain.read_text(encoding="utf-8").splitlines() if line.strip()])
    import zstandard
    text = zstandard.ZstdDecompressor().decompress(zst.read_bytes()).decode("utf-8")
    return len([line for line in text.splitlines() if line.strip()])


def test_three_versions_of_spx_put_keep_all_lines_and_reader_returns_bear(tmp_path):
    from quant_lab import live_nbbo as nbbo

    _finished_day_clock()
    ns = _ns(12, 7)
    base = {
        "schema": nbbo.SCHEMA,
        "day": DAY,
        "symbol": "SPXW261231P06000000",
        "ns": ns,
        "price": 12.5,
        "size": 20,
        "bid": 12.4,
        "ask": 12.6,
        "quote_ts": ns - 10,
    }
    versions = [
        dict(base, ocim_direction="UNKNOWN", ocim_strategy=""),
        dict(base, ocim_direction="", ocim_strategy=""),
        dict(base, ocim_direction="BEAR", ocim_strategy="Single Put"),
    ]
    # Later UNKNOWN must not erase the stored BEAR version.
    write_day_records(tmp_path, DAY, versions)
    write_day_records(tmp_path, DAY, versions[:1])
    assert _hour_line_count(tmp_path, DAY, "12") == 3
    assert len(load_day_records(tmp_path, DAY, collapse=False)) == 3
    loaded = nbbo.load_records(tmp_path / f"{DAY}.jsonl")
    chosen = next(iter(loaded.values()))
    assert chosen["ocim_direction"] == "BEAR"
    assert chosen["ocim_strategy"] == "Single Put"


def test_partial_list_write_never_reduces_any_hour_line_count(tmp_path):
    _finished_day_clock()
    rows = [_trade(i, hour=10) for i in range(30)] + [_trade(100 + i, hour=11) for i in range(20)]
    write_day_records(tmp_path, DAY, rows)
    before = {hour: _hour_line_count(tmp_path, DAY, hour) for hour in ("10", "11")}
    write_day_records(tmp_path, DAY, rows[:8])
    after = {hour: _hour_line_count(tmp_path, DAY, hour) for hour in ("10", "11")}
    assert after["10"] >= before["10"]
    assert after["11"] >= before["11"]
    assert after["10"] == 30 and after["11"] == 20


def test_ocim_hour_keeps_every_line_when_rewritten_from_a_small_subset(tmp_path):
    _finished_day_clock()
    rows = []
    for i in range(120):
        rec = _trade(i, hour=10)
        rec["trade_id"] = ""
        rec["event_key"] = f"ek-{i}"
        rec["occurrence_index"] = i
        # Same print identity, different stored version.
        if i >= 60:
            rec["execution_ts"] = _ns(10, i - 60)
            rec["event_key"] = f"ek-{i - 60}-v2"
            rec["side"] = "BEAR"
        rows.append(rec)
    write_day_records(tmp_path, DAY, rows)
    before = _hour_line_count(tmp_path, DAY, "10")
    assert before == 120
    write_day_records(tmp_path, DAY, rows[:15])
    assert _hour_line_count(tmp_path, DAY, "10") == 120
    assert len(load_day_records(tmp_path, DAY, collapse=False)) == 120


def test_page_payload_counts_three_spx_versions_once(tmp_path):
    from quant_lab import live_flow_view as fv
    from quant_lab import live_tape as lt

    _finished_day_clock()
    ns = _ns(12, 7)
    symbol = "SPXW261231P06000000"
    premium = 12.5 * 1000 * 100
    base = {
        "symbol": symbol,
        "execution_ts": ns,
        "price": 12.5,
        "size": 1000,
        "condition": "",
        "condition_flags": {},
        "premium": premium,
        "underlying": "SPX",
        "bid": 12.4,
        "ask": 12.6,
        "quote_ts": ns - 10,
        "event_key": "spx-put-1",
        "trade_id": "",
    }
    versions = [
        dict(base, ocim_direction="UNKNOWN", received_at=ns + 1),
        dict(base, ocim_direction="", received_at=ns + 2),
        dict(base, ocim_direction="BEAR", ocim_strategy="Single Put", received_at=ns + 3),
    ]
    write_day_records(tmp_path / "ocim01", DAY, versions)
    tape = lt.Tape(["SPX"])
    tape.nbbo_dir = tmp_path / "nbbo"
    tape.dark_dir = tmp_path / "dark"
    tape.ocim01_dir = tmp_path / "ocim01"
    tape.option_live = lambda: False
    tape.active = lambda: False
    tape._allow_rest_snapshot = False
    import pandas as pd
    from quant_lab import alpaca_data as ad
    bounds = (pd.Timestamp(f"{DAY} 09:30", tz=ad.NY), pd.Timestamp(f"{DAY} 16:00", tz=ad.NY))
    tape.paths = {"SPX": pd.Series([6800.0], index=[bounds[0]])}
    tape.ratio = {"SPX": 10.0}
    tape.set_watchlist(["SPX"])
    tape.reset_option(DAY, bounds)
    tape.load_ocim01_sidecar(DAY)
    tape.restore_option_prints_from_ocim01()
    tape.hydrate_ocim01_quotes()
    tape.option_live = lambda: True
    tape.made = (-1, 0.0, -1)
    tape.combine()
    state = tape.state()
    import live_window as lw
    payload = lw.attach_flow_views(state)
    rows = payload.get("options") or []
    assert state.get("option_count") == 1
    assert len(rows) == 1
    assert fv.direction_tier(rows[0]) == "bear"
    assert str(rows[0].get("ocim_direction") or "").upper() == "BEAR"
    total = sum(float(b.get("money") or 0) for b in payload.get("option_total") or [])
    assert abs(total - premium) < 1e-6
    tide = fv.tide_bundle(tape.orders)
    assert tide


def test_repeated_full_rewrites_keep_line_count(tmp_path):
    _finished_day_clock()
    rows = [_trade(i) for i in range(8)]
    write_day_records(tmp_path, DAY, rows)
    before = _hour_line_count(tmp_path, DAY, "10")
    for n in range(5):
        stamped = [dict(row, received_at=1000 + n, updated_at=2000 + n) for row in rows]
        write_day_records(tmp_path, DAY, stamped)
        assert _hour_line_count(tmp_path, DAY, "10") == before
    assert before == 8


def test_dark_summary_ignores_duplicate_versions(tmp_path):
    import live_window as lw
    from quant_lab import live_flow_view as fv
    from quant_lab import live_tape as lt

    _finished_day_clock()
    tape = lt.Tape(["SPY"])
    tape.dark_dir = tmp_path / "dark"
    import pandas as pd
    from quant_lab import alpaca_data as ad
    bounds = (pd.Timestamp(f"{DAY} 09:30", tz=ad.NY), pd.Timestamp(f"{DAY} 16:00", tz=ad.NY))
    tape.reset_stock(DAY, bounds)
    tape.set_watchlist(["SPY"])
    base = _dark(1, ticker="SPY", side="unk", money=2_000_000.0)
    base["money"] = 2_000_000.0
    versions = [
        dict(base, side="unk", received_at=1),
        dict(base, side="", received_at=2),
        dict(base, side="buy", dir_source="nbbo", received_at=3),
    ]
    write_day_records(tmp_path / "dark", DAY, versions)
    tape.load_dark_sidecar(DAY)

    class Src:
        pass

    summary = lw.dark_summary_rows(tape)
    assert len(summary) == 1
    assert float(summary[0].get("money") or 0) == 2_000_000.0
    assert len(tape.dark.all()) == 1
    assert len(lw.all_dark_rows(tape)) == 1
    payload = lw.dark_flow_payload(tape)
    assert payload["totals"]["print_count"] in (0, 1)
    assert len(summary) == 1


def test_live_callers_do_not_pass_allow_shrink():
    files = [
        ROOT / "quant_lab" / "live_nbbo.py",
        ROOT / "quant_lab" / "live_tape.py",
        ROOT / "scripts" / "dark_dir_backfill.py",
    ]
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert "allow_shrink" not in text
        assert "write_day_records" in text
