"""OCIM-01 daily archive sharding: GitHub 100 MB blob limit, backward compatible reads."""
from __future__ import annotations

import hashlib
from pathlib import Path

from quant_lab.ocim_v3.archive import (
    HARD_MAX_SHARD_BYTES,
    list_day_archive_paths,
    read_day_jsonl,
    read_jsonl_gz,
    write_archive,
    write_jsonl_gz,
)
from quant_lab.ocim_v3.recording import build_record

DAY = "2026-12-28"
NS = 1_798_473_600_000_000_000
SYM = "NVDA270115C00200000"
ROOT = Path(__file__).resolve().parents[1]


def _pad(i: int, n: int, salt: str) -> str:
    raw = hashlib.sha256(f"{salt}:{i}".encode()).hexdigest()
    return (raw * ((n // len(raw)) + 1))[:n]


def _trade(i: int, *, quality: str = "CAUSAL_OK", trade_id: str | None = None, pad: int = 180) -> dict:
    rec = build_record(
        source="t",
        symbol=SYM,
        price=10.0 + (i % 7) * 0.01,
        size=100 + i,
        execution_ts=NS + i * 1_000_000,
        received_at=NS + i * 1_000_000,
        condition="f",
        bid=9.9,
        ask=10.1,
        quote_ts=NS + i * 1_000_000 - 20_000_000,
        exchange="C",
        trade_id=trade_id or f"t{i}",
    )
    rec["pad"] = _pad(i, pad, "trade")
    if quality != "CAUSAL_OK":
        rec["quote_quality"] = quality
        rec["bid"] = None
        rec["ask"] = None
        rec["quote_ts"] = None
    return rec


def _quote(i: int, pad: int = 80) -> dict:
    return {
        "symbol": SYM,
        "bid": 9.9,
        "ask": 10.1,
        "quote_ts": NS + i * 1_000_000,
        "received_at": NS + i * 1_000_000,
        "pad": _pad(i, pad, "quote"),
    }


def _match(trade: dict) -> dict:
    return {"event_key": trade["event_key"], "quote_quality": trade.get("quote_quality"), "symbol": trade.get("symbol")}


def _combo(i: int, trade: dict) -> dict:
    return {"underlying": "NVDA", "ms": i, "leg_event_keys": [trade["event_key"]], "complete": False}


def _payload(n: int, *, pad: int = 180, quality: str = "CAUSAL_OK"):
    trades = [_trade(i, quality=quality, pad=pad) for i in range(n)]
    quotes = [_quote(i) for i in range(n)]
    matches = [_match(t) for t in trades]
    combos = [_combo(i, t) for i, t in enumerate(trades)]
    return trades, quotes, matches, combos


def _table_files(tmp_path: Path, table: str) -> list[Path]:
    return list_day_archive_paths(tmp_path / table, DAY)


def test_small_day_stays_single_file_and_round_trips(tmp_path):
    trades, quotes, matches, combos = _payload(3, pad=8)
    first = write_archive(tmp_path, DAY, trades=trades, quotes=quotes, matches=matches, combos=combos, format="jsonl.gz")
    assert first["idempotent"] is False
    path = tmp_path / "option_ocim_trades" / f"{DAY}.jsonl.gz"
    assert path.is_file()
    assert _table_files(tmp_path, "option_ocim_trades") == [path]
    loaded = read_day_jsonl(tmp_path / "option_ocim_trades", DAY)
    assert loaded == read_jsonl_gz(path)
    assert [row["trade_id"] for row in loaded] == ["t0", "t1", "t2"]
    assert loaded[0]["execution_ts"] == NS
    assert first["manifest"]["files"]["option_ocim_trades"]["path"] == f"option_ocim_trades/{DAY}.jsonl.gz"
    assert first["manifest"]["files"]["option_ocim_trades"]["sharded"] is False
    second = write_archive(tmp_path, DAY, trades=trades, quotes=quotes, matches=matches, combos=combos, format="jsonl.gz")
    assert second["idempotent"] is True
    assert read_day_jsonl(tmp_path / "option_ocim_trades", DAY) == loaded


def test_large_day_splits_on_measured_compressed_size(tmp_path):
    cap = 10_000
    trades, quotes, matches, combos = _payload(120, pad=300)
    result = write_archive(
        tmp_path, DAY, trades=trades, quotes=quotes, matches=matches, combos=combos, max_shard_bytes=cap, format="jsonl.gz",
    )
    files = _table_files(tmp_path, "option_ocim_trades")
    assert len(files) >= 2
    assert all(p.name.startswith(f"{DAY}.part") and p.name.endswith(".jsonl.gz") for p in files)
    assert not (tmp_path / "option_ocim_trades" / f"{DAY}.jsonl.gz").exists()
    loaded = []
    for path in files:
        size = path.stat().st_size
        rows = read_jsonl_gz(path)
        assert size < HARD_MAX_SHARD_BYTES
        if len(rows) > 1:
            assert size <= cap
        loaded.extend(rows)
    assert [row["event_key"] for row in loaded] == [row["event_key"] for row in trades]
    assert len(loaded) == len(trades)
    man = result["manifest"]["files"]["option_ocim_trades"]
    assert man["rows"] == len(trades)
    assert man["sharded"] is True
    assert man["paths"] == [f"option_ocim_trades/{p.name}" for p in files]
    assert sum(item["rows"] for item in man["shards"]) == len(trades)
    assert all(item["bytes"] == (tmp_path / "option_ocim_trades" / item["path"]).stat().st_size for item in man["shards"])
    for table, expected in (
        ("option_ocim_quotes", quotes),
        ("option_ocim_match", matches),
        ("option_ocim_combos", combos),
    ):
        got = read_day_jsonl(tmp_path / table, DAY)
        assert len(got) == len(expected)


def test_intraday_rerun_promotes_single_file_to_shards_and_keeps_causal_ok(tmp_path):
    morning, quotes, matches, combos = _payload(4, pad=40)
    first = write_archive(tmp_path, DAY, trades=morning, quotes=quotes, matches=matches, combos=combos, format="jsonl.gz")
    single = tmp_path / "option_ocim_trades" / f"{DAY}.jsonl.gz"
    assert single.is_file()
    extra = [_trade(i, pad=300) for i in range(4, 120)]
    later_quotes = quotes + [_quote(i) for i in range(4, 120)]
    later_matches = matches + [_match(t) for t in extra]
    later_combos = combos + [_combo(i, t) for i, t in enumerate(extra, start=4)]
    grown = write_archive(
        tmp_path,
        DAY,
        trades=extra,
        quotes=later_quotes,
        matches=later_matches,
        combos=later_combos,
        max_shard_bytes=10_000,
        format="jsonl.gz",
    )
    assert grown["idempotent"] is False
    assert not single.exists()
    files = _table_files(tmp_path, "option_ocim_trades")
    assert len(files) >= 2
    loaded = read_day_jsonl(tmp_path / "option_ocim_trades", DAY)
    assert {row["trade_id"] for row in loaded} == {f"t{i}" for i in range(120)}
    stale = [{**morning[0], "quote_quality": "MISSING", "bid": None, "ask": None, "quote_ts": None}]
    kept = write_archive(
        tmp_path, DAY, trades=stale, quotes=[], matches=[], combos=[], max_shard_bytes=10_000, format="jsonl.gz",
    )
    again = read_day_jsonl(tmp_path / "option_ocim_trades", DAY)
    assert len(again) == 120
    assert next(row for row in again if row["trade_id"] == "t0")["quote_quality"] == "CAUSAL_OK"
    assert kept["manifest"]["files"]["option_ocim_trades"]["rows"] == 120
    assert first["manifest"]["files"]["option_ocim_trades"]["rows"] == 4


def test_readers_merge_legacy_single_file_with_shards(tmp_path):
    trades, quotes, matches, combos = _payload(6, pad=12)
    write_archive(tmp_path, DAY, trades=trades[:3], quotes=quotes[:3], matches=matches[:3], combos=combos[:3], format="jsonl.gz")
    table = tmp_path / "option_ocim_trades"
    write_jsonl_gz(table / f"{DAY}.part001.jsonl.gz", trades[3:])
    loaded = read_day_jsonl(table, DAY)
    assert [row["trade_id"] for row in loaded] == [f"t{i}" for i in range(6)]
    merged = write_archive(tmp_path, DAY, trades=[], quotes=[], matches=[], combos=[], format="jsonl.gz")
    names = {p.name for p in _table_files(tmp_path, "option_ocim_trades")}
    assert names == {f"{DAY}.jsonl.gz"} or all(name.startswith(f"{DAY}.part") for name in names)
    assert not ({f"{DAY}.jsonl.gz"} <= names and any(name.startswith(f"{DAY}.part") for name in names))
    assert {row["trade_id"] for row in read_day_jsonl(table, DAY)} == {f"t{i}" for i in range(6)}
    assert merged["manifest"]["files"]["option_ocim_trades"]["rows"] == 6


def test_stale_extra_shards_are_removed(tmp_path):
    trades, quotes, matches, combos = _payload(120, pad=300)
    write_archive(tmp_path, DAY, trades=trades, quotes=quotes, matches=matches, combos=combos, max_shard_bytes=10_000, format="jsonl.gz")
    table = tmp_path / "option_ocim_trades"
    stale = table / f"{DAY}.part099.jsonl.gz"
    write_jsonl_gz(stale, [trades[0]])
    write_archive(tmp_path, DAY, trades=[], quotes=[], matches=[], combos=[], max_shard_bytes=10_000, format="jsonl.gz")
    assert not stale.exists()
    loaded = read_day_jsonl(table, DAY)
    assert len(loaded) == 120
    assert len({row["event_key"] for row in loaded}) == 120


def test_workflow_stages_deletions_and_rejects_oversize_blobs():
    text = (ROOT / ".github/workflows/option-trades-store.yml").read_text(encoding="utf-8")
    assert "git add -A --sparse" in text
    assert "52428800" in text
    assert "option_ocim_trades" in text
