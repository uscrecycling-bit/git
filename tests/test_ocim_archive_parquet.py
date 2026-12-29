"""OCIM-01 Parquet+zstd archives: round-trip fidelity, compression, sharding, jsonl.gz migration."""
from __future__ import annotations

from pathlib import Path

from quant_lab.ocim_v3.archive import (
    HARD_MAX_SHARD_BYTES,
    list_day_jsonl_paths,
    list_day_parquet_paths,
    read_day_jsonl,
    read_day_parquet,
    read_day_table,
    read_parquet_file,
    write_archive,
    write_day_jsonl,
    write_jsonl_gz,
)
from quant_lab.ocim_v3.recording import build_record

DAY = "2026-12-28"
NS = 1_798_473_600_000_000_123
SYM = "NVDA270115C00200000"


def _full_trade(i: int = 0, *, quality: str = "CAUSAL_OK") -> dict:
    rec = build_record(
        source="parquet-test",
        symbol=SYM,
        price=10.0 + (i % 7) * 0.01,
        size=100 + i,
        execution_ts=NS + i * 1_000_000,
        received_at=NS + i * 1_000_000 + 17,
        condition="f",
        bid=9.9,
        ask=10.1,
        bid_size=12,
        ask_size=8,
        quote_ts=NS + i * 1_000_000 - 20_000_000,
        exchange="C",
        trade_id=f"t{i}",
        post_trade_quote={"bid": 10.0, "ask": 10.2, "quote_ts": NS + i * 1_000_000 + 5, "bid_size": 4, "ask_size": 6},
        ewma_quote={"bid": 9.95, "ask": 10.15, "quote_ts": NS + i * 1_000_000 - 1},
        residual={"model": "diag", "value": 0.125, "ok": True, "note": None},
        oi=4200,
        oi_asof="2026-12-27",
        oi_available_at=NS,
    )
    rec["companion_legs"] = [{"symbol": "NVDA270115C00145000", "size": 200, "price": 10.1, "nested": {"k": i}}]
    rec["data_quality"] = list(rec.get("data_quality") or [])
    if quality != "CAUSAL_OK":
        rec["quote_quality"] = quality
        rec["bid"] = None
        rec["ask"] = None
        rec["quote_ts"] = None
        rec["post_trade_quote"] = None
        rec["ewma_quote"] = None
        rec["residual"] = None
    return rec


def _quote(i: int) -> dict:
    return {
        "symbol": SYM,
        "bid": 9.9,
        "ask": 10.1,
        "quote_ts": NS + i * 1_000_000,
        "received_at": NS + i * 1_000_000,
        "window": "pre",
        "sizes": {"bid": 12, "ask": 8},
    }


def _match(trade: dict) -> dict:
    return {
        "event_key": trade["event_key"],
        "quote_quality": trade.get("quote_quality"),
        "symbol": trade.get("symbol"),
        "execution_ts": trade.get("execution_ts"),
        "legacy_key": None,
    }


def _combo(i: int, trade: dict) -> dict:
    return {
        "underlying": "NVDA",
        "ms": i,
        "leg_event_keys": [trade["event_key"]],
        "complete": False,
        "note": None,
    }


def _payload(n: int, *, quality: str = "CAUSAL_OK"):
    trades = [_full_trade(i, quality=quality) for i in range(n)]
    quotes = [_quote(i) for i in range(n)]
    matches = [_match(t) for t in trades]
    combos = [_combo(i, t) for i, t in enumerate(trades)]
    return trades, quotes, matches, combos


def test_full_ocim01_row_round_trips_exactly(tmp_path):
    trades, quotes, matches, combos = _payload(3)
    trades[1]["post_trade_quote"] = None
    trades[1]["ewma_quote"] = None
    trades[1]["residual"] = None
    trades[2]["condition_flags"] = dict(trades[2]["condition_flags"])
    write_archive(tmp_path, DAY, trades=trades, quotes=quotes, matches=matches, combos=combos)
    loaded = read_day_table(tmp_path / "option_ocim_trades", DAY)
    assert loaded == trades
    assert loaded[0]["execution_ts"] == NS
    assert isinstance(loaded[0]["execution_ts"], int)
    assert loaded[0]["condition_flags"] == trades[0]["condition_flags"]
    assert loaded[0]["companion_legs"] == trades[0]["companion_legs"]
    assert loaded[0]["data_quality"] == trades[0]["data_quality"]
    assert loaded[0]["post_trade_quote"] == trades[0]["post_trade_quote"]
    assert loaded[1]["post_trade_quote"] is None
    assert loaded[1]["ewma_quote"] is None
    assert loaded[1]["residual"] is None
    assert read_day_table(tmp_path / "option_ocim_quotes", DAY) == quotes
    assert read_day_table(tmp_path / "option_ocim_match", DAY) == matches
    assert read_day_table(tmp_path / "option_ocim_combos", DAY) == combos
    assert (tmp_path / "option_ocim_trades" / f"{DAY}.parquet").is_file()
    man = (tmp_path / "option_ocim_quality" / f"{DAY}.manifest.json").read_text(encoding="utf-8")
    assert '"format": "parquet"' in man


def test_empty_tables_round_trip(tmp_path):
    write_archive(tmp_path, DAY, trades=[], quotes=[], matches=[], combos=[])
    for table in ("option_ocim_trades", "option_ocim_quotes", "option_ocim_match", "option_ocim_combos"):
        assert read_day_table(tmp_path / table, DAY) == []
        assert (tmp_path / table / f"{DAY}.parquet").is_file()
        assert read_day_parquet(tmp_path / table, DAY) == []


def test_parquet_zstd_is_smaller_than_jsonl_gz(tmp_path):
    trades, quotes, matches, combos = _payload(2000)
    jsonl_dir = tmp_path / "jsonl"
    parquet_dir = tmp_path / "parquet"
    write_archive(jsonl_dir, DAY, trades=trades, quotes=quotes, matches=matches, combos=combos, format="jsonl.gz")
    write_archive(parquet_dir, DAY, trades=trades, quotes=quotes, matches=matches, combos=combos)
    jsonl_bytes = (jsonl_dir / "option_ocim_trades" / f"{DAY}.jsonl.gz").stat().st_size
    parquet_bytes = (parquet_dir / "option_ocim_trades" / f"{DAY}.parquet").stat().st_size
    assert parquet_bytes < jsonl_bytes
    assert parquet_bytes * 3 <= jsonl_bytes
    assert read_day_table(parquet_dir / "option_ocim_trades", DAY) == trades


def test_parquet_shards_stay_under_cap(tmp_path):
    cap = 12_000
    trades, quotes, matches, combos = _payload(80)
    result = write_archive(
        tmp_path, DAY, trades=trades, quotes=quotes, matches=matches, combos=combos, max_shard_bytes=cap,
    )
    files = list_day_parquet_paths(tmp_path / "option_ocim_trades", DAY)
    assert len(files) >= 2
    assert all(p.name.startswith(f"{DAY}.part") and p.name.endswith(".parquet") for p in files)
    assert not (tmp_path / "option_ocim_trades" / f"{DAY}.parquet").exists()
    loaded = []
    for path in files:
        size = path.stat().st_size
        rows = read_parquet_file(path)
        assert size < HARD_MAX_SHARD_BYTES
        if len(rows) > 1:
            assert size <= cap
        loaded.extend(rows)
    assert loaded == trades
    man = result["manifest"]["files"]["option_ocim_trades"]
    assert man["format"] == "parquet"
    assert man["sharded"] is True
    assert man["rows"] == len(trades)
    assert man["paths"] == [f"option_ocim_trades/{p.name}" for p in files]
    assert result["manifest"]["format"] == "parquet"


def test_legacy_jsonl_gz_migrates_and_merges_idempotently(tmp_path):
    morning, quotes, matches, combos = _payload(3)
    write_archive(tmp_path, DAY, trades=morning, quotes=quotes, matches=matches, combos=combos, format="jsonl.gz")
    assert (tmp_path / "option_ocim_trades" / f"{DAY}.jsonl.gz").is_file()
    extra = [_full_trade(i) for i in range(3, 6)]
    later_quotes = quotes + [_quote(i) for i in range(3, 6)]
    later_matches = matches + [_match(t) for t in extra]
    later_combos = combos + [_combo(i, t) for i, t in enumerate(extra, start=3)]
    grown = write_archive(
        tmp_path, DAY, trades=extra, quotes=later_quotes, matches=later_matches, combos=later_combos,
    )
    assert grown["idempotent"] is False
    assert not (tmp_path / "option_ocim_trades" / f"{DAY}.jsonl.gz").exists()
    assert not list_day_jsonl_paths(tmp_path / "option_ocim_trades", DAY)
    loaded = read_day_table(tmp_path / "option_ocim_trades", DAY)
    assert [row["trade_id"] for row in loaded] == [f"t{i}" for i in range(6)]
    stale = [{**loaded[0], "quote_quality": "MISSING", "bid": None, "ask": None, "quote_ts": None}]
    kept = write_archive(tmp_path, DAY, trades=stale, quotes=[], matches=[], combos=[])
    again = read_day_table(tmp_path / "option_ocim_trades", DAY)
    assert len(again) == 6
    assert next(row for row in again if row["trade_id"] == "t0")["quote_quality"] == "CAUSAL_OK"
    assert kept["manifest"]["files"]["option_ocim_trades"]["rows"] == 6
    rerun = write_archive(tmp_path, DAY, trades=stale, quotes=[], matches=[], combos=[])
    assert rerun["idempotent"] is True
    assert read_day_table(tmp_path / "option_ocim_trades", DAY) == again


def test_legacy_jsonl_shards_migrate_to_parquet(tmp_path):
    trades, quotes, matches, combos = _payload(6)
    table = tmp_path / "option_ocim_trades"
    write_jsonl_gz(table / f"{DAY}.part001.jsonl.gz", trades[:3])
    write_jsonl_gz(table / f"{DAY}.part002.jsonl.gz", trades[3:])
    write_day_jsonl(tmp_path / "option_ocim_quotes", DAY, quotes)
    write_day_jsonl(tmp_path / "option_ocim_match", DAY, matches)
    write_day_jsonl(tmp_path / "option_ocim_combos", DAY, combos)
    assert [row["trade_id"] for row in read_day_jsonl(table, DAY)] == [f"t{i}" for i in range(6)]
    write_archive(tmp_path, DAY, trades=[], quotes=[], matches=[], combos=[])
    assert not list_day_jsonl_paths(table, DAY)
    assert list_day_parquet_paths(table, DAY)
    assert read_day_table(table, DAY) == trades
    assert read_day_table(table, DAY) == read_day_parquet(table, DAY)


def test_read_day_table_accepts_mixed_legacy_and_parquet_in_order(tmp_path):
    trades, quotes, matches, combos = _payload(4)
    write_archive(tmp_path, DAY, trades=trades[:2], quotes=quotes[:2], matches=matches[:2], combos=combos[:2])
    table = tmp_path / "option_ocim_trades"
    write_jsonl_gz(table / f"{DAY}.jsonl.gz", trades[2:])
    loaded = read_day_table(table, DAY)
    assert [row["trade_id"] for row in loaded] == ["t0", "t1", "t2", "t3"]
    write_archive(tmp_path, DAY, trades=[], quotes=[], matches=[], combos=[])
    assert not (table / f"{DAY}.jsonl.gz").exists()
    assert {row["trade_id"] for row in read_day_table(table, DAY)} == {"t0", "t1", "t2", "t3"}


def test_missing_and_extra_keys_round_trip(tmp_path):
    trades, quotes, matches, combos = _payload(2)
    trades[0]["extra_note"] = "kept"
    trades[1].pop("block_reason")
    write_archive(tmp_path, DAY, trades=trades, quotes=quotes, matches=matches, combos=combos)
    loaded = read_day_table(tmp_path / "option_ocim_trades", DAY)
    assert loaded == trades
    assert "extra_note" in loaded[0]
    assert "block_reason" not in loaded[1]


def test_jsonl_helpers_remain_exported(tmp_path):
    trades, quotes, matches, combos = _payload(2)
    write_archive(tmp_path, DAY, trades=trades, quotes=quotes, matches=matches, combos=combos, format="jsonl.gz")
    path = tmp_path / "option_ocim_trades" / f"{DAY}.jsonl.gz"
    assert path.is_file()
    assert read_day_jsonl(tmp_path / "option_ocim_trades", DAY) == trades
