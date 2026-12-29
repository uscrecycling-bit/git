"""OCIM archive streaming: chunked Parquet writes, shard split, indexed quote windows."""
from __future__ import annotations

from quant_lab.ocim_v3 import archive
from quant_lab.ocim_v3.archive import (
    HARD_MAX_SHARD_BYTES,
    list_day_parquet_paths,
    quote_window,
    quote_windows,
    read_day_table,
    read_parquet_file,
    write_archive,
)
from quant_lab.ocim_v3.recording import build_record

DAY = "2026-12-28"
NS = 1_798_473_600_000_000_123
SYM = "NVDA270115C00200000"
SYM2 = "NVDA270115P00200000"


def _trade(i: int, symbol: str = SYM) -> dict:
    rec = build_record(
        source="memory-test",
        symbol=symbol,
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
        post_trade_quote={"bid": 10.0, "ask": 10.2, "quote_ts": NS + i * 1_000_000 + 5},
        residual={"model": "diag", "value": 0.125, "ok": True},
    )
    rec["companion_legs"] = [{"symbol": "NVDA270115C00145000", "size": 200, "nested": {"k": i}}]
    return rec


def _quote(i: int, symbol: str = SYM) -> dict:
    return {
        "symbol": symbol,
        "bid": 9.9,
        "ask": 10.1,
        "quote_ts": NS + i * 1_000_000,
        "received_at": NS + i * 1_000_000,
        "window": "pre",
    }


def _payload(n: int):
    trades = [_trade(i) for i in range(n)]
    quotes = [_quote(i) for i in range(n)]
    matches = [{"event_key": t["event_key"], "quote_quality": t.get("quote_quality"), "symbol": t.get("symbol")} for t in trades]
    combos = [{"underlying": "NVDA", "ms": i, "leg_event_keys": [t["event_key"]], "complete": False} for i, t in enumerate(trades)]
    return trades, quotes, matches, combos


def test_parquet_write_streams_in_row_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(archive, "PARQUET_ROW_CHUNK", 40)
    seen: list[int] = []
    orig = archive._rows_chunk_to_table

    def wrapped(chunk, info):
        seen.append(len(chunk))
        assert len(chunk) <= 40
        return orig(chunk, info)

    monkeypatch.setattr(archive, "_rows_chunk_to_table", wrapped)
    trades, quotes, matches, combos = _payload(130)
    write_archive(tmp_path, DAY, trades=trades, quotes=quotes, matches=matches, combos=combos)
    assert seen, "streaming writer never encoded a chunk"
    assert max(seen) <= 40
    assert sum(1 for n in seen if n == 40) >= 3
    assert read_day_table(tmp_path / "option_ocim_trades", DAY) == trades
    assert (tmp_path / "option_ocim_trades" / f"{DAY}.parquet").is_file()


def test_streamed_parquet_splits_only_when_over_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(archive, "PARQUET_ROW_CHUNK", 25)
    cap = 12_000
    trades, quotes, matches, combos = _payload(90)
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
    assert man["sharded"] is True
    assert man["rows"] == len(trades)
    assert man["paths"] == [f"option_ocim_trades/{p.name}" for p in files]
    rerun = write_archive(
        tmp_path, DAY, trades=trades, quotes=quotes, matches=matches, combos=combos, max_shard_bytes=cap,
    )
    assert rerun["idempotent"] is True


def test_quote_windows_matches_per_trade_scan_and_stays_symbol_indexed():
    trades = [_trade(i, SYM if i % 2 == 0 else SYM2) for i in range(40)]
    events = [_quote(i, SYM if i % 2 == 0 else SYM2) for i in range(40)]
    naive = []
    for trade in trades:
        naive.extend(quote_window(events, trade))
    assert quote_windows(events, trades) == naive
    assert quote_windows([], trades) == []
