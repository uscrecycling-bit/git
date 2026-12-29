"""ArcticDB query cache: synthetic Parquet fixtures only, no licensed ticks."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from quant_lab.arctic_store import (
    default_store_path,
    open_store,
    parity_day,
    read_source_day,
    repo_root,
)
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT
from scripts import arctic_store as cli

DAY1 = "2026-12-28"
DAY2 = "2026-12-29"
def _trade(i: int, *, day: str = DAY1, ticker: str = "NVDA", price: float = 10.0) -> dict:
    # 15:00 NY on `day` plus i milliseconds, stored as UTC nanoseconds.
    stamp = pd.Timestamp(f"{day} 15:00:00", tz="America/New_York") + pd.Timedelta(i, unit="ms")
    return {
        "underlying": ticker,
        "symbol": f"{ticker}270115C00200000",
        "execution_ts": int(stamp.tz_convert("UTC").value),
        "price": price + i * 0.01,
        "size": 10 + i,
        "event_key": f"{ticker}-{day}-{i}",
        "bid": 9.9,
        "ask": 10.1,
        "condition_flags": {"multi_leg": False},
    }


def _write_parquet_day(archive: Path, table: str, day: str, rows: list[dict], *, parts: int = 1) -> None:
    folder = archive / table
    folder.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    if "condition_flags" in frame.columns:
        frame["condition_flags"] = frame["condition_flags"].map(
            lambda v: json.dumps(v, separators=(",", ":")) if isinstance(v, dict) else v
        )
    if parts <= 1:
        frame.to_parquet(folder / f"{day}.parquet", index=False)
        return
    chunk = max(1, (len(frame) + parts - 1) // parts)
    for n in range(parts):
        piece = frame.iloc[n * chunk : (n + 1) * chunk]
        if piece.empty:
            continue
        piece.to_parquet(folder / f"{day}.part{n + 1:03d}.parquet", index=False)


def _write_csv_day(archive: Path, table: str, day: str, rows: list[dict]) -> None:
    folder = archive / table
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(folder / f"{day}.csv", index=False)


@pytest.fixture
def store(tmp_path):
    return open_store(tmp_path / "arctic", map_size="256MB")


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0


def test_default_store_path_is_outside_repo():
    path = default_store_path()
    assert repo_root() not in path.resolve().parents and path.resolve() != repo_root()
    with pytest.raises(ValueError, match="inside the git repo"):
        open_store(repo_root() / "data" / "arcticdb", map_size="256MB")


def test_ingest_parquet_shards_and_read(store, tmp_path):
    archive = tmp_path / "archive"
    rows = [_trade(i) for i in range(6)]
    _write_parquet_day(archive, "option_ocim_trades", DAY1, rows, parts=2)
    report = store.ingest_day(archive, "option_ocim_trades", DAY1)
    assert report["source_rows"] == 6
    assert report["written_rows"] == 6
    assert len(report["source_paths"]) == 2
    got = store.read("option_ocim_trades", start=DAY1, end=DAY1)
    assert len(got) == 6
    assert set(got["underlying"]) == {"NVDA"}
    projected = store.read("option_ocim_trades", start=DAY1, columns=["price", "size"])
    assert list(projected.columns) == ["price", "size"]
    assert projected["size"].tolist() == [10, 11, 12, 13, 14, 15]


def test_date_filter_and_ticker_filter(store, tmp_path):
    archive = tmp_path / "archive"
    _write_parquet_day(
        archive,
        "option_ocim_trades",
        DAY1,
        [_trade(0, ticker="NVDA"), _trade(1, ticker="TSLA"), _trade(2, ticker="NVDA")],
    )
    _write_parquet_day(
        archive,
        "option_ocim_trades",
        DAY2,
        [_trade(0, day=DAY2, ticker="NVDA", price=20.0)],
    )
    store.ingest_range(archive, DAY1, DAY2, tables=["option_ocim_trades"])
    day1 = store.read("option_ocim_trades", start=DAY1, end=DAY1)
    day2 = store.read("option_ocim_trades", start=DAY2, end=DAY2)
    nvda = store.read("option_ocim_trades", start=DAY1, end=DAY2, ticker="NVDA")
    assert len(day1) == 3 and len(day2) == 1
    assert set(nvda["underlying"]) == {"NVDA"} and len(nvda) == 3
    both = store.read("option_ocim_trades", start=DAY1, end=DAY2)
    assert len(both) == 4


def test_idempotent_reingest_replaces_the_day(store, tmp_path):
    archive = tmp_path / "archive"
    first = [_trade(i) for i in range(4)]
    _write_parquet_day(archive, "option_ocim_trades", DAY1, first)
    store.ingest_day(archive, "option_ocim_trades", DAY1)
    store.ingest_day(archive, "option_ocim_trades", DAY1)
    again = store.read("option_ocim_trades", start=DAY1, end=DAY1)
    assert len(again) == 4
    assert again["event_key"].nunique() == 4

    changed = [_trade(i, price=50.0) for i in range(2)]
    _write_parquet_day(archive, "option_ocim_trades", DAY1, changed)
    store.ingest_day(archive, "option_ocim_trades", DAY1)
    replaced = store.read("option_ocim_trades", start=DAY1, end=DAY1)
    assert len(replaced) == 2
    assert replaced["price"].min() >= 50.0


def test_csv_daily_shard_ingests_when_parquet_absent(store, tmp_path):
    archive = tmp_path / "archive"
    rows = [
        {"日期": DAY1, "时间": "10:00:00.000", "代码": "NVDA", "合约": "NVDA270115C00140000", "价格": 5.0, "张数": 10, "成交额": 5000},
        {"日期": DAY1, "时间": "10:01:00.000", "代码": "TSLA", "合约": "TSLA270115C00200000", "价格": 6.0, "张数": 11, "成交额": 6600},
    ]
    _write_csv_day(archive, "option_trades", DAY1, rows)
    store.ingest_day(archive, "option_trades", DAY1)
    got = store.read("option_trades", start=DAY1, ticker="NVDA", columns=["代码", "价格", "张数"])
    assert len(got) == 1 and got.iloc[0]["代码"] == "NVDA"


def test_parity_matches_and_mismatch_fails(store, tmp_path):
    archive = tmp_path / "archive"
    rows = [_trade(i) for i in range(5)]
    _write_parquet_day(archive, "option_ocim_trades", DAY1, rows)
    store.ingest_day(archive, "option_ocim_trades", DAY1)
    ok = parity_day(store, archive, "option_ocim_trades", DAY1)
    assert ok["ok"] is True
    assert ok["source_rows"] == ok["arctic_rows"] == 5
    assert cli.main(["--store", str(store.path), "--map-size", "256MB", "parity", "--archive", str(archive), "--day", DAY1, "--tables", "option_ocim_trades"]) == 0

    broken = store.read("option_ocim_trades", start=DAY1, end=DAY1)
    # Drop one cached row by rewriting the NVDA symbol without the last trade.
    symbol = "option_ocim_trades/NVDA"
    kept = store.lib.read(symbol).data.iloc[:-1]
    store.lib.write(symbol, kept, prune_previous_versions=True)
    bad = parity_day(store, archive, "option_ocim_trades", DAY1)
    assert bad["ok"] is False
    assert bad["source_rows"] != bad["arctic_rows"]
    assert cli.main(["--store", str(store.path), "--map-size", "256MB", "parity", "--archive", str(archive), "--day", DAY1, "--tables", "option_ocim_trades"]) == 1


def test_read_source_prefers_parquet_parts(tmp_path):
    archive = tmp_path / "archive"
    rows = [_trade(i) for i in range(4)]
    _write_parquet_day(archive, "option_ocim_trades", DAY1, rows, parts=2)
    frame = read_source_day(archive, "option_ocim_trades", DAY1)
    assert len(frame) == 4
