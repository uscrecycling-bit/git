"""Cloud snapshot → sqrc-data hourly shards: cursor, idempotency, split, merge-only."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from quant_lab.cloud_snapshot_db import (
    apply_snapshot_to_tree,
    attach_quote_fields,
    incremental_rows,
    load_hour_rows,
    merge_trade_rows,
    prefer_record,
    trade_key,
    verify_tree,
    write_hour_shards,
)
from quant_lab.live_record_io import load_day_records
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

ET = ZoneInfo("America/New_York")
DAY = "2026-12-29"


def _ns(hour: int, minute: int = 0) -> int:
    stamp = datetime(2026, 12, 29, hour, minute, tzinfo=ET)
    return int(stamp.timestamp() * 1_000_000_000)


def _trade(n: int, *, hour: int = 10, direction: str = "UNKNOWN", bid=None, ask=None, trade_id: str | None = None) -> dict:
    return attach_quote_fields({
        "symbol": "SPY261218C00600000",
        "execution_ts": _ns(hour, n),
        "price": 1.25 + n * 0.01,
        "size": 100 + n,
        "trade_id": trade_id or f"t{n}",
        "event_key": f"id|cloud|SPY261218C00600000|{trade_id or f't{n}'}",
        "bid": bid,
        "ask": ask,
        "quote_lag_ms": 12 if bid is not None else None,
        "quote_source": "live" if bid is not None else "missing",
        "direction": direction,
        "source": "cloud_recorder",
    })


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0


def test_incremental_cursor_only_emits_new_or_upgraded_rows():
    first = [_trade(1, bid=1.2, ask=1.3, direction="BULL"), _trade(2)]
    second = first + [_trade(3, hour=11)]
    assert [trade_key(r) for r in incremental_rows(first, [])] == [trade_key(r) for r in first]
    nxt = incremental_rows(second, first)
    assert [trade_key(r) for r in nxt] == [trade_key(second[2])]
    upgraded = [_trade(2, bid=1.1, ask=1.2, direction="BEAR")]
    got = incremental_rows(upgraded, first)
    assert len(got) == 1 and trade_key(got[0]) == trade_key(first[1])


def test_rerun_same_snapshot_is_idempotent(tmp_path):
    trades = [_trade(1, bid=1.2, ask=1.3, direction="BULL"), _trade(2, hour=11)]
    nbbo = trades
    first = apply_snapshot_to_tree(tmp_path, DAY, trades, nbbo)
    verify_tree(tmp_path, first)
    keys_before = {trade_key(r) for r in load_day_records(tmp_path / "live_window" / "ocim01", DAY)}
    second = apply_snapshot_to_tree(tmp_path, DAY, trades, nbbo)
    keys_after = {trade_key(r) for r in load_day_records(tmp_path / "live_window" / "ocim01", DAY)}
    assert keys_before == keys_after
    assert second["new_trades"] == 0
    assert second["trade_keys"] == first["trade_keys"] == 2


def test_hour_shard_splits_when_over_cap(tmp_path):
    folder = tmp_path / "live_window" / "ocim01" / DAY
    rows = [_trade(i, hour=10) for i in range(40)]
    written = write_hour_shards(folder, "10", rows, max_shard_bytes=200)
    assert len(written) >= 2
    assert all(item["bytes"] < 100 * 1024 * 1024 for item in written)
    stored = load_hour_rows(folder, "10")
    assert {trade_key(r) for r in stored} == {trade_key(r) for r in rows}
    names = sorted(p.name for p in folder.iterdir() if p.is_file())
    assert any(".part" in name for name in names)


def test_merge_only_never_shrinks_or_overwrites_known_direction(tmp_path):
    folder = tmp_path / "ocim"
    kept = _trade(1, bid=1.2, ask=1.3, direction="BULL")
    write_hour_shards(folder, "10", [kept, _trade(2, direction="BEAR")])
    before = load_hour_rows(folder, "10")
    assert len(before) == 2
    weaker = _trade(1, direction="UNKNOWN")
    write_hour_shards(folder, "10", [weaker])
    after = load_hour_rows(folder, "10")
    assert len(after) == 2
    row = next(r for r in after if trade_key(r) == trade_key(kept))
    assert row["direction"] == "BULL"
    assert row["bid"] == 1.2 and row["ask"] == 1.3
    merged = prefer_record(kept, weaker)
    assert merged["direction"] == "BULL"
    union = merge_trade_rows(before, [weaker])
    assert len(union) == 2


def test_snapshot_writes_five_quote_fields_and_hour_layout(tmp_path):
    work = tmp_path / "run"
    work.mkdir()
    rec = _trade(4, hour=10, bid=2.0, ask=2.2, direction="BULL")
    (work / "sides.ocim01.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    meta = {
        "key": f"{rec['symbol']}|{rec['execution_ts']}|{rec['price']:g}|{int(rec['size'])}",
        "symbol": rec["symbol"],
        "trade_ns": rec["execution_ts"],
        "price": rec["price"],
        "size": rec["size"],
        "bid": 2.0,
        "ask": 2.2,
        "quote_lag_ms": 12,
        "quote_source": "live",
        "nbbo_lean": "bull",
    }
    (work / "sides.jsonl").write_text(json.dumps(meta) + "\n", encoding="utf-8")
    data = tmp_path / "db"
    from quant_lab.cloud_snapshot_db import ingest_local_snapshot

    result = ingest_local_snapshot(work, data, DAY, push=False)
    assert result["local_trades"] == 1
    stored = load_day_records(data / "live_window" / "ocim01", DAY)
    assert stored[0]["bid"] == 2.0
    assert stored[0]["ask"] == 2.2
    assert stored[0]["quote_lag_ms"] == 12
    assert stored[0]["quote_source"] == "live"
    assert stored[0]["direction"] == "BULL"
    hour_dir = data / "live_window" / "ocim01" / DAY
    assert any(p.name.startswith("10.jsonl") for p in hour_dir.iterdir())
    nbbo = load_day_records(data / "live_window" / "nbbo", DAY)
    assert nbbo[0]["direction"] == "BULL"
    assert (data / "live_window" / "cloud_snapshot_cursor" / f"{DAY}.json").is_file()


def test_workflow_keeps_artifact_fallback_and_continues_on_db_error():
    root = Path(__file__).resolve().parents[1]
    action = (root / ".github/actions/sides-snap/action.yml").read_text(encoding="utf-8")
    workflow = (root / ".github/workflows/option-sides.yml").read_text(encoding="utf-8")
    store = (root / ".github/workflows/option-trades-store.yml").read_text(encoding="utf-8")
    assert "upload-artifact@v4" in action
    assert "continue-on-error: true" in action
    assert "cloud_snapshot_to_db.py" in action
    assert "SQRC_DATA_TOKEN" in workflow
    assert "live_window" in store
    assert "retention-days: 1" in action
