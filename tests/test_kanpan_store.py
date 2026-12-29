"""SQLite WAL store: keyset pages, merge writes, incremental summaries."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from quant_lab.kanpan_store import KanpanStore, LatestQuoteMap, connect_sqlite, process_rss_bytes


def _order(i: int, side: str = "bull") -> dict:
    return {
        "id": i,
        "ns": 1_000_000_000 + i,
        "ticker": "NVDA",
        "money": 300_000.0,
        "side": side,
        "ultra": False,
        "time": "10:00:00",
        "legs": [],
    }


def test_keyset_pagination_walks_the_day(tmp_path):
    store = KanpanStore(tmp_path / "day.sqlite")
    for i in range(1, 26):
        store.upsert_order(_order(i))
    first = store.page("orders", limit=10)
    assert [r["id"] for r in first["rows"]] == list(range(25, 15, -1))
    assert first["next"]["after_id"] == 16
    second = store.page("orders", limit=10, after_ns=first["next"]["after_ns"], after_id=first["next"]["after_id"])
    assert [r["id"] for r in second["rows"]] == list(range(15, 5, -1))
    third = store.page("orders", limit=10, after_ns=second["next"]["after_ns"], after_id=second["next"]["after_id"])
    assert [r["id"] for r in third["rows"]] == list(range(5, 0, -1))
    assert third["next"] is None
    store.close()


def test_merge_never_drops_existing_rows(tmp_path):
    store = KanpanStore(tmp_path / "day.sqlite")
    store.upsert_order(_order(1, "unk"))
    store.replace_orders([_order(1, "bull"), _order(2, "bear")])
    store.replace_orders([_order(2, "bear")])  # missing id 1 must stay
    assert store.count("orders") == 2
    assert store.get("orders", 1)["side"] == "bull"
    store.close()


def test_incremental_dark_summary(tmp_path):
    store = KanpanStore(tmp_path / "day.sqlite")
    store.upsert_dark({"id": 1, "ns": 10, "ticker": "SPY", "money": 2_000_000, "side": "bull", "ultra": False})
    store.upsert_dark({"id": 2, "ns": 11, "ticker": "SPY", "money": 1_500_000, "side": "bear", "ultra": True})
    store.upsert_dark({"id": 1, "ns": 10, "ticker": "SPY", "money": 2_000_000, "side": "bear", "ultra": False})
    got = store.summaries("dark")[0]
    assert got["n"] == 2
    assert got["bull"] == 0
    assert got["bear"] == 3_500_000
    assert got["ultra"] == 1
    store.close()


def test_sqlite_cache_is_bounded(tmp_path):
    path = tmp_path / "cache.sqlite"
    con = connect_sqlite(path)
    cache = con.execute("PRAGMA cache_size").fetchone()[0]
    mmap = con.execute("PRAGMA mmap_size").fetchone()[0]
    mode = con.execute("PRAGMA journal_mode").fetchone()[0]
    con.close()
    assert int(cache) < 0  # negative means KiB
    assert abs(int(cache)) <= 2048
    assert int(mmap) == 0
    assert str(mode).lower() == "wal"


def test_quote_map_keeps_latest_and_previous_then_evicts():
    quotes = LatestQuoteMap()
    quotes.put("NVDA270115C00200000", [9.9, 10.1, 100], 100)
    quotes.put("NVDA270115C00200000", [11.0, 11.2, 200], 200)
    hist = list(quotes["NVDA270115C00200000"])
    assert hist[0][0] == [9.9, 10.1, 100]
    assert hist[-1][0] == [11.0, 11.2, 200]
    quotes["NVDA270115C00200000"].touched = 0.0
    dropped = quotes.evict(idle_s=0.01, cap=10)
    assert dropped >= 1
    assert "NVDA270115C00200000" not in quotes


def test_quote_ring_keeps_causal_window_and_caps_rows(monkeypatch):
    monkeypatch.setattr("quant_lab.kanpan_store.QUOTE_RING_S", 5.0)
    monkeypatch.setattr("quant_lab.kanpan_store.QUOTE_RING_MAX", 8)
    quotes = LatestQuoteMap()
    symbol = "NVDA270115C00200000"
    base = 1_000_000_000_000
    for i in range(20):
        quotes.put(symbol, [1.0, 1.1, base + i * 100_000_000], base + i)
    ring = quotes[symbol]
    assert 1 < len(ring) <= 8
    newest = ring[-1][0][2]
    assert newest - ring[0][0][2] <= 5_000_000_000
    # A quote older than the 5s ring is gone; the ring itself stays capped.
    quotes.put(symbol, [1.2, 1.3, base + 20_000_000_000], base + 20)
    assert quotes[symbol][0][0][2] >= base + 15_000_000_000


def test_rss_reader_returns_positive():
    assert process_rss_bytes() > 0
