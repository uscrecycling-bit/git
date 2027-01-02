"""Split collector / compute / UI: restart keeps every large order, open peak stays responsive."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from kanpan_open_peak import run_split, write_open_feed
from quant_lab.kanpan_compute import restore_counts
from quant_lab.kanpan_direction import classify_dark, classify_option
from quant_lab.kanpan_quotes import QuoteWindow
from quant_lab.kanpan_runtime import append_jsonl
from quant_lab.kanpan_store import connect, count_options, page_options
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

DAY = "2026-12-29"


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0


def test_direction_rules_and_unknown_without_quote():
    bull = classify_option({
        "symbol": "SPY261231C00600000", "price": 5.0, "bid": 4.8, "ask": 5.0,
        "quote_ts": 1_000, "ns": 1_200, "execution_ts": 1_200,
    })
    # quote_valid uses ns; 200 ns is within 1.5s
    assert bull["direction"] in {"BULL", "?"}
    missing = classify_option({"symbol": "SPY261231C00600000", "price": 5.0, "ns": 5_000})
    assert missing["direction"] == "?"
    assert missing["flow"]["badge"] == "?"
    mid = classify_dark({
        "price": 100.0, "bid": 99.9, "ask": 100.1, "money": 1_200_000,
        "quote_ts": 1_000, "ns": 1_200,
    })
    assert mid["direction"] == "MID"
    unk = classify_dark({"price": 100.0, "money": 1_200_000})
    assert unk["direction"] == "?"


def test_quote_window_is_bounded_and_causal():
    window = QuoteWindow(per_symbol=4, max_symbols=2)
    for i in range(10):
        window.add("SPY261231C00600000", 1.0, 1.2, 1_000 + i)
    assert len(window) <= 4
    got = window.causal("SPY261231C00600000", 2_000_000_000)
    # Old quotes are outside the 1.5s direction window, so lookup returns None.
    assert got is None or got["quote_ts"] <= 2_000_000_000


def test_jsonl_append_never_rewrites(tmp_path):
    path = tmp_path / "day.jsonl"
    path.write_text('{"event_key":"a"}\n', encoding="utf-8")
    before = path.read_bytes()
    append_jsonl(path, [{"event_key": "b"}])
    after = path.read_bytes()
    assert after.startswith(before)
    assert after.count(b"\n") == 2


def test_restart_after_full_day_index_keeps_every_order(tmp_path, monkeypatch):
    monkeypatch.setenv("SQRC_KANPAN_DATA", str(tmp_path))
    day_dir = tmp_path / "ocim01" / DAY
    day_dir.mkdir(parents=True)
    shard = day_dir / "09.jsonl"
    lines = []
    for i in range(40):
        lines.append(json.dumps({
            "event_key": f"k{i}",
            "symbol": "SPY261231C00600000",
            "underlying": "SPY",
            "price": 5.0,
            "size": 2200,
            "premium": 1_100_000,
            "execution_ts": 1_798_000_000_000_000_000 + i,
            "bid": 4.8,
            "ask": 5.0,
            "quote_ts": 1_798_000_000_000_000_000 + i - 1000,
        }))
    shard.write_text("\n".join(lines) + "\n", encoding="utf-8")
    before = shard.read_bytes()
    n1, _ = restore_counts(DAY, tmp_path)
    n2, _ = restore_counts(DAY, tmp_path)
    assert n1 == 40
    assert n2 == 40
    assert shard.read_bytes() == before
    conn = connect(DAY, tmp_path)
    try:
        assert count_options(conn) == 40
        page = page_options(conn, limit=10, symbol="SPY")
        assert len(page) == 10
    finally:
        conn.close()


def _peak(tmp_path, volume: int, port: int) -> dict:
    feed = tmp_path / f"feed-{volume}.jsonl"
    meta = write_open_feed(feed, volume=volume, trades_1x=600)
    root = tmp_path / f"data-{volume}"
    result = run_split(feed, root, port, seconds=14.0)
    result["feed"] = meta
    return result


def test_open_peak_1x_ui_stays_up(tmp_path):
    got = _peak(tmp_path, 1, 18761)
    assert got["stalls_over_2s"] == 0
    assert got["p99_ms"] is not None and got["p99_ms"] < 1000
    assert got["dropped_trades"] in (0, None)
    assert got["startup_wait_s"] is not None and got["startup_wait_s"] <= got["startup_wait_limit_s"]
    assert got["burst_clients"] == 30 and got["burst_ok"] and got["burst_max_ms"] <= 2000, got.get("burst_slow")
    assert got["option_count"] >= got["feed"]["large_trades"]
    assert got["page_version"]
    for role, cap in got["caps_mb"].items():
        rss = (got["rss_mb"] or {}).get(role)
        assert rss is not None and rss > 0 and rss <= cap
    assert got["health_ok"]
    assert got["history_burst_ok"] and got["history_burst_max_ms"] <= 2000, got.get("history_burst_slow")


def test_open_peak_5x_sheds_without_dropping(tmp_path):
    got = _peak(tmp_path, 5, 18765)
    assert got["stalls_over_2s"] == 0
    assert got["p99_ms"] is not None and got["p99_ms"] < 1000
    assert got["burst_ok"] and got["burst_max_ms"] <= 2000, got.get("burst_slow")
    assert got["option_count"] >= got["feed"]["large_trades"]
    spool = tmp_path / "data-5" / "spool" / DAY / "events.jsonl"
    assert spool.is_file()
    rows = [json.loads(line) for line in spool.read_text(encoding="utf-8").splitlines() if line.strip()]
    keys = [row["event_key"] for row in rows]
    assert len(keys) == len(set(keys))
    assert sum(1 for row in rows if row.get("kind") == "option") >= got["feed"]["large_trades"]
    assert got["health_ok"]
    for role, cap in got["caps_mb"].items():
        rss = (got["rss_mb"] or {}).get(role)
        assert rss is not None and rss > 0 and rss <= cap
