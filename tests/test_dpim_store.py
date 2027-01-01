"""DPIM derived store keeps >= $1M prints only, merge-only, paginated."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from quant_lab import dpim_store as st  # noqa: E402


def test_store_skips_sub_million_and_does_not_overwrite(tmp_path):
    rows = [
        {"symbol": "SPY", "ns": 1, "trade_id": "a", "price": 100.0, "size": 20000, "notional": 2_000_000,
         "front": "BUY", "grade": "A", "side": 1},
        {"symbol": "SPY", "ns": 2, "trade_id": "b", "price": 100.0, "size": 100, "notional": 10_000,
         "front": "SELL", "grade": "A", "side": -1},
        {"symbol": "SPY", "ns": 3, "trade_id": "c", "price": 50.0, "size": 30000, "notional": 1_500_000,
         "front": "?", "grade": "U", "side": 0},
    ]
    assert st.merge_prints(tmp_path, "2026-12-31", rows) == 2
    again = [dict(rows[0], front="SELL", grade="B")]
    assert st.merge_prints(tmp_path, "2026-12-31", again) == 0
    page = st.page_prints(tmp_path, "2026-12-31", "SPY", limit=10)
    assert page["total"] == 2
    fronts = {r["front"] for r in page["rows"]}
    assert fronts == {"BUY", "?"}
    agg = {r["symbol"]: r for r in st.aggregates(tmp_path, "2026-12-31")}
    assert agg["SPY"]["n"] == 2
    assert agg["SPY"]["?"] == 1_500_000
    assert agg["SPY"]["unk_share"] == 1_500_000 / 3_500_000
    assert agg["SPY"]["U"] == 1_500_000


def test_estimate_reports_requests_and_disk():
    got = st.estimate_day()
    assert got["requests"] > 0 and got["disk_mb_order"] > 0
