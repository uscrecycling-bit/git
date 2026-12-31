"""DPIM compare CLI prints aggregates only; no raw trades, accuracy N/A."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from quant_lab import dpim_compare as cmp  # noqa: E402
from quant_lab.dpim_resolve import PRODUCTION_WEIGHT  # noqa: E402


def _write_day(folder: Path, day: str, rows: list[str]) -> None:
    header = "日期,时间,代码,时段,价格,股数,成交额,条件码,作废,买价,卖价,推断方向,方向来源,quote_ts\n"
    (folder / f"{day}.csv").write_text(header + "".join(rows), encoding="utf-8")


def test_compare_prints_aggregates_not_raw_trades(tmp_path, capsys):
    folder = tmp_path / "darkpool_trades"
    folder.mkdir()
    _write_day(folder, "2026-12-28", [
        "2026-12-28,10:00:00.500,SPY,盘中,100.10,20000,2002000,@,,99.90,100.10,偏买,quote,2026-12-28T15:00:00.200000000Z\n",
        "2026-12-28,10:01:00.500,SPY,盘中,100.00,50000,5000000,@,,99.90,100.10,偏买,tick,2026-12-28T15:01:00.200000000Z\n",
        "2026-12-28,16:10:00.000,QQQ,盘后,400.00,20000,8000000,7,,399.90,400.10,偏卖,quote,\n",
    ])
    code = cmp.main(["--archive-dir", str(folder), "--days", "2026-12-28:2026-12-28"])
    out = capsys.readouterr().out
    assert code == 0
    assert "准确率：N/A" in out
    assert f"PRODUCTION_WEIGHT={PRODUCTION_WEIGHT}" in out
    assert "归档 ≥$1M" in out and "看板 ≥$5M" in out
    assert "常规盘 ≥$1M" in out
    assert "旧新分歧" in out
    assert "几何覆盖" in out and "因果已验证覆盖" in out
    assert "严格净额只计 A" in out
    # no raw trade dump
    assert "20000" not in out
    assert "100.10" not in out
    assert "SPY" not in out


def test_compare_missing_archive_reports_blocker(tmp_path, capsys):
    code = cmp.main(["--archive-dir", str(tmp_path), "--days", "2026-12-28:2026-12-30"])
    out = capsys.readouterr().out
    assert code == 2
    assert "准确率 N/A" in out
    assert "所有者电脑" in out


def test_conservation_in_summary_counts():
    rows = [
        {"money": 2_002_000, "推断方向": "偏买", "条件码": "@", "ns": 1, "when": "", "时段": "盘中", "quote_ts": "x"},
        {"money": 6_000_000, "推断方向": "偏卖", "条件码": "@", "ns": 2, "when": "", "时段": "盘中", "quote_ts": "x"},
    ]
    resolved = [
        {"dpim": {"grade": "A", "side": 1, "position": "ASK", "reason": "", "certified": True}},
        {"dpim": {"grade": "U", "side": 0, "position": "MID", "reason": "mid,no_prior", "certified": False}},
    ]
    summary = cmp.summarize(rows, resolved)
    b = summary["slices"]["archive_1m"]
    assert b["n"] == 2
    assert sum(b["grades"][g]["n"] for g in cmp.GRADES) == 2
    assert abs(sum(b["grades"][g]["notional"] for g in cmp.GRADES) - b["notional"]) < 1e-6
