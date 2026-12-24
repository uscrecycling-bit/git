"""SQRC 操作系统 V2.0：闸门、总仓位、行业、回撤。"""
import json

import pandas as pd
import pytest

from tests.test_paper_trading import board, pt

EQ = 100_000.0


@pytest.fixture
def world(monkeypatch, tmp_path):
    r = pd.concat([board().iloc[[0]].assign(代码=c, 行业=sec) for c, sec in (("AAA", "XLK"), ("EEE", "SMH"), ("FFF", "XLV"))], ignore_index=True)
    real = pd.read_csv
    monkeypatch.setattr(pt.pd, "read_csv", lambda p, *a, **k: r if str(p).endswith("resonance_board.csv") else real(p, *a, **k))
    monkeypatch.setattr(pt, "value_lists", lambda: (set(), set()))
    monkeypatch.setattr(pt, "kline", lambda t: pd.DataFrame({"High": [101.0] * 30, "Low": [99.0] * 30, "Close": [100.0] * 30}))
    monkeypatch.setattr(pt, "not_correlated", lambda *a: True)
    monkeypatch.setattr(pt, "D", tmp_path)
    monkeypatch.setattr(pt, "pick_short", lambda r, taken, n: r.iloc[0:0])

    def run(status, mv=None, above=True):
        monkeypatch.setattr(pt, "current_gate", lambda: pt.market_gate(status, above))
        return pt.plan(pd.DataFrame(columns=pt.COLS), EQ, mv or {}, False)[1]
    return run


def cost(buys):
    return sum(b["股数"] * 100 for b in buys)


def test_gate_table():
    assert pt.market_gate("确认上升", True)["上限"] == 0.9
    for s, up in (("上升承压", True), ("确认上升", False), ("", True)):
        g = pt.market_gate(s, up)
        assert (g["上限"], g["系数"]) == (0.5, 0.5)
    assert pt.market_gate("调整中", True)["系数"] == 0


def test_half_gate_halves_even_with_tight_stop():
    assert pt.shares(EQ, "中线", 31.89, 30.36, 30_000, 1.0) == 313
    assert pt.shares(EQ, "中线", 31.89, 30.36, 30_000, 0.5) == 156


def test_total_cap_blocks_and_limits(world):
    assert world("上升承压", {"X": 57_000}) == []
    assert 0 < cost(world("上升承压", {"X": 48_000})) <= 2_000
    assert world("调整中") == []
    assert len(world("确认上升")) == 3


def test_sector_cap_counts_semis_as_tech(world):
    buys = world("确认上升", {"AAA": 25_000})
    assert sum(b["股数"] * 100 for b in buys if b["代码"] in ("AAA", "EEE")) <= 5_000
    assert any(b["代码"] == "FFF" for b in buys)


def test_drawdown_latches_until_reset(world, tmp_path):
    pd.DataFrame({"日期": ["2026-01-02", "2026-02-02", "2026-03-02"], "净值": [100, 87, 99]}).to_csv(tmp_path / "净值.csv", index=False)
    assert pt.drawdown_paused(99) and world("确认上升") == []
    (tmp_path / "开关.json").write_text(json.dumps({"enabled": True, "回撤重置日": "2026-03-01"}), encoding="utf-8")
    assert not pt.drawdown_paused(99)


def test_gate_text_explains(monkeypatch, tmp_path):
    monkeypatch.setattr(pt, "D", tmp_path)
    t = pt.gate_text(pt.market_gate("上升承压", True), EQ, {"X": 57_000})
    assert "上限 50%" in t and "已用 57%" in t and "不开新仓（已到上限）" in t
