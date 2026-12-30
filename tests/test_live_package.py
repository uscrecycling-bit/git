"""场内 / 对敲组合：交易所没标多腿也要合成一张；有整组报价才判多空，拆腿不猜。"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import live_package as pkg  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402
from tests.test_407_item2_quote_direction import OPEN_NS, _combine, _ingest, _trade, make_tape, occ  # noqa: E402

MS = 1_000_000
C, P = occ("SPY", "C", 500), occ("SPY", "P", 500)
C2, P2 = occ("SPY", "C", 550), occ("SPY", "P", 450)


def row(i, symbol, size, ms, price=10.0, how="FLOOR", ticker="SPY", **more):
    return {"id": i, "symbol": symbol, "size": size, "ns": OPEN_NS + int(ms * MS), "price": price, "how": how, "ticker": ticker,
            "money": price * size * 100, "multi": False, "side": "bear", "deep": False, "ultra": False, **more}


def test_floor_slices_become_one_four_leg_package():
    rows = [row(1, P2, 300, 0, 7), row(2, C, 160, 0), row(3, P, 100, .4), row(4, C2, 225, .6, 5), row(5, C, 100, .9),
            row(6, P2, 188, 1, 7), row(7, P, 160, 60), row(8, C2, 360, 60, 5)]
    got = pkg.infer_packages(rows)
    assert [sorted(r["id"] for r in g) for g in got] == [[1, 2, 3, 4, 5, 6, 7, 8]]
    legs = {x["symbol"]: x for x in pkg.package_legs(got[0])}
    assert {s: x["size"] for s, x in legs.items()} == {P2: 488, C: 260, P: 260, C2: 585}
    assert all(x["multi"] and x["side"] == "unk" and "PACKAGE" in x["how"] for x in legs.values())
    assert rows[0]["multi"] is False and rows[0]["size"] == 300  # 原始行不改


@pytest.mark.parametrize("rows", [
    [row(1, C, 100, 0), row(2, C, 100, .1)],  # 同一合约拆单，不是组合
    [row(1, C, 100, 0), row(2, P, 100, 20)],  # 差 20 毫秒，又没有相同合约
    [row(1, C, 100, 0), row(2, P, 100, 0, how="CROSS")],  # 成交方式不同
    [row(1, C, 100, 0), row(2, occ("NVDA", "P", 200), 100, 0, ticker="NVDA")],  # 不同股票
    [row(1, C, 500, 0, how=""), row(2, P, 128, 0, how="")],  # 电子单碰巧同时，张数不成比例
    [row(1, C, 100, 0, how="FLOOR | STOCK-TIED"), row(2, P, 100, 0, how="FLOOR | STOCK-TIED")],  # 带股票另有规则
    [row(1, C, 100, 0, how="SWEEP"), row(2, P, 100, 0, how="SWEEP")],
])
def test_not_a_package(rows):
    assert pkg.infer_packages(rows) == []


def test_later_batch_only_joins_at_same_price():
    a = [row(1, C, 100, 0), row(2, P, 100, 0)]
    assert len(pkg.infer_packages(a + [row(3, C, 50, 100), row(4, P, 50, 100)])) == 1
    assert len(pkg.infer_packages(a + [row(3, C, 50, 100, 11), row(4, P, 50, 100)])) == 2


def test_electronic_same_moment_simple_ratio_joins():
    assert len(pkg.infer_packages([row(1, C, 200, 0, how=""), row(2, C2, 400, .2, how="")])) == 1


def put(tape, symbol, price, size, ns, tid, how="FLOOR", quote=None):
    if quote:
        _ingest(tape, symbol, *quote, ns - 200 * MS)
    _trade(tape, symbol, price, size, ns, tid)
    for r in tape.options.all():
        if r["symbol"] == symbol and r["ns"] == ns:
            r["how"] = how


def test_page_shows_one_unknown_order_not_two_fake_bears(tmp_path):
    tape = make_tape(tmp_path)
    put(tape, C, 19.1, 400, OPEN_NS, "a"), put(tape, P, 19.1, 400, OPEN_NS, "b")
    orders = _combine(tape)
    assert len(orders) == 1 and orders[0]["multi"] and len(orders[0]["legs"]) == 2
    slim = tape.state()["options"][0]
    assert slim["ocim_direction"] == "UNKNOWN" and slim["side"] not in ("bull", "bear")
    assert any("推断组合" in t for t in slim["cond_tags"])


@pytest.mark.parametrize("long_at,short_at,want", [(10.1, 4.9, "bull"), (9.9, 5.1, "bear")])
def test_call_spread_with_quotes_gets_direction(tmp_path, long_at, short_at, want):
    """买低卖高行权价的 Call 价差，两条腿都有有效报价：能判出多空。"""
    tape = make_tape(tmp_path)
    put(tape, C, long_at, 1200, OPEN_NS, "a", quote=(9.9, 10.1)), put(tape, C2, short_at, 1200, OPEN_NS, "b", quote=(4.9, 5.1))
    orders = _combine(tape)
    assert len(orders) == 1 and orders[0]["side"] == want, orders[0].get("reason")


def test_second_leg_arriving_later_rebuilds_the_first(tmp_path):
    tape = make_tape(tmp_path)
    put(tape, C, 19.1, 900, OPEN_NS, "a")
    assert len(_combine(tape)) == 1
    put(tape, P, 19.1, 900, OPEN_NS + MS, "b")
    tape.made = (tape.made[0], 0.0, tape.made[2])  # 走真实的增量路径
    tape.combine()
    assert len(tape.orders) == 1 and len(tape.orders[0]["legs"]) == 2


def test_no_weight_and_shipped():
    assert pkg.PRODUCTION_WEIGHT == 0.0 and lt.pkg is pkg
    assert "quant_lab/live_package.py" in (ROOT / "windows/window-files.txt").read_text(encoding="utf-8")
