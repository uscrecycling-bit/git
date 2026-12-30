"""整张组合的次日持仓核对。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import live_flow_view as fv  # noqa: E402

A, B = "SPY270115C00500000", "SPY270319C00500000"


def order(sizes=(1000, 1000), side="unk", money=2e6, **more):
    return {"ticker": "SPY", "name": "看涨日历", "multi": True, "side": side, "money": money,
            "legs": [{"symbol": s, "size": n, "prev_oi": 5000, "exp": f"20{s[3:5]}-{s[5:7]}-{s[7:9]}", "strike": 500, "right": "C", "price": 10}
                     for s, n in zip((A, B), sizes)], **more}


def check(orders, today):
    return fv.verify_oi_change({"2026-12-29": fv.oi_day_snapshot(orders)}, "2026-12-30", today)["combos"]


@pytest.mark.parametrize("a,b,want", [(6000, 6000, "opened"), (4000, 4000, "closed"), (4000, 6000, "rolled"), (5100, 6000, "unclear"), (5000, 5000, "unclear")])
def test_whole_combo_verdict(a, b, want):
    [c] = check([order()], {A: a, B: b})
    assert c["status"] == want and [l["oi_change"] for l in c["legs"]] == [a - 5000, b - 5000]


def test_same_legs_add_up_before_comparing():
    [c] = check([order(), order()], {A: 6000, B: 6000})  # 当天共 2000 张，只增加 1000：刚好一半
    assert c["orders"] == 2 and c["legs"][0]["size"] == 2000 and c["status"] == "opened"
    assert check([order(), order(), order()], {A: 6000, B: 6000})[0]["status"] == "unclear"


def test_missing_oi_is_not_guessed_and_singles_are_skipped():
    assert check([order()], {A: 6000})[0]["status"] == "none"
    single = order() | {"multi": False}
    single["legs"] = single["legs"][:1]
    assert check([single], {A: 6000}) == []


def test_conflicting_direction_becomes_unknown_and_json_safe():
    snap = fv.oi_day_snapshot([order(side="bull"), order(side="bear")])
    assert snap["combos"][0]["tier"] == "unk"
    json.dumps(snap)


def test_old_history_without_combos_still_works():
    doc = fv.oi_day_snapshot([order()])
    doc.pop("combos")
    assert fv.verify_oi_change({"2026-12-29": doc}, "2026-12-30", {A: 6000})["combos"] == []
