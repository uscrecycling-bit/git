"""来一笔组合单，只重算那一小组；其他组合沿用上次结果，和整份重算一模一样。"""
import json

import pandas as pd

from quant_lab import live_tape as lt
from quant_lab.ocim_v3 import live as v3

DAY = "2026-12-29"
BOUNDS = (pd.Timestamp(f"{DAY} 09:30", tz="America/New_York"), pd.Timestamp(f"{DAY} 16:00", tz="America/New_York"))
T0 = pd.Timestamp(f"{DAY} 10:00", tz="America/New_York").value


def leg(ns, strike, size=6000, right="C", multi=True):
    return {"ns": ns, "time": "10:00:00", "ticker": "SPY", "right": right, "strike": strike, "exp": "2027-01-15",
            "price": 5.0, "size": size, "money": 5.0 * size * 100, "multi": multi,
            "symbol": f"SPY270115{right}{int(strike * 1000):08d}", "side": "unk", "q": [None, None, None],
            "deep": False, "how": "", "codes": "f" if multi else "", "ultra": False, "exchange": "C", "trade_id": f"{ns}{strike}"}


def tape():
    t = lt.Tape(["SPY"])
    t.reset_stock(DAY, BOUNDS)
    t.reset_option(DAY, BOUNDS)
    return t


def feed(t, rows):
    t.options.add([(lt.option_print_key(r["symbol"], r["ns"], r["price"], r["size"], r["exchange"], r["trade_id"]), dict(r)) for r in rows])
    t.made = (t.made[0], 0.0, t.made[2])
    t.combine()


def shown(t):
    return sorted(json.dumps({k: v for k, v in o.items() if k != "id"}, sort_keys=True, default=str) for o in t.orders)


def spreads(n):
    return [[leg(T0 + i * 10**9, 600 + i), leg(T0 + i * 10**9 + 1000, 610 + i)] for i in range(n)]


def test_new_combo_only_recomputes_its_own_group(monkeypatch):
    t = tape()
    pairs = spreads(40)
    feed(t, [r for p in pairs[1:] for r in p])
    kept = {id(o) for o in t.orders}
    calls = []
    real = v3.pair_prints
    monkeypatch.setattr(v3, "pair_prints", lambda prints, **k: calls.append(len(prints)) or real(prints, **k))
    feed(t, pairs[0])  # 晚到、时间最早：旧写法会让后面全部移位重算
    assert len(t.orders) == 40
    assert len([o for o in t.orders if id(o) in kept]) == 39
    assert sum(calls) <= 4


def test_piecewise_equals_all_at_once():
    pairs = spreads(12)
    # 5 毫秒内连着来的四条腿、单腿单也要一致
    pairs.append([leg(T0 + 10**11, 580, right="P"), leg(T0 + 10**11, 590, right="P"),
                  leg(T0 + 10**11 + 4_000_000, 620), leg(T0 + 10**11 + 4_000_000, 630)])
    pairs.append([leg(T0 + 2 * 10**11, 640, multi=False)])
    one, many = tape(), tape()
    feed(one, [r for p in pairs for r in p])
    for p in reversed(pairs):
        for r in p:
            feed(many, [r])
    assert len(one.orders) == 14
    assert shown(one) == shown(many)


def test_slow_recompute_leaves_room_for_receiving():
    t = tape()
    feed(t, spreads(1)[0])
    t._combine_cost = 0.7
    t.options.add([(("x",), leg(T0 + 5 * 10**9, 700))])
    made = t.made
    t.combine()
    assert t.made == made  # 刚花了 0.7 秒，要先歇一会
    t.made = (t.made[0], t.made[1] - 3, t.made[2])
    t.combine()
    assert len(t.orders) == 2


def test_repeat_keys_order_is_fixed():
    o = {"ticker": "SPY", "legs": [leg(T0, 610), leg(T0, 600)]}
    assert [k[2] for k in lt._repeat_keys(o)] == [600.0, 610.0]
