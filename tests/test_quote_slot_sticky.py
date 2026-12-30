"""今天出过大单的合约当天一直留着报价名额。"""
from __future__ import annotations

import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

import quant_lab.quote_slot_allocator as qsa  # noqa: E402


def occ(i, right="C"):
    return f"SPX270115{right}{4_000_000 + i * 5000:08d}"


FAR = [occ(1200 + i) for i in range(300)]  # 离现价很远：平时分数低，90 秒后会被换掉


def busy(alloc, base, start, seconds, seed=1):
    rng = random.Random(seed)
    for k in range(start, start + seconds, 5):
        for _ in range(40):
            alloc.note_trade(occ(rng.randrange(1, 1000), "P"), premium=5e4, trade_ns=int((base + k) * 1e9))
        alloc.maybe_rotate(now=base + k, force=True)


def make():
    a = qsa.QuoteSlotAllocator(budget=400, rotate_s=0)
    a.set_context(day="2026-12-30", spots={"SPX": 7400.0})
    return a


def test_big_contracts_stay_all_day():
    a, base = make(), time.time()
    for s in FAR:
        a.note_trade(s, premium=2e6, trade_ns=int(base * 1e9), big=True)
    busy(a, base, 0, 1800)
    assert set(FAR) <= set(a.current()) and len(a.current()) == 400
    assert a.stats()["sticky_slots"] == 300


def test_cap_keeps_the_largest_and_leaves_room(monkeypatch):
    monkeypatch.setattr(qsa, "STICKY_MAX", 100)
    a, base = make(), time.time()
    for i, s in enumerate(FAR):
        a.note_trade(s, premium=1e6 + i * 1e4, trade_ns=int(base * 1e9), big=True)
    busy(a, base, 0, 1800)
    assert set(FAR[-100:]) <= set(a.current())
    assert len(set(FAR) & set(a.current())) < 150


def test_restore_after_restart_and_reset_next_day():
    a, base = make(), time.time()
    a.restore_big({s: 2e6 for s in FAR} | {"坏代码": 1e9})
    busy(a, base, 0, 300)
    assert set(FAR) <= set(a.current())
    a.set_context(day="2026-12-31")
    busy(a, base, 300, 1800)
    assert len(set(FAR) & set(a.current())) == 0


def test_new_big_print_still_gets_a_slot_at_once(monkeypatch):
    a, base = make(), time.time()
    a.restore_big({occ(i): 2e6 for i in range(500)})
    a.maybe_rotate(now=base, force=True)
    new = occ(1900)
    assert a.note_trade(new, premium=3e6, trade_ns=int(base * 1e9), big=True) is True and new in a.current()
    assert len(a.current()) == 400
