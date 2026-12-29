"""#419 审核时复现的 5 个问题：组合小腿、每日记录、晚到的 OI、画面子进程卡死、报价比成交先到。"""
from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import live_window as lw  # noqa: E402
from quant_lab import live_nbbo as nbbo  # noqa: E402
from quant_lab import live_quote_engine as lq  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402
from quant_lab import snapshot_worker as sw  # noqa: E402
from quant_lab.ocim_v3.recording import MULTI_LEG_CODES  # noqa: E402
from quant_lab.opra_reader_proc import QuoteCoalescer  # noqa: E402

NY = "America/New_York"
A, C = "SPY270115C00750000", "SPY270115C00760000"
MULTI = sorted(MULTI_LEG_CODES)[0]


@pytest.fixture
def live(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_WINDOW_WATCHLIST_PATH", str(tmp_path / "wl.json"))
    day = pd.Timestamp.now(tz=NY).strftime("%Y-%m-%d")
    bounds = (pd.Timestamp(f"{day} 00:00", tz=NY), pd.Timestamp(f"{day} 23:59:59", tz=NY))
    tape = lt.Tape(["SPY", "QQQ"])
    tape.reset_stock(day, bounds)
    tape.reset_option(day, bounds)
    engine = lq.LiveQuoteEngine(tape)
    tape.quote_engine = engine
    calls = {}

    class Hist:
        def __init__(self, name):
            self.name = name

        def record(self, day, rows, **kw):
            calls.setdefault(self.name, []).append(rows)

        def recent(self, *a):
            return []

        def load(self):
            return {}

    hists = {k: Hist(k) for k in ("flow", "dark", "oi")}
    monkeypatch.setattr(lw, "_history", lambda: hists["flow"])
    monkeypatch.setattr(lw, "_dark_history", lambda: hists["dark"])
    monkeypatch.setattr(lw, "_oi_hist", lambda: hists["oi"])
    yield tape, engine, calls
    lw._close_snapshot_worker()


def quote(engine, symbol, bid, ask, ns):
    engine._on_ws_quotes([{"symbol": symbol, "bid": bid, "ask": ask, "quote_ts": ns, "bid_size": 5, "ask_size": 5}])


def trade(engine, symbol, price, size, ns, codes=(), tid="1"):
    engine._on_ws_trade({"symbol": symbol, "ns": ns, "time": ns, "price": price, "size": size, "premium": price * size * 100,
                         "multi": bool(codes), "codes": list(codes), "exchange": "C", "trade_id": symbol + tid})


def test_small_spread_leg_is_kept_but_plain_small_trade_is_not(live):
    tape, engine, _ = live
    ns = time.time_ns() - 2_000_000_000
    quote(engine, A, 8.0, 8.2, ns - 200_000_000)
    quote(engine, C, 1.0, 1.2, ns - 200_000_000)
    trade(engine, A, 8.2, 600, ns, [MULTI])
    trade(engine, C, 1.0, 600, ns, [MULTI])
    trade(engine, C, 1.0, 100, ns + 1, (), "plain")
    legs = tape.ocim01_companion_rows(tape.options.all())
    assert [(r["symbol"], r["size"]) for r in legs] == [(C, 600)]  # 大腿不会被当成单独看多
    assert len(tape.options.all()) == 1


def test_worker_path_still_records_daily_history_and_oi_check(live):
    tape, engine, calls = live
    ns = time.time_ns() - 2_000_000_000
    quote(engine, A, 5.0, 5.2, ns - 200_000_000)
    trade(engine, A, 5.2, 3000, ns)
    body = lw._build_state_bytes_via_worker(tape)
    assert body and len(json.loads(body)["options"]) == 1
    assert len(calls["flow"][0]) == 1 and len(calls["oi"][0]) == 1 and "dark" in calls
    assert calls["oi"][0][0]["flow"]["badge"] == "BULL"


def test_late_open_interest_reaches_the_page(live, monkeypatch):
    tape, engine, _ = live
    ns = time.time_ns() - 2_000_000_000
    quote(engine, A, 5.0, 5.2, ns - 200_000_000)
    trade(engine, A, 5.2, 3000, ns)
    assert "12345" not in lw._build_state_bytes_via_worker(tape).decode()
    tape.oi[A] = 12345
    lw._get_snapshot_worker().synced_sweep_at = 0.0  # 相当于过了 5 秒
    assert "12345" in lw._build_state_bytes_via_worker(tape).decode()


@pytest.mark.skipif(os.name == "nt", reason="用 SIGSTOP 模拟卡死")
def test_hung_worker_is_replaced_and_page_keeps_updating(live, monkeypatch):
    tape, engine, _ = live
    monkeypatch.setattr(sw, "BUILD_TIMEOUT_S", 1.0)
    ns = time.time_ns() - 2_000_000_000
    quote(engine, A, 5.0, 5.2, ns - 200_000_000)
    trade(engine, A, 5.2, 3000, ns)
    assert lw._build_state_bytes_via_worker(tape)
    worker = lw._get_snapshot_worker()
    os.kill(worker._proc.pid, signal.SIGSTOP)
    monkeypatch.setattr(lw, "_data_source", None)
    started = time.monotonic()
    body = lw.rebuild_live_state(tape)
    assert time.monotonic() - started < 10 and len(json.loads(body)["options"]) == 1  # 主进程接手
    quote(engine, A, 5.0, 5.2, ns)
    trade(engine, A, 5.2, 2000, ns + 1_000_000, (), "2")
    time.sleep(0.1)
    again = lw._build_state_bytes_via_worker(tape)
    assert again and len(json.loads(again)["options"]) == 2  # 新子进程拿到全部大单，不只新增的


def q(dt, bid, ask):
    return {"T": "q", "S": A, "t": 10_000_000_000 + dt, "bp": bid, "ap": ask}


def t(dt):
    return {"T": "t", "S": A, "t": 10_000_000_000 + dt, "p": 5.2, "s": 3000}


@pytest.mark.parametrize("flush_between", [False, True])
def test_quote_stamped_before_a_late_trade_survives_coalescing(flush_between):
    c = QuoteCoalescer()
    out = []
    c.feed([q(-400_000_000, 4.9, 5.1), q(-50_000_000, 5.0, 5.2), q(2_000_000, 5.1, 5.3), q(3_000_000, 5.2, 5.4)])
    if flush_between:
        out += c.pop_batch(flush_quotes=True)[0]
    c.feed([t(0)])
    out += c.pop_batch(flush_quotes=True)[0]
    i = next(i for i, m in enumerate(out) if m["T"] == "t")
    before = [m for m in out[:i] if m["T"] == "q" and m["t"] <= out[i]["t"]]
    assert max(before, key=lambda m: m["t"])["bp"] == 5.0
    ring = {}
    for m in out:
        if m["T"] == "q":
            nbbo.append_quote_history(ring, A, [m["bp"], m["ap"], m["t"]], 1)
    stamps = [row[0][2] for row in ring[A]]
    assert stamps == sorted(stamps)  # 晚补的旧报价插回原位，不会盖掉新的


def test_reorder_memory_stays_bounded():
    c = QuoteCoalescer()
    for i in range(20_000):
        c.feed([q(i * 1_000_000, 5.0, 5.2)])
    assert len(c.recent[A]) <= 1_502


@pytest.mark.parametrize("flush_between", [False, True])
def test_quote_arriving_last_but_stamped_older_does_not_replace_the_nearest_one(flush_between):
    c = QuoteCoalescer()
    out = []
    c.feed([q(-1_000_000, 5.04, 5.20)])
    if flush_between:
        out += c.pop_batch(flush_quotes=True)[0]
    c.feed([q(-7_000_000, 5.04, 5.30), q(-5_000_000, 4.80, 5.06), t(0)])  # 后到，但离成交更远
    out += c.pop_batch(flush_quotes=True)[0]
    i = next(i for i, m in enumerate(out) if m["T"] == "t")
    before = [m for m in out[:i] if m["T"] == "q"]
    assert max(before, key=lambda m: m["t"])["bp"] == 5.04 and max(m["t"] for m in before) == 10_000_000_000 - 1_000_000


def test_random_order_gives_same_nearest_quote_as_no_coalescing():
    import random
    rnd = random.Random(7)
    for _ in range(400):
        c = QuoteCoalescer()
        sent, out, trades = [], [], {}
        base = 0
        for step in range(60):
            base += rnd.randint(1, 30) * 1_000_000
            if rnd.random() < 0.15:
                ts = base - rnd.randint(0, 40) * 1_000_000 + 1
                key = f"tr{step}"  # 时间可能相同，用编号对，不用时间对
                trades[key] = max((m["t"] for m in sent if m["t"] <= 10_000_000_000 + ts), default=None)
                c.feed([t(ts) | {"i": key}])
            else:
                m = q(base - rnd.randint(0, 40) * 1_000_000, 5.0, 5.2)
                sent.append(m)
                c.feed([m])
            if rnd.random() < 0.2:
                out += c.pop_batch(flush_quotes=True)[0]
        out += c.pop_batch(flush_quotes=True)[0]
        for i, m in enumerate(out):
            if m["T"] == "t":
                got = max((x["t"] for x in out[:i] if x["T"] == "q" and x["t"] <= m["t"]), default=None)
                assert got == trades[m["i"]]


def test_orders_are_built_by_one_thread_at_a_time():
    import threading
    tape = lt.Tape(["SPY"])
    busy, overlap = [], []

    def slow():
        busy.append(1)
        overlap.append(len(busy))
        time.sleep(0.03)
        busy.pop()
    tape._combine_unlocked = slow
    threads = [threading.Thread(target=tape.combine) for _ in range(5)]
    [x.start() for x in threads]
    [x.join() for x in threads]
    assert overlap == [1] * 5
