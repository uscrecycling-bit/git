"""报价换订以 Alpaca 的回执为准：被拒的那批不能算已订，之后要补回来。"""
from __future__ import annotations

import random
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

import quant_lab.opra_live_stream as ols  # noqa: E402
from quant_lab.quote_slot_allocator import QuoteSlotAllocator  # noqa: E402


def occ(i):
    return f"SPY270115C{500_000 + i * 1000:08d}"


class Server:
    """假的 Alpaca：上限 1000，超了整批拒绝；回执带完整名单，可晚几轮到。"""
    failed = False

    def __init__(self, *, limit=1000, extra=0, delay=0):
        self.real, self.limit, self.extra, self.delay = set(), limit, extra, delay
        self.out, self.rejects, self.peak = [], 0, 0

    def send_binary(self, msg):
        quotes = set(msg.get("quotes") or [])
        if msg["action"] == "unsubscribe":
            self.real -= quotes
        elif len(self.real | quotes) + self.extra > self.limit:
            self.rejects += 1
            self.out.append({"T": "error", "code": 405, "msg": "symbol limit exceeded"})
            return
        else:
            self.real |= quotes
        self.peak = max(self.peak, len(self.real))
        self.out.append({"T": "subscription", "trades": ["*"], "quotes": sorted(self.real)})

    def take(self):
        n = max(0, len(self.out) - self.delay)
        got, self.out = self.out[:n], self.out[n:]
        return got


@pytest.fixture
def clock(monkeypatch):
    now = [time.time()]
    monkeypatch.setattr(ols.time, "time", lambda: now[0])
    return now


def stream(server, budget=980):
    alloc = QuoteSlotAllocator(budget=budget, rotate_s=0)
    s = ols.OpraLiveStream(alloc, pack=lambda x: x)
    s._ws, s.connected = server, True
    return s, alloc


def run(server, clock, rounds=400, settle=40, seed=1):
    rng = random.Random(seed)
    s, alloc = stream(server)
    base = time.time_ns()
    for k in range(rounds + settle):
        clock[0] += 0.5
        if k < rounds:
            for _ in range(6):
                alloc.note_trade(occ(rng.randrange(7500)), premium=3e5, trade_ns=base + k * 10**9, big=True)
        s.sync_quotes()
        s.handle_messages(server.take())
    server.delay = 0
    s.handle_messages(server.take())
    return s, set(alloc.current())


def test_normal_rotation_is_never_rejected(clock):
    server = Server()
    s, want = run(server, clock)
    assert server.rejects == 0 and server.peak <= 980
    assert want <= server.real and s._subs == server.real


def test_late_receipts_do_not_overshoot(clock):
    server = Server(delay=5)
    s, want = run(server, clock)
    assert server.rejects == 0 and len(want & server.real) >= 0.98 * len(want)


def test_rejected_batch_is_retried_not_counted(clock):
    """别处占了 60 个名额：对方只给 940。被拒后要自己少订一点，并把名单对齐。"""
    server = Server(extra=60)
    s, want = run(server, clock)
    assert 0 < server.rejects < 20  # 不连环重发
    assert s._subs == server.real and len(server.real) >= 900
    stats = s.quote_subscription_stats()
    assert stats["quotes_confirmed"] == len(server.real) and stats["quote_sub_rejects"] == server.rejects


def test_lost_batches_come_back(clock):
    """对方那边丢了一批（和我们记的不一样）：下一张回执一到就补上。"""
    server = Server()
    s, _want = run(server, clock)
    server.real -= set(sorted(server.real)[:300])
    s.allocator.note_trade(occ(9001), premium=9e6, trade_ns=time.time_ns(), big=True)
    for _ in range(30):
        clock[0] += 0.5
        s.sync_quotes()
        s.handle_messages(server.take())
    assert set(s.allocator.current()) <= server.real


def test_slow_client_warning_is_not_a_rejection(clock):
    server = Server()
    s, _want = run(server, clock, rounds=5)
    before = set(s._subs)
    s.handle_messages([{"T": "error", "code": 407, "msg": "slow client"}])
    assert s._subs == before and s.sub_rejects == 0 and s._cap is None and s.last_error == "slow client"


def test_reconnect_starts_clean(clock):
    s, _want = run(Server(extra=60), clock)
    s._reset_subs()
    assert s._subs == set() and s._cap is None and s._acked is False and s._inflight == []


def test_silent_server_does_not_block(clock):
    """一直没有回执：退回旧做法，不能卡住不订。"""
    server = Server(delay=10**9)
    s, alloc = stream(server, budget=50)
    alloc.seed([occ(i) for i in range(80)])
    alloc.maybe_rotate(force=True)
    s.sync_quotes()
    assert len(server.real) == 50
