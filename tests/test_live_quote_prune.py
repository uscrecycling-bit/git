"""报价本超过上限且合约都受保护时，收报价不能每条都清点整本。"""
import time

from quant_lab import live_quote_engine as lqe
from quant_lab import live_tape as lt

NOW = time.time_ns()


def tape(protected: int, loose: int = 0):
    t = lt.Tape(["QQQ"])
    for i in range(protected + loose):
        c = f"SPXW270115{'CP'[i % 2]}{i:05d}000"
        lt.nbbo.append_quote_history(t.quotes, c, [1.0, 1.1, NOW], NOW)
        t.quote_sizes[c] = (1, 1)
        if i < protected:
            t.quote_watch.add(c)
    return t, t.quote_engine


def quote(i):
    return {"symbol": "QQQ270115C00680000", "bid": 5.0, "ask": 5.1, "quote_ts": NOW + i, "bid_size": 1, "ask_size": 1}


def test_full_scan_runs_once_per_interval(monkeypatch):
    t, engine = tape(protected=7000)
    scans = []
    real = engine.allocator.current
    monkeypatch.setattr(engine.allocator, "current", lambda: scans.append(1) or real())
    for i in range(2000):
        engine._on_ws_quote(quote(i))
    assert len(scans) <= 2  # 旧写法是 2000 次
    assert t.lookup_causal_quote("QQQ270115C00680000", NOW + 5000)[2] == NOW + 1999


def test_unprotected_contracts_are_still_dropped(monkeypatch):
    t, engine = tape(protected=100, loose=lqe.QUOTE_RING_MAX_CONTRACTS + 500)
    engine._on_ws_quote(quote(1))
    assert len(t.quotes) == lqe.QUOTE_RING_MAX_CONTRACTS
    assert all(c in t.quotes for c in t.quote_watch)
    # 间隔过后继续清理，不会只清一次
    for i in range(300):
        c = f"SPXW270219C{i:05d}000"
        lt.nbbo.append_quote_history(t.quotes, c, [1.0, 1.1, NOW], NOW)
    engine._on_ws_quote(quote(2))
    assert len(t.quotes) > lqe.QUOTE_RING_MAX_CONTRACTS
    engine._next_prune_at = 0.0
    engine._on_ws_quote(quote(3))
    assert len(t.quotes) == lqe.QUOTE_RING_MAX_CONTRACTS


def msg(i, bid=5.0, sym="QQQ270115C00680000"):
    return {"T": "q", "S": sym, "bp": bid, "ap": (bid or 0) + 0.1, "bs": 1, "as": 1, "t": NOW + i}


def trade(i, sym="QQQ270115C00680000"):
    return {"T": "t", "S": sym, "p": 5.05, "s": 1, "t": NOW + i, "c": "I", "x": "C", "i": i}


def test_batched_quotes_keep_order_with_trades_of_the_same_contract():
    from quant_lab.opra_live_stream import OpraLiveStream
    from quant_lab.quote_slot_allocator import QuoteSlotAllocator
    seen = []
    s = OpraLiveStream(QuoteSlotAllocator(), on_trade=lambda t: seen.append(("t", t["ns"] - NOW)),
                       on_quotes=lambda q: seen.append(("q", [x["quote_ts"] - NOW for x in q])))
    s.handle_messages([msg(1), msg(2), trade(3, "SPY270115C00700000"), trade(4), msg(5), trade(6), msg(7)])
    assert seen == [("t", 3), ("q", [1, 2]), ("t", 4), ("q", [5]), ("t", 6), ("q", [7])]
    assert s.quotes_seen == 4 and s.trades_seen == 3


def test_batch_takes_the_lock_once_and_skips_bad_quotes():
    t, engine = tape(protected=1)
    real, taken = t._quotes_lock, []

    class Lock:
        def __enter__(self):
            taken.append(1)
            return real.__enter__()

        def __exit__(self, *a):
            return real.__exit__(*a)
    t._quotes_lock = Lock()
    engine.stream.handle_messages([msg(i) for i in range(400)] + [msg(500, bid=0.0), msg(501, bid=None) | {"ap": 1.0}, {"T": "q"}])
    assert len(taken) == 1
    t._quotes_lock = real
    # bid=0 是真实盘口；空买价仍丢掉
    assert t.lookup_causal_quote("QQQ270115C00680000", NOW + 1000)[2] == NOW + 500
