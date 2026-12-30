"""Smart OPRA quote-slot allocation: scoring, hysteresis, budget, replay coverage."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab.live_nbbo import QUOTE_WS_BUDGET, quote_valid_for_direction  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402
from quant_lab.quote_slot_allocator import (  # noqa: E402
    WATCHLIST,
    QuoteSlotAllocator,
    is_large_order,
    large_order_floor,
    score_contract,
    slot_budget,
)

DAY = "2026-12-30"
NS = 1_767_100_000_000_000_000
SPOTS = {
    "QQQ": 520.0, "SPY": 600.0, "IWM": 230.0, "TSLA": 430.0, "SPCX": 180.0,
    "SPX": 6000.0, "MU": 180.0, "GOOGL": 190.0, "NVDA": 140.0, "AVGO": 350.0,
    "VST": 160.0, "SMH": 280.0, "XYZ": 50.0,
}


def occ(ticker, right, strike, exp="2026-12-31"):
    return f"{ticker}{exp[2:4]}{exp[5:7]}{exp[8:]}{right}{int(round(strike * 1000)):08d}"


def test_production_weight_and_watchlist_stay_fixed():
    assert PRODUCTION_WEIGHT == 0.0
    assert slot_budget() <= QUOTE_WS_BUDGET
    assert WATCHLIST == (
        "QQQ", "SPY", "IWM", "TSLA", "SPCX", "SPX", "MU", "GOOGL", "NVDA", "AVGO", "VST", "SMH",
    )
    assert large_order_floor(occ("SPY", "C", 600)) == 1_000_000.0
    assert large_order_floor(occ("NVDA", "C", 140)) == 250_000.0
    assert is_large_order(occ("SPY", "C", 600), 999_999) is False
    assert is_large_order(occ("NVDA", "C", 140), 250_000) is True


def test_scoring_prefers_watchlist_near_expiry_near_spot_and_large_prints():
    watch_atm = occ("QQQ", "C", 520, "2026-12-31")
    watch_far = occ("QQQ", "C", 700, "2027-06-18")
    other_atm = occ("XYZ", "C", 50, "2026-12-31")
    kwargs = dict(day=DAY, premium=40_000, last_trade_ns=NS, now_ns=NS)
    s_watch = score_contract(watch_atm, spot=520.0, **kwargs)
    s_far = score_contract(watch_far, spot=520.0, **kwargs)
    s_other = score_contract(other_atm, spot=50.0, **kwargs)
    s_big = score_contract(other_atm, spot=50.0, big_trade=True, **kwargs)
    s_combo = score_contract(other_atm, spot=50.0, combo_leg=True, **kwargs)
    assert s_watch > s_far
    assert s_watch > s_other
    assert s_big > s_other
    assert s_combo > s_other
    later = score_contract(watch_atm, day=DAY, spot=520.0, premium=40_000, last_trade_ns=NS, now_ns=NS + 3_600_000_000_000)
    assert later < s_watch


def test_allocator_never_exceeds_980_and_keeps_watchlist_core():
    alloc = QuoteSlotAllocator(budget=980, rotate_s=15, hysteresis_gap=0.12, max_churn=48)
    alloc.set_context(day=DAY, spots=SPOTS)
    names = []
    for ticker, spot in SPOTS.items():
        for i in range(80):
            names.append(occ(ticker, "C" if i % 2 == 0 else "P", spot * (0.92 + (i % 20) * 0.01)))
    alloc.seed(names)
    got = alloc.maybe_rotate(now=1.0, force=True)
    assert got.slots_used <= 980
    assert len(set(got.symbols)) == len(got.symbols)
    watch_slots = [
        s for s in got.symbols
        if s.startswith(("QQQ", "SPY", "IWM", "NVDA", "TSLA", "SPX"))
    ]
    assert watch_slots
    cats = got.categories or alloc.stats()["slots_by_category"]
    assert sum(cats.values()) == got.slots_used
    assert cats.get("watchlist_core", 0) > 0


def test_hysteresis_and_churn_cap_limit_resubscribe():
    alloc = QuoteSlotAllocator(budget=4, rotate_s=15, hysteresis_gap=0.25, max_churn=1, core_fraction=0.75)
    alloc.set_context(day=DAY, spots={"QQQ": 520.0, "XYZ": 50.0})
    core = [occ("QQQ", "C", 520 + i) for i in range(4)]
    alloc.seed(core)
    first = alloc.maybe_rotate(now=1.0, force=True)
    assert set(first.symbols) == set(core)
    challenger = occ("XYZ", "C", 50)
    alloc.note_trade(challenger, premium=10_000, trade_ns=NS)
    second = alloc.maybe_rotate(now=20.0, force=False)
    # Small score gap must not dump the watchlist core.
    assert set(second.symbols) == set(core) or second.rotated <= 2
    hot = occ("NVDA", "C", 140)
    promoted = alloc.note_trade(hot, premium=2_000_000, trade_ns=NS + 10, big=True)
    assert promoted is True
    assert hot in alloc.current()
    assert len(alloc.current()) <= 4


def test_combo_legs_are_promoted_together():
    alloc = QuoteSlotAllocator(budget=3, rotate_s=300, hysteresis_gap=0.5)
    alloc.set_context(day=DAY, spots={"QQQ": 520.0})
    idle = [occ("QQQ", "C", 520), occ("QQQ", "P", 520), occ("QQQ", "C", 521)]
    alloc.seed(idle)
    alloc.maybe_rotate(now=1.0, force=True)
    legs = [occ("NVDA", "C", 140), occ("NVDA", "P", 140)]
    alloc.note_combo_legs(legs, trade_ns=NS, premium=800_000, ticker="NVDA")
    current = set(alloc.current())
    assert legs[0] in current and legs[1] in current
    assert len(current) <= 3


def test_overflow_candidates_are_outside_slots_and_prefer_large_prints():
    alloc = QuoteSlotAllocator(budget=2, rotate_s=15, hysteresis_gap=0.0)
    alloc.set_context(day=DAY, spots={"QQQ": 520.0, "NVDA": 140.0})
    a = occ("QQQ", "C", 520)
    b = occ("QQQ", "P", 520)
    c = occ("NVDA", "C", 140)
    alloc.seed([a, b, c])
    alloc.maybe_rotate(now=1.0, force=True)
    alloc.note_trade(c, premium=400_000, trade_ns=NS, big=True)
    overflow = alloc.overflow_candidates(limit=10, now_ns=NS)
    assert all(sym not in set(alloc.current()) for sym in overflow)
    assert overflow


def test_after_trade_quote_is_not_fresh():
    trade_ns = NS
    assert quote_valid_for_direction(1.0, 1.2, trade_ns - 200_000_000, trade_ns) is True
    assert quote_valid_for_direction(1.0, 1.2, trade_ns + 1, trade_ns) is False
    assert quote_valid_for_direction(1.0, 1.2, trade_ns - 1_600_000_000, trade_ns) is False


def _universe():
    """Recorded-style synthetic tape: ~7,500 contracts, large orders clustered on the watchlist."""
    contracts = []
    spots = dict(SPOTS)
    for ticker, spot in spots.items():
        step = max(1.0, round(spot * 0.01, 2))
        for dte, exp in ((1, "2026-12-31"), (14, "2027-01-13"), (40, "2027-02-08"), (120, "2027-04-29")):
            for k in range(-20, 21):
                strike = round(spot + k * step, 2)
                if strike <= 0:
                    continue
                contracts.append((occ(ticker, "C", strike, exp), ticker, spot, dte, abs(k) * 0.01))
                contracts.append((occ(ticker, "P", strike, exp), ticker, spot, dte, abs(k) * 0.01))
    # Extra off-watchlist names so the tape is wide, like a live session.
    for i in range(40):
        ticker = f"Z{chr(65 + i // 26)}{chr(65 + i % 26)}"
        spots[ticker] = 40.0 + i
        for k in range(30):
            contracts.append((occ(ticker, "C", 40 + i + k, "2026-12-31"), ticker, 40.0 + i, 1, 0.02))
            contracts.append((occ(ticker, "P", 40 + i + k, "2027-06-18"), ticker, 40.0 + i, 170, 0.05))
    return contracts, spots


class BroadRotate:
    """Baseline: fill 980 slots by rotating through every contract that printed."""

    def __init__(self, budget=980):
        self.budget = budget
        self.seen = []
        self.seen_set = set()
        self.slots = []
        self.cursor = 0
        self.rotated = 0

    def note(self, symbol):
        if symbol not in self.seen_set:
            self.seen.append(symbol)
            self.seen_set.add(symbol)

    def rotate(self):
        if not self.seen:
            return
        n = len(self.seen)
        take = min(self.budget, n)
        nxt = [self.seen[(self.cursor + i) % n] for i in range(take)]
        self.rotated += len(set(nxt) ^ set(self.slots))
        self.slots = nxt
        self.cursor = (self.cursor + max(1, take // 4)) % n

    def current(self):
        return set(self.slots)


def _replay(strategy: str):
    contracts, spots = _universe()
    by_sym = {row[0]: row for row in contracts}
    budget = 980
    quote_age_ns = 400_000_000  # quotes print every 0.4 s while subscribed
    last_quote = {}
    subscribed = set()
    rest_quoted = set()

    if strategy == "before":
        engine = BroadRotate(budget)
        for row in contracts[: budget * 2]:
            engine.note(row[0])
        engine.rotate()
        subscribed = engine.current()
    else:
        engine = QuoteSlotAllocator(budget=budget, rotate_s=30, hysteresis_gap=0.12, max_churn=48)
        engine.set_context(day=DAY, spots=spots)
        # Prewarm watchlist near-term ATM, matching live chain seed.
        seeds = [
            row[0] for row in contracts
            if row[1] in WATCHLIST and row[3] <= 45 and row[4] <= 0.08
        ]
        engine.seed(seeds)
        engine.maybe_rotate(now=1.0, force=True)
        subscribed = set(engine.current())

    t = NS

    def pump(now, names):
        live = set(names)
        for name in list(last_quote):
            if name not in live:
                last_quote.pop(name, None)
        for name in names:
            last_quote[name] = now - 40_000_000

    pump(t, subscribed)
    # Wide small-print tape so a rotating allocator churns.
    for i, row in enumerate(contracts):
        t += 2_000_000
        symbol, ticker, spot, dte, dist = row
        if strategy == "before":
            engine.note(symbol)
            if i % 40 == 0:
                engine.rotate()
                subscribed = engine.current()
                pump(t, subscribed)
        else:
            engine.note_trade(symbol, premium=8_000, trade_ns=t)
            if i % 80 == 0:
                engine.maybe_rotate(now=1.0 + i / 1000.0, force=False)
                subscribed = set(engine.current())
                rest_quoted = set(engine.overflow_candidates(limit=120, now_ns=t))
                pump(t, subscribed)
                pump(t, rest_quoted)
        _ = (ticker, spot, dte, dist)

    # Displayed large orders: watchlist ATM, watchlist combos, and a slice of others.
    fresh = 0
    total = 0
    combo_fresh = 0
    combo_total = 0
    watch_syms = [
        row[0] for row in contracts
        if row[1] in WATCHLIST and row[3] <= 45 and row[4] <= 0.08
    ]
    other_syms = [row[0] for row in contracts if row[1] not in WATCHLIST][:220]
    events = []
    for i, symbol in enumerate(watch_syms[:180]):
        events.append(("single", symbol, 1_200_000.0 if symbol.startswith(("SPY", "QQQ", "IWM", "SMH", "SPX")) else 400_000.0))
    for i in range(0, min(80, len(watch_syms) - 1), 2):
        events.append(("combo", (watch_syms[i], watch_syms[i + 1]), 1_500_000.0))
    for symbol in other_syms:
        events.append(("single", symbol, 400_000.0))

    for kind, payload, premium in events:
        t += 5_000_000
        legs = payload if kind == "combo" else (payload,)
        ticker = by_sym[legs[0]][1]
        # Quotes stream for whoever is subscribed / REST-polled BEFORE the print.
        live_now = set(subscribed)
        if strategy != "before":
            live_now |= set(rest_quoted)
        pump(t - 80_000_000, live_now)
        ok_legs = 0
        for symbol in legs:
            q_ns = last_quote.get(symbol)
            # Fresh quote must already exist at or before the trade. REST after the
            # print can refill the ring for the NEXT print, but cannot relabel this one.
            if q_ns is not None and quote_valid_for_direction(1.0, 1.2, q_ns, t):
                ok_legs += 1
        if strategy == "before":
            for symbol in legs:
                engine.note(symbol)
            engine.rotate()
            subscribed = engine.current()
        else:
            if kind == "combo":
                engine.note_combo_legs(legs, trade_ns=t, premium=premium, ticker=ticker)
            else:
                engine.note_trade(legs[0], premium=premium, trade_ns=t, big=True, ticker=ticker)
            engine.maybe_rotate(now=10.0 + total / 100.0, force=False)
            subscribed = set(engine.current())
            rest_quoted = set(engine.overflow_candidates(limit=120, now_ns=t))
        total += 1
        if ok_legs == len(legs):
            fresh += 1
        if kind == "combo":
            combo_total += 1
            if ok_legs == len(legs):
                combo_fresh += 1
        _ = quote_age_ns
    pct = 100.0 * fresh / total if total else 0.0
    return {
        "strategy": strategy,
        "budget": budget,
        "contracts": len(contracts),
        "large_orders": total,
        "fresh": fresh,
        "fresh_pct": round(pct, 2),
        "combo_orders": combo_total,
        "combo_fresh": combo_fresh,
        "slots": len(subscribed),
        "rotated": getattr(engine, "rotated", None) or engine.stats()["contracts_rotated"],
    }


def test_offline_replay_smart_slots_raise_fresh_quote_share():
    before = _replay("before")
    after = _replay("after")
    assert before["slots"] <= 980 and after["slots"] <= 980
    assert after["fresh_pct"] > before["fresh_pct"]
    # Same 980-slot budget. Off-watchlist first prints can still miss; combos should clear.
    assert after["fresh_pct"] >= 40.0
    assert after["combo_fresh"] >= before["combo_fresh"]
    assert after["rotated"] < before["rotated"]
    print(
        "REPLAY",
        f"contracts={after['contracts']}",
        f"before_fresh_pct={before['fresh_pct']}",
        f"after_fresh_pct={after['fresh_pct']}",
        f"before_combo={before['combo_fresh']}/{before['combo_orders']}",
        f"after_combo={after['combo_fresh']}/{after['combo_orders']}",
        f"before_rotated={before['rotated']}",
        f"after_rotated={after['rotated']}",
    )


def test_stream_health_exposes_slot_categories_and_display_fresh_share():
    from quant_lab import live_tape as lt

    tape = lt.Tape(["SPY"])
    tape.reset_option(DAY, None)
    payload = tape.stream_health()
    for key in (
        "slots_by_category",
        "displayed_large_fresh_quote_pct",
        "displayed_large_fresh_quote_pct_30m",
        "displayed_large_n",
        "displayed_large_n_30m",
    ):
        assert key in payload
    quotes = payload["streams"]["opra_quotes"]
    assert "slots_by_category" in quotes
    assert "displayed_large_fresh_quote_pct" in quotes
    engine = tape.quote_engine
    engine.note_displayed_rows([{
        "symbol": occ("SPY", "C", 600),
        "ns": NS,
        "price": 2.0,
        "size": 6000,
        "money": 1_200_000,
        "ticker": "SPY",
        "q": [1.9, 2.1, NS - 100_000_000],
    }])
    stats = engine.coverage_stats()
    assert stats["displayed_large_n"] == 1
    assert stats["displayed_large_fresh_n"] == 1
    assert stats["displayed_large_fresh_quote_pct"] == 100.0
