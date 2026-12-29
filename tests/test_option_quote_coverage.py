"""Dynamic quote slots, REST backfill labeling, and unknown direction. Mocks only."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab.live_nbbo import QUOTE_WS_BUDGET  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402
from quant_lab.opra_live_stream import OpraLiveStream  # noqa: E402
from quant_lab.option_quote_backfill import (  # noqa: E402
    SOURCE_ALPACA_LATEST,
    SOURCE_MASSIVE,
    AlpacaLatestQuoteProvider,
    MassiveQuoteProvider,
    QuoteBackfillService,
    RateLimiter,
    backfill_premium_floor,
    parse_massive_quote,
    usable_for_direction,
)
from quant_lab.quote_slot_allocator import (  # noqa: E402
    QuoteSlotAllocator,
    score_contract,
    slot_budget,
)
import option_quote_recompute as recompute  # noqa: E402

DAY = "2026-12-28"
NS = 1_767_000_000_000_000_000


def occ(ticker, right, strike, exp="2026-12-29"):
    return f"{ticker}{exp[2:4]}{exp[5:7]}{exp[8:]}{right}{int(round(strike * 1000)):08d}"


def test_production_weight_and_slot_budget_stay_capped():
    assert PRODUCTION_WEIGHT == 0.0
    assert QUOTE_WS_BUDGET == 1000
    assert slot_budget() <= 1000
    alloc = QuoteSlotAllocator(budget=5000)
    assert alloc.budget == 1000


def test_allocator_never_exceeds_budget():
    alloc = QuoteSlotAllocator(budget=5, rotate_s=15, hysteresis_gap=0.0)
    alloc.set_context(day=DAY, spots={"QQQ": 500.0, "NVDA": 140.0})
    for i in range(20):
        alloc.note_trade(occ("QQQ", "C", 500 + i), premium=10_000, trade_ns=NS + i)
    got = alloc.maybe_rotate(now=1.0, force=True)
    assert got.slots_used <= 5
    assert len(got.symbols) <= 5
    assert len(set(got.symbols)) == len(got.symbols)


def test_scoring_prefers_atm_near_expiry_over_far_leaps():
    near = occ("SPY", "C", 600, "2026-12-29")
    far = occ("SPY", "C", 800, "2027-06-18")
    near_score = score_contract(near, day=DAY, spot=600.0, premium=50_000, last_trade_ns=NS, now_ns=NS)
    far_score = score_contract(far, day=DAY, spot=600.0, premium=50_000, last_trade_ns=NS, now_ns=NS)
    assert near_score > far_score
    alloc = QuoteSlotAllocator(budget=1, rotate_s=15, hysteresis_gap=0.0)
    alloc.set_context(day=DAY, spots={"SPY": 600.0})
    alloc.seed([near, far])
    alloc.note_trade(near, premium=50_000, trade_ns=NS)
    alloc.note_trade(far, premium=50_000, trade_ns=NS)
    chosen = alloc.maybe_rotate(now=2.0, force=True)
    assert chosen.symbols == [near]


def test_big_trade_promotes_immediately():
    alloc = QuoteSlotAllocator(budget=2, rotate_s=300, hysteresis_gap=0.5)
    alloc.set_context(day=DAY, spots={"QQQ": 500.0, "NVDA": 140.0})
    idle = [occ("QQQ", "C", 500), occ("QQQ", "P", 500)]
    alloc.seed(idle)
    alloc.maybe_rotate(now=1.0, force=True)
    assert set(alloc.current()) == set(idle)
    hot = occ("NVDA", "C", 140)
    promoted = alloc.note_trade(hot, premium=2_000_000, trade_ns=NS + 10, big=True)
    assert promoted is True
    assert hot in alloc.current()
    assert len(alloc.current()) <= 2


def test_hysteresis_avoids_churn_on_small_score_gaps():
    alloc = QuoteSlotAllocator(budget=1, rotate_s=15, hysteresis_gap=0.25)
    alloc.set_context(day=DAY, spots={"QQQ": 500.0})
    a = occ("QQQ", "C", 500)
    b = occ("QQQ", "C", 501)
    alloc.note_trade(a, premium=100_000, trade_ns=NS)
    first = alloc.maybe_rotate(now=1.0, force=True)
    assert first.symbols == [a]
    alloc.note_trade(b, premium=101_000, trade_ns=NS + 1)
    second = alloc.maybe_rotate(now=20.0, force=True)
    assert second.symbols == [a]
    assert second.rotated == 0 or b not in second.symbols


def test_ws_quote_star_is_never_requested_and_diff_respects_cap():
    alloc = QuoteSlotAllocator(budget=3, rotate_s=15, hysteresis_gap=0.0)
    sent = []

    class FakeWS:
        def send_binary(self, payload):
            sent.append(payload)

        def close(self):
            return None

    stream = OpraLiveStream(alloc, pack=lambda payload: payload, unpack=lambda raw: raw)
    stream._ws = FakeWS()
    stream.connected = True
    names = [occ("QQQ", "C", 500 + i) for i in range(6)]
    alloc.seed(names)
    alloc.maybe_rotate(now=1.0, force=True)
    stream._last_sub_at = 0
    stream.sync_quotes()
    quote_subs = [msg for msg in sent if isinstance(msg, dict) and "quotes" in msg]
    assert quote_subs
    assert all("*" not in (msg.get("quotes") or []) for msg in quote_subs)
    assert len(stream._subs) <= 3


def test_massive_parse_uses_quote_at_or_before_trade():
    trade_ns = NS
    payload = {
        "results": [
            {"bid_price": 1.1, "ask_price": 1.3, "sip_timestamp": NS - 50_000_000, "bid_size": 2, "ask_size": 3},
        ]
    }
    got = parse_massive_quote(payload, trade_ns)
    assert got["bid"] == 1.1 and got["ask"] == 1.3
    future = parse_massive_quote(
        {"results": [{"bid_price": 1.1, "ask_price": 1.3, "sip_timestamp": NS + 10}]},
        trade_ns,
    )
    assert future is None


def test_backfill_labels_source_and_lag_and_prefers_massive():
    calls = []

    def massive_get(url, params=None, headers=None, timeout=4.0):
        calls.append(("massive", url, dict(params or {}), dict(headers or {})))
        assert "Authorization" in (headers or {})
        assert "secret-massive" not in url
        return {"results": [{"bid_price": 2.0, "ask_price": 2.2, "sip_timestamp": NS - 80_000_000}]}

    def alpaca_get(url, params=None, headers=None, timeout=4.0):
        calls.append(("alpaca", url, dict(params or {}), dict(headers or {})))
        raise AssertionError("Alpaca latest must not run when Massive returns a quote")

    svc = QuoteBackfillService(
        massive=MassiveQuoteProvider(key="secret-massive", http_get=massive_get),
        alpaca=AlpacaLatestQuoteProvider(http_get=alpaca_get, headers={"APCA-API-KEY-ID": "x"}),
        limiter=RateLimiter(max_per_min=1000),
    )
    symbol = occ("NVDA", "C", 140)
    assert svc.enqueue({"symbol": symbol, "ns": NS, "price": 2.1, "size": 20, "premium": 4200})
    got = svc.process_one()
    assert got["quote_source"] == SOURCE_MASSIVE
    assert got["quote_lag_ms"] == -80
    assert got["usable"] is True
    assert calls and calls[0][0] == "massive"


def test_alpaca_latest_covers_every_trade_not_only_large(monkeypatch):
    monkeypatch.delenv("MASSIVE_API_KEY", raising=False)
    monkeypatch.delenv("OPTION_BACKFILL_ALPACA_LARGE_ONLY", raising=False)
    symbol = occ("NVDA", "C", 140)
    assert backfill_premium_floor(symbol, massive=False) == 0.0

    calls = []

    def alpaca_get(url, params=None, headers=None, timeout=4.0):
        calls.append(params)
        return {"quotes": {symbol: {"bp": 1.0, "ap": 1.2, "t": NS + 200_000_000, "bs": 1, "as": 1}}}

    svc = QuoteBackfillService(
        massive=MassiveQuoteProvider(key="", http_get=lambda *a, **k: None),
        alpaca=AlpacaLatestQuoteProvider(http_get=alpaca_get, headers={"k": "v"}),
        limiter=RateLimiter(max_per_min=1000),
    )
    assert svc.enqueue({"symbol": symbol, "ns": NS, "price": 1.1, "size": 10, "premium": 1_100}) is True
    got = svc.process_batch()
    assert got and got[0]["quote_source"] == SOURCE_ALPACA_LATEST
    assert got[0]["quote_lag_ms"] == 200
    assert calls and "," not in str(calls[0].get("symbols"))


def test_rate_limiter_blocks_above_cap():
    clock = {"t": 0.0}
    limiter = RateLimiter(max_per_min=3, clock=lambda: clock["t"])
    assert limiter.allow() and limiter.allow() and limiter.allow()
    assert limiter.allow() is False
    clock["t"] = 61.0
    assert limiter.allow() is True


def test_direction_stays_unknown_when_no_quote_or_lag_too_large():
    from quant_lab import live_tape as lt

    tape = lt.Tape(["NVDA"])
    tape.reset_option(DAY, None)
    symbol = occ("NVDA", "C", 140)
    row = {
        "ns": NS, "time": "10:00:00", "ticker": "NVDA", "right": "C", "strike": 140.0,
        "exp": "2026-12-29", "price": 2.1, "size": 2000, "money": 420_000, "multi": False,
        "symbol": symbol, "side": "unk", "q": [None, None, None], "deep": False, "codes": "",
        "how": "", "ultra": 0, "exchange": "", "trade_id": "t1",
    }
    tape.judge(row)
    assert row["side"] == "unk"
    key = lt.nbbo.trade_key(symbol, NS, 2.1, 2000)
    tape.rest_fallback_quotes[key] = {
        "bid": 2.0, "ask": 2.2, "quote_ts": NS - 5_000_000_000,
        "quote_source": SOURCE_MASSIVE, "quote_lag_ms": 5000,
    }
    tape.judge(row)
    assert row["side"] == "unk"
    assert usable_for_direction(NS, NS - 5_000_000_000) is False
    tape.rest_fallback_quotes[key] = {
        "bid": 2.0, "ask": 2.2, "quote_ts": NS - 80_000_000,
        "quote_source": SOURCE_MASSIVE, "quote_lag_ms": 80,
    }
    tape.judge(row)
    assert row["q"][0] == 2.0 and row["q"][1] == 2.2
    assert row.get("quote_source") in {SOURCE_MASSIVE, "rest", "massive_rest"}


def test_offline_recompute_writes_sidecar_without_mutating_raw(tmp_path):
    day = DAY
    ocim = tmp_path / "ocim01"
    ocim.mkdir()
    raw = ocim / f"{day}.jsonl"
    symbol = occ("QQQ", "C", 500)
    rec = {
        "symbol": symbol, "execution_ts": NS, "price": 1.25, "size": 100,
        "bid": None, "ask": None, "quote_ts": None, "event_key": "k1",
    }
    raw.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    before = raw.read_text(encoding="utf-8")

    def massive_get(url, params=None, headers=None, timeout=4.0):
        return {"results": [{"bid_price": 1.2, "ask_price": 1.3, "sip_timestamp": NS - 40_000_000}]}

    out = tmp_path / "nbbo_recompute"
    got = recompute.recompute_day(
        day,
        ocim_dir=ocim,
        out_dir=out,
        provider=MassiveQuoteProvider(key="k", http_get=massive_get),
        limiter=RateLimiter(max_per_min=1000),
    )
    assert got["ok"] is True and got["filled"] == 1
    assert raw.read_text(encoding="utf-8") == before
    sidecar = (out / f"{day}.jsonl").read_text(encoding="utf-8").strip().splitlines()
    row = json.loads(sidecar[0])
    assert row["quote_source"] == "rest"
    assert row["quote_lag_ms"] == -40
    assert row["usable"] is True
    dumped = json.dumps(got)
    assert "secret" not in dumped
    assert "MASSIVE_API_KEY" not in dumped


def test_stream_health_exposes_coverage_fields():
    from quant_lab import live_tape as lt

    tape = lt.Tape(["SPY"])
    tape.reset_option(DAY, None)
    payload = tape.stream_health()
    assert payload["production_weight"] == 0.0
    for key in (
        "slots_used", "contracts_rotated", "live_quote_coverage_pct",
        "backfill_coverage_pct", "backfill_queue", "backfill_errors",
        "option_quote_coverage", "coverage_total_pct", "coverage_by_source",
    ):
        assert key in payload
    quotes = payload["streams"]["opra_quotes"]
    assert "budget" in quotes and "subscribed" in quotes
    assert "option_quote_coverage" in quotes


def test_pending_buffer_timeout_writes_none_and_unknown_side():
    from quant_lab import live_tape as lt
    from quant_lab.live_quote_engine import LiveQuoteEngine

    tape = lt.Tape(["NVDA"])
    tape.reset_option(DAY, None)
    engine = LiveQuoteEngine(tape)
    engine.started = True
    tape.quote_engine = engine
    symbol = occ("NVDA", "C", 140, "2026-12-29")
    engine.hold_pending(
        {"symbol": symbol, "price": 2.1, "size": 2000, "premium": 420_000, "codes": "", "time": NS},
        ns=NS, premium=420_000, received_at=NS,
    )
    assert engine._pending
    engine._pending[next(iter(engine._pending))]["held_at"] = time.time() - 2
    assert engine.flush_pending() == 1
    assert not engine._pending
    rows = list(tape.ocim01.values()) if hasattr(tape.ocim01, "values") else []
    if not rows and hasattr(tape.ocim01, "large_records"):
        rows = list(tape.ocim01.large_records())
    assert rows
    rec = rows[-1]
    assert rec.get("quote_source") == "none"
    assert rec.get("bid") is None and rec.get("ask") is None
    assert rec.get("side") == "unk"
    assert "mid" not in rec and "spread" not in rec and "quote_after_trade" not in rec


def test_pending_fail_open_when_lookup_misses():
    from quant_lab import live_tape as lt
    from quant_lab.live_quote_engine import LiveQuoteEngine

    tape = lt.Tape(["QQQ"])
    tape.reset_option(DAY, None)
    engine = LiveQuoteEngine(tape)
    engine.started = True
    tape.quote_engine = engine
    engine.backfill.alpaca = AlpacaLatestQuoteProvider(http_get=lambda *a, **k: {"quotes": {}}, headers={"k": "v"})
    engine.backfill.massive = MassiveQuoteProvider(key="", http_get=lambda *a, **k: None)
    symbol = occ("QQQ", "C", 500)
    engine.hold_pending(
        {"symbol": symbol, "price": 1.25, "size": 2000, "premium": 250_000, "codes": "", "time": NS},
        ns=NS, premium=250_000, received_at=NS,
    )
    engine.backfill.process_batch()
    assert not engine._pending
    rows = list(tape.ocim01.values()) if hasattr(tape.ocim01, "values") else list(tape.ocim01.large_records())
    rec = rows[-1]
    assert rec["quote_source"] == "none"
    assert rec["side"] == "unk"
    assert rec.get("quote_lag_ms") is None
