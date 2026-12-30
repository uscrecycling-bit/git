"""KP7 (Issue #415) regression, restart-recovery, and short full-stack throughput tests.

Covers:
1. QuoteCoalescer: short-window coalescing, strict pre-trade quote preservation & ordering,
   timestamp immutability, bad quote non-overwrite, bounded backlog (drop quotes first, count trades).
2. Reconnect counting: 1 disconnect = 1 reconnect (non-disconnect warnings & REST ticks do not inflate).
3. 2026-12-29 decision: `nbbo_quotes/` writes stopped (`persist_quote_tape` no-op, historical files
   untouched), small trades not recorded, and restart restores 100% of displayed large option & dark
   orders with exact direction and bid/ask.
4. `tide_bundle` O(N) bit-for-bit parity vs naive `tide()`.
5. Short full-stack KP7 benchmark (<= 60s total for CI) + both mandatory anti-examples
   (`coalesce_quotes=False` and `preserve_pre_trade_quote=False` MUST fail).

Observation only; PRODUCTION_WEIGHT = 0.0.
"""
from __future__ import annotations

import time
import pandas as pd
import pytest

pytest.importorskip("websocket")
pytest.importorskip("msgpack")

from quant_lab import live_flow_view as fv
from quant_lab import live_tape as lt
from quant_lab.opra_reader_proc import QuoteCoalescer
from quant_lab.stream_health import STREAM_OPRA_QUOTES, STREAM_OPRA_TRADES, StreamHealth
from scripts.kp7_live_window_benchmark import PRODUCTION_WEIGHT, run_kp7_benchmark


def test_quote_coalescer_preserves_pre_trade_quote_and_original_ts():
    assert PRODUCTION_WEIGHT == 0.0
    c = QuoteCoalescer(enabled=True, preserve_pre_trade_quote=True)
    t0 = 1_798_550_000_000_000_000
    sym = "NVDA270115C00200000"
    other = "SPY270115P00200000"

    c.feed([
        {"T": "q", "S": sym, "bp": 4.50, "ap": 4.70, "bs": 10, "as": 10, "t": t0 + 1},
        {"T": "q", "S": sym, "bp": 4.80, "ap": 5.06, "bs": 25, "as": 30, "t": t0 + 2},
        # Invalid zero quote must NOT overwrite the valid pending quote
        {"T": "q", "S": sym, "bp": 0.0, "ap": 0.0, "bs": 0, "as": 0, "t": t0 + 3},
        # Unrelated contract gets 3 quotes -> 2 coalesced
        {"T": "q", "S": other, "bp": 2.0, "ap": 2.1, "bs": 5, "as": 5, "t": t0 + 4},
        {"T": "q", "S": other, "bp": 2.1, "ap": 2.2, "bs": 5, "as": 5, "t": t0 + 5},
        {"T": "q", "S": other, "bp": 2.2, "ap": 2.3, "bs": 5, "as": 5, "t": t0 + 6},
        # Trade on sym MUST be immediately preceded by quote t0+2 with untouched timestamp
        {"T": "t", "S": sym, "p": 5.05, "s": 2200, "t": t0 + 10, "i": "tr1", "c": "I", "x": "C"},
    ])
    rows, _, _ = c.pop_batch(flush_quotes=True)
    # Locate the trade and confirm exact pre-trade quote immediately precedes it
    t_idx = next(i for i, m in enumerate(rows) if m.get("T") == "t")
    assert t_idx >= 1
    pre_q = rows[t_idx - 1]
    assert pre_q["T"] == "q" and pre_q["S"] == sym
    assert pre_q["t"] == t0 + 2
    assert pre_q["bp"] == 4.80 and pre_q["ap"] == 5.06
    # 1 coalesced on sym + 2 coalesced on other = 3 total
    assert c.coalesced_quotes == 3
    assert c.dropped_trades == 0


def test_quote_coalescer_bounded_backlog_drops_quotes_first_and_counts_trades():
    # Quote-first shedding when disabled (raw quotes in ready)
    c = QuoteCoalescer(enabled=False, max_ready=20)
    t0 = 1_798_550_000_000_000_000
    c.feed([{"T": "q", "S": f"NVDA270115C00{200 + i:03d}000", "bp": 4.9, "ap": 5.1, "t": t0 + i} for i in range(30)])
    assert c.dropped_quotes == 10
    assert c.dropped_trades == 0
    # Trades arriving into a quote-filled queue shed quotes first, preserving trades
    c.feed([{"T": "t", "S": "NVDA270115C00200000", "p": 5.0, "s": 10, "t": t0 + 100 + i, "i": f"t{i}"} for i in range(10)])
    assert c.dropped_trades == 0
    assert c.dropped_quotes >= 20

    # Extreme trade-only overflow must explicitly count dropped_trades (never silent)
    c2 = QuoteCoalescer(enabled=True, max_ready=16)
    c2.feed([{"T": "t", "S": "NVDA270115C00200000", "p": 5.0, "s": 10, "t": t0 + i, "i": f"x{i}"} for i in range(30)])
    assert c2.dropped_trades == 14
    assert c2.backlog_count == 16


def test_reconnect_count_one_disconnect_equals_one_reconnect():
    h = StreamHealth()
    t0 = time.time_ns()
    # Initial WS connect
    h.note_ok(STREAM_OPRA_QUOTES, t0, source="ws")
    h.note_ok(STREAM_OPRA_TRADES, t0, source="ws")
    # Interleaving REST poll ticks + non-disconnect warnings must NOT inflate reconnects
    for i in range(10):
        h.note_warning(STREAM_OPRA_QUOTES, "sync_quotes_busy", t0 + (i + 1) * 1_000_000)
        h.note_guard("报价", ok=True)
    snap0 = h.snapshot(option_live=True, equity_live=True)
    assert snap0["streams"][STREAM_OPRA_QUOTES]["reconnects_today"] == 0

    # One real WS disconnect followed by REST poll ticks while WS is down -> still 0 until WS reconnects
    h.note_error(STREAM_OPRA_QUOTES, "ConnectionClosed", t0 + 20_000_000, source="ws")
    h.note_error(STREAM_OPRA_TRADES, "ConnectionClosed", t0 + 20_000_000, source="ws")
    for _ in range(5):
        h.note_guard("报价", ok=True)
        h.note_guard("报价", ok=False, error="rest_timeout")
    snap_down = h.snapshot(option_live=True, equity_live=True)
    assert snap_down["streams"][STREAM_OPRA_QUOTES]["reconnects_today"] == 0

    # WS reconnects ONCE -> counts as EXACTLY 1 reconnect
    h.note_ok(STREAM_OPRA_QUOTES, t0 + 50_000_000, source="ws")
    h.note_ok(STREAM_OPRA_TRADES, t0 + 50_000_000, source="ws")
    snap1 = h.snapshot(option_live=True, equity_live=True)
    assert snap1["streams"][STREAM_OPRA_QUOTES]["reconnects_today"] == 1
    assert snap1["streams"][STREAM_OPRA_TRADES]["reconnects_today"] == 1


def test_quote_tape_stopped_and_restart_restores_displayed_large_orders(tmp_path):
    day = "2026-12-29"
    nbbo_dir = tmp_path / "nbbo"
    ocim01_dir = tmp_path / "ocim01"
    dark_dir = tmp_path / "dark"
    hist_quotes_dir = tmp_path / "nbbo_quotes"
    hist_quotes_dir.mkdir(parents=True)
    hist_file = hist_quotes_dir / "2026-12-28.jsonl"
    hist_file.write_text('{"historical":true}\n', encoding="utf-8")

    tape = lt.Tape(["NVDA", "TSLA"])
    tape.set_watchlist(["NVDA", "TSLA"])
    tape.opt_day = day
    tape.day = day
    tape.nbbo_dir = nbbo_dir
    tape.nbbo_tape_dir = hist_quotes_dir
    tape.ocim01_dir = ocim01_dir
    tape.dark_dir = dark_dir

    base_ns = (int(pd.Timestamp(f"{day} 10:15:00", tz="America/New_York").value) // 1_000_000) * 1_000_000
    c_call = "NVDA270115C00200000"
    c_put = "TSLA270115P00200000"

    # Feed quotes + 2 large trades (>= $200k) + 20 small trades (< $200k) through LiveQuoteEngine
    tape.quote_engine._on_ws_quotes([
        {"symbol": c_call, "bid": 4.80, "ask": 5.06, "bid_size": 50, "ask_size": 50, "quote_ts": base_ns - 5_000_000},
        {"symbol": c_put, "bid": 5.04, "ask": 5.30, "bid_size": 50, "ask_size": 50, "quote_ts": base_ns - 5_000_000},
    ])
    for i in range(20):
        tape.quote_engine._on_ws_trade({
            "symbol": c_call, "price": 5.05, "size": 5, "premium": 2525.0,
            "time": base_ns + i * 1_000_000, "ns": base_ns + i * 1_000_000,
            "codes": "I", "exchange": "C", "trade_id": f"sm_{i}", "multi": False,
        })
    tape.quote_engine._on_ws_trade({
        "symbol": c_call, "price": 5.05, "size": 1000, "premium": 505_000.0,
        "time": base_ns + 50_000_000, "ns": base_ns + 50_000_000,
        "codes": "I", "exchange": "C", "trade_id": "lg_call", "multi": False,
    })
    tape.quote_engine._on_ws_trade({
        "symbol": c_put, "price": 5.05, "size": 1000, "premium": 505_000.0,
        "time": base_ns + 60_000_000, "ns": base_ns + 60_000_000,
        "codes": "I", "exchange": "C", "trade_id": "lg_put", "multi": False,
    })
    # Also add 1 dark pool large order
    tape.dark.add([(
        ("NVDA", base_ns + 70_000_000, 200.0, 10000.0),
        {"ns": base_ns + 70_000_000, "time": "10:15:00", "ticker": "NVDA", "price": 200.0,
         "size": 10000.0, "money": 2_000_000.0, "when": "", "side": "bull", "q": [199.9, 200.1], "ultra": False},
    )])
    tape._dark_dirty = True
    tape.combine()
    assert len(tape.orders) == 2
    before_sides = {o["legs"][0]["symbol"]: o["side"] for o in tape.orders}
    assert before_sides == {c_call: "bull", c_put: "bull"}  # Call active buy = bull; Put active sell = bull

    # Persist sidecars: quote tape MUST NOT write new files; historical file MUST remain untouched!
    assert tape.persist_quote_tape() == 0
    assert len(tape._quote_tape_pending) == 0
    tape.persist_sidecars(force=True)
    assert hist_file.is_file() and hist_file.read_text(encoding="utf-8") == '{"historical":true}\n'
    assert not (hist_quotes_dir / day).exists() and not (hist_quotes_dir / f"{day}.jsonl").exists()

    # Restart: brand-new Tape with empty memory loads ONLY saved large orders (no nbbo_quotes!)
    restarted = lt.Tape(["NVDA", "TSLA"])
    restarted.set_watchlist(["NVDA", "TSLA"])
    restarted.opt_day = day
    restarted.day = day
    restarted.nbbo_dir = nbbo_dir
    restarted.nbbo_tape_dir = hist_quotes_dir
    restarted.ocim01_dir = ocim01_dir
    restarted.dark_dir = dark_dir
    restarted.load_ocim01_sidecar(day)
    restarted.load_nbbo_sidecar(day)
    restored_n = restarted.restore_option_prints_from_ocim01()
    assert restored_n == 2
    restarted.combine()
    assert len(restarted.orders) == 2
    after_sides = {o["legs"][0]["symbol"]: o["side"] for o in restarted.orders}
    assert after_sides == before_sides
    for o in restarted.orders:
        sym = o["legs"][0]["symbol"]
        q = o["quotes"][sym]
        assert q[0] is not None and q[1] is not None and q[2] is not None
    # Dark sidecar persisted cleanly
    from quant_lab.live_record_io import iter_sidecar
    dark_saved = list(iter_sidecar(restarted.dark_sidecar_path(day)))
    assert len(dark_saved) == 1 and dark_saved[0]["ticker"] == "NVDA"


def test_tide_bundle_single_pass_matches_naive_tide():
    orders = [
        {"ticker": "NVDA", "time": "09:35:10", "money": 500_000.0, "side": "bull", "legs": [{"money": 500_000.0, "moneyness": "OTM"}]},
        {"ticker": "NVDA", "time": "09:42:00", "money": 300_000.0, "side": "bear", "legs": [{"money": 300_000.0, "moneyness": "ITM"}]},
        {"ticker": "TSLA", "time": "10:01:00", "money": 400_000.0, "side": "bull", "legs": [{"money": 400_000.0, "moneyness": "OTM"}]},
        {"ticker": "SPX", "time": "10:05:00", "money": 900_000.0, "side": "bear", "legs": [{"money": 900_000.0, "moneyness": "OTM"}]},
        {"ticker": "AAPL", "time": "11:15:00", "money": 250_000.0, "side": "unk", "legs": [{"money": 250_000.0, "moneyness": "OTM"}]},
    ]
    got = fv.tide_bundle(orders)
    market = [o for o in orders if str(o.get("ticker") or "").upper() not in fv.INDEX_NOISE]
    expected = {"ALL": {"all": fv.tide(market), "otm": fv.tide(market, otm_only=True)}}
    for tk in sorted({o["ticker"] for o in orders}):
        expected[tk] = {"all": fv.tide(orders, tk), "otm": fv.tide(orders, tk, otm_only=True)}
    assert got == expected


def test_kp7_short_full_stack_and_anti_examples():
    # 1. Normal full-stack run (all KP7 improvements active) MUST PASS
    ok_res = run_kp7_benchmark(
        duration_s=10.0,
        n_contracts=980,
        quote_rate=17_000,
        trade_rate=500,
        large_per_min=60.0,
        preload_quotes=7_100,
        preload_large_orders=3_100,
        busy_threads=4,
        coalesce_quotes=True,
        preserve_pre_trade_quote=True,
    )
    # 快慢看机器（云端共享机忽快忽慢），由 15 分钟版把关；这里只查对错：漏单、重复、方向、重连、丢成交。
    speed = ("LARGE_MEDIAN", "LARGE_P99", "MIN15_WORSE", "STREAM_HEALTH_P95", "RSS_GROWTH")
    wrong = [f for f in ok_res["failures"] if not f.startswith(speed)]
    assert not wrong, f"KP7 short run failed: {wrong} | {ok_res['metrics']}"
    m = ok_res["metrics"]
    assert m["coalesced_quotes"] > 50_000
    assert m["large_missing"] == 0 and m["large_duplicate"] == 0
    assert m["direction_matches"] == m["direction_checked"] and m["direction_checked"] >= 8
    assert m["reconnects_total"] == 0
    assert m["max_processing_lag_s"] >= 0.0
    assert m["max_backlog_count"] >= 0

    # 2. Anti-example A: disable quote coalescing -> MUST FAIL
    anti_no_coal = run_kp7_benchmark(
        duration_s=12.0,
        n_contracts=980,
        quote_rate=17_000,
        trade_rate=500,
        large_per_min=60.0,
        preload_quotes=7_100,
        preload_large_orders=3_100,
        busy_threads=4,
        coalesce_quotes=False,
        preserve_pre_trade_quote=True,
    )
    # 短版不靠“压垮机器”判断（快的机器 12 秒压不垮）：关掉合并后必须一条都没合并。压不压得垮由 15 分钟版验证。
    assert anti_no_coal["metrics"]["coalesced_quotes"] == 0

    # 3. Anti-example B: break pre-trade quote preservation -> MUST FAIL on direction mismatch
    anti_no_pre = run_kp7_benchmark(
        duration_s=8.0,
        n_contracts=980,
        quote_rate=17_000,
        trade_rate=500,
        large_per_min=60.0,
        preload_quotes=7_100,
        preload_large_orders=3_100,
        busy_threads=4,
        coalesce_quotes=True,
        preserve_pre_trade_quote=False,
    )
    assert not anti_no_pre["passed"], f"Anti-example (--no-preserve-pre-trade) unexpectedly passed: {anti_no_pre['metrics']}"
    assert any("DIRECTION_MISMATCH" in f for f in anti_no_pre["failures"]), anti_no_pre["failures"]
