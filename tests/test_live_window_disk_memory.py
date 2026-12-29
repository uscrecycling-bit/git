"""看盘大单落盘、报价淘汰、回放内存有界。合成数据，不含真实逐笔。"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402
from quant_lab.kanpan_store import ram_window  # noqa: E402
from quant_lab.live_nbbo import append_quote_history  # noqa: E402

DAY = "2026-12-29"


def _tape(tmp_path) -> lt.Tape:
    tape = lt.Tape(["NVDA", "SPY"])
    tape.nbbo_dir = tmp_path / "nbbo"
    tape.dark_dir = tmp_path / "dark"
    tape.ocim01_dir = tmp_path / "ocim01"
    tape.option_live = lambda: False
    tape.active = lambda: False
    tape._allow_rest_snapshot = False
    bounds = (pd.Timestamp(f"{DAY} 09:30", tz=ad.NY), pd.Timestamp(f"{DAY} 16:00", tz=ad.NY))
    tape.reset_stock(DAY, bounds)
    tape.reset_option(DAY, bounds)
    tape.paths = {"NVDA": pd.Series([140.0], index=[bounds[0]])}
    return tape


def _add_option(tape, i: int) -> None:
    ns = 1_798_473_600_000_000_000 + i * 1_000_000
    symbol = "NVDA270115C00200000"
    row = {
        "ns": ns, "time": "10:00:00", "ticker": "NVDA", "symbol": symbol, "right": "C",
        "exp": "2027-01-15", "strike": 200.0, "price": 10.1, "size": 1500,
        "money": 10.1 * 1500 * 100, "side": "bull", "q": [9.9, 10.1, ns - 40_000_000],
        "deep": False, "multi": False, "how": "", "ultra": False, "exchange": "C",
    }
    tape.options.add([((symbol, ns, 10.1, 1500, "C"), row)])


def test_ram_window_and_disk_page(tmp_path, monkeypatch):
    monkeypatch.setenv("KANPAN_RAM_WINDOW", "20")
    tape = _tape(tmp_path)
    assert tape.option_store is not None
    for i in range(60):
        _add_option(tape, i)
    tape.combine()
    assert len(tape.options.rows) <= 20
    assert tape.option_store.count("prints") == 60
    assert tape.option_store.count("orders") >= 20
    state = tape.state()
    assert len(state["options"]) <= 20
    assert state["option_count"] >= 20
    page = tape.option_store.page("orders", limit=10)
    assert len(page["rows"]) == 10
    nxt = page["next"]
    page2 = tape.option_store.page("orders", limit=10, after_ns=nxt["after_ns"], after_id=nxt["after_id"])
    ids = [r["id"] for r in page["rows"] + page2["rows"]]
    assert len(ids) == len(set(ids))


def test_dark_prints_and_summaries_persist(tmp_path, monkeypatch):
    monkeypatch.setenv("KANPAN_RAM_WINDOW", "10")
    tape = _tape(tmp_path)
    found = []
    for i in range(25):
        ns = 1_798_473_600_000_000_000 + i * 1_000_000
        row = {"ns": ns, "time": "10:00:00", "ticker": "SPY", "price": 500.0, "size": 4000,
               "money": 2_000_000.0, "when": "", "side": "bull" if i % 2 == 0 else "bear", "ultra": False}
        found.append((("SPY", ns, 500.0, 4000), row))
    tape.dark.add(found)
    assert len(tape.dark.rows) <= 10
    assert tape.dark_store.count("dark") == 25
    summary = tape.dark_store.summaries("dark")[0]
    assert summary["n"] == 25
    assert summary["bull"] > 0 and summary["bear"] > 0
    state = tape.state()
    assert state["dark_count"] == 25
    assert len(state["dark"]) <= 10


def test_late_trade_keeps_direction_after_two_newer_quotes(tmp_path):
    tape = _tape(tmp_path)
    symbol = "NVDA270115C00200000"
    t0 = 1_798_473_600_000_000_000
    append_quote_history(tape.quotes, symbol, [9.90, 10.10, t0], t0)
    append_quote_history(tape.quotes, symbol, [10.40, 10.60, t0 + 200_000_000], t0 + 200_000_000)
    append_quote_history(tape.quotes, symbol, [10.70, 10.90, t0 + 400_000_000], t0 + 400_000_000)
    trade_ns = t0 + 100_000_000  # after the first quote, before the two newer ones
    got = tape.lookup_causal_quote(symbol, trade_ns)
    assert got == [9.90, 10.10, t0]
    row = {
        "symbol": symbol, "right": "C", "price": 10.10, "ns": trade_ns, "size": 1500,
        "side": "unk", "q": [None, None, None], "how": "",
    }
    tape.judge(row)
    assert row["side"] == "bull"
    assert row["q"][2] == t0


def test_quote_older_than_causal_window_stays_unknown(tmp_path):
    tape = _tape(tmp_path)
    symbol = "NVDA270115C00200000"
    t0 = 1_798_473_600_000_000_000
    append_quote_history(tape.quotes, symbol, [9.90, 10.10, t0], t0)
    trade_ns = t0 + 1_600_000_000  # 1.6s later, outside the 1.5s gate
    assert tape.lookup_causal_quote(symbol, trade_ns) is None
    row = {
        "symbol": symbol, "right": "C", "price": 10.10, "ns": trade_ns, "size": 1500,
        "side": "unk", "q": [None, None, None], "how": "",
    }
    tape.judge(row)
    assert row["side"] == "unk"


def test_quote_idle_eviction(tmp_path):
    tape = _tape(tmp_path)
    now = time.time_ns()
    append_quote_history(tape.quotes, "NVDA270115C00200000", [9.9, 10.1, now], now)
    tape.quotes["NVDA270115C00200000"].touched = time.monotonic() - 10_000
    tape._quote_touched_evict_at = 0.0
    tape._evict_quotes_if_due()
    assert "NVDA270115C00200000" not in tape.quotes


def test_dark_print_sequence_is_bounded(tmp_path):
    tape = _tape(tmp_path)
    now = time.time_ns()
    from quant_lab.kanpan_store import DARK_PRINT_KEEP
    for i in range(DARK_PRINT_KEEP + 50):
        tape._note_print("SPY", now + i, 500.0 + (i % 7) * 0.01)
    assert len(tape.dark_prints["SPY"]) <= DARK_PRINT_KEEP


_REPLAY = r"""
import gc, json, os, sys, time, tracemalloc
from pathlib import Path
ROOT = Path(sys.argv[1]); tmp = Path(sys.argv[2])
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
os.environ["KANPAN_STORE_DIR"] = str(tmp / "kanpan")
os.environ["KANPAN_RAM_WINDOW"] = "500"
import pandas as pd
from quant_lab import alpaca_data as ad
from quant_lab import live_tape as lt
from quant_lab.kanpan_store import process_rss_bytes
from quant_lab.live_nbbo import append_quote_history

def rss_mb():
    return process_rss_bytes() / (1024 * 1024)

DAY = "2026-12-29"
bounds = (pd.Timestamp(f"{DAY} 09:30", tz=ad.NY), pd.Timestamp(f"{DAY} 16:00", tz=ad.NY))
tape = lt.Tape(["NVDA"])
tape.dark_dir = tmp / "dark"
tape.ocim01_dir = tmp / "ocim01"
tape.nbbo_dir = tmp / "nbbo"
tape.option_live = lambda: False
tape.active = lambda: False
tape._allow_rest_snapshot = False
tape.reset_stock(DAY, bounds)
tape.reset_option(DAY, bounds)
gc.collect()
base = rss_mb()
# ~400k quote msgs/min for 8 seconds ≈ 53k quotes, 1000 contracts.
contracts = [f"NVDA270115C{i:08d}" for i in range(1000)]
n_quotes = 53_000
now = time.time_ns()
tracemalloc.start()
t0 = time.perf_counter()
for i in range(n_quotes):
    sym = contracts[i % 1000]
    append_quote_history(tape.quotes, sym, [1.0 + (i % 5) * 0.01, 1.1, now + i], now + i)
    if i % 50 == 0:
        tape._note_print("NVDA", now + i, 140.0 + (i % 9) * 0.01)
elapsed = time.perf_counter() - t0
# displayed large orders
for i in range(800):
    ns = now + i * 1_000_000
    row = {"ns": ns, "time": "10:00:00", "ticker": "NVDA", "symbol": "NVDA270115C00200000",
           "right": "C", "exp": "2027-01-15", "strike": 200.0, "price": 10.1, "size": 1500,
           "money": 10.1 * 1500 * 100, "side": "bull", "q": [9.9, 10.1, ns - 1000],
           "deep": False, "multi": False, "how": "", "ultra": False, "exchange": "C"}
    tape.options.add([(("NVDA270115C00200000", ns, 10.1, 1500, "C"), row)])
tape.combine()
gc.collect()
current, peak = tracemalloc.get_traced_memory()
tracemalloc.stop()
after = rss_mb()
print(json.dumps({
    "rss_before_mb": round(base, 1),
    "rss_after_mb": round(after, 1),
    "rss_growth_mb": round(after - base, 1),
    "trace_peak_mb": round(peak / (1024 * 1024), 1),
    "quotes": len(tape.quotes),
    "quote_rows": sum(len(slot) for slot in tape.quotes.values()),
    "quote_ring_max": max((len(slot) for slot in tape.quotes.values()), default=0),
    "book_ram": len(tape.options.rows),
    "orders_ram": len(tape.orders),
    "prints_disk": tape.option_store.count("prints") if tape.option_store else 0,
    "elapsed_s": round(elapsed, 3),
    "quote_rate_per_min": round(n_quotes / max(elapsed, 1e-6) * 60),
}))
"""


def test_replay_rss_growth_stays_bounded(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-c", _REPLAY, str(ROOT), str(tmp_path)],
        check=False, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    got = json.loads(proc.stdout.strip().splitlines()[-1])
    assert got["quotes"] <= 1500
    from quant_lab.kanpan_store import QUOTE_RING_MAX, QUOTE_ROWS_MAX
    assert got["quote_ring_max"] <= QUOTE_RING_MAX
    assert got["quote_rows"] <= QUOTE_ROWS_MAX
    assert got["book_ram"] <= ram_window()
    assert got["orders_ram"] <= ram_window()
    assert got["prints_disk"] == 800
    assert got["rss_growth_mb"] < 250, got
    assert got["rss_after_mb"] < 1024, got
    # Persist the measurement next to the temp dir for the PR notes if needed.
    (tmp_path / "replay_memory.json").write_text(json.dumps(got), encoding="utf-8")


def test_kp7_coalescer_late_trade_still_finds_pretrade_quote(tmp_path):
    """#422 sends each quote once. A late trade must still see the pre-trade quote in our ring."""
    reader = pytest.importorskip("quant_lab.opra_reader_proc")
    coalescer_cls = getattr(reader, "QuoteCoalescer", None)
    if coalescer_cls is None:
        pytest.skip("PR 422 QuoteCoalescer is not on this branch")
    tape = _tape(tmp_path)
    symbol = "NVDA270115C00200000"
    t0 = 1_798_473_600_000_000_000
    coal = coalescer_cls()
    quotes = [
        {"T": "q", "S": symbol, "bp": 9.90, "ap": 10.10, "bs": 1, "as": 1, "t": t0},
        {"T": "q", "S": symbol, "bp": 10.40, "ap": 10.60, "bs": 1, "as": 1, "t": t0 + 200_000_000},
        {"T": "q", "S": symbol, "bp": 10.70, "ap": 10.90, "bs": 1, "as": 1, "t": t0 + 400_000_000},
    ]
    # Each quote is emitted once. A later trade does not make #422 re-send the first quote.
    for msg in quotes:
        coal.feed([msg])
        rows, _oldest, _quote_only = coal.pop_batch(flush_quotes=True)
        for got in rows:
            if got.get("T") != "q":
                continue
            q_ns = int(got["t"])
            append_quote_history(tape.quotes, symbol, [float(got["bp"]), float(got["ap"]), q_ns], q_ns)
    coal.feed([{"T": "t", "S": symbol, "p": 10.10, "s": 1500, "t": t0 + 100_000_000}])
    late_rows, _oldest, _quote_only = coal.pop_batch(flush_quotes=True)
    resent = [row for row in late_rows if row.get("T") == "q" and int(row.get("t") or 0) == t0]
    assert resent == []
    # Late trade: exchange time is after the first quote, but the trade arrives after two newer quotes.
    trade_ns = t0 + 100_000_000
    got = tape.lookup_causal_quote(symbol, trade_ns)
    assert got == [9.90, 10.10, t0]
    row = {
        "symbol": symbol, "right": "C", "price": 10.10, "ns": trade_ns, "size": 1500,
        "side": "unk", "q": [None, None, None], "how": "",
    }
    tape.judge(row)
    assert row["side"] == "bull"
