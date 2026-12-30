"""2026-12-29 重启后画面停在 18:36：一张 1 条腿的价差单让整页出错；找组合小腿每次 44 秒。"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import live_window as lw  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402
from quant_lab.ocim_v3 import disk_book as db  # noqa: E402

NY = "America/New_York"


@pytest.fixture
def tape(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_WINDOW_WATCHLIST_PATH", str(tmp_path / "wl.json"))
    day = pd.Timestamp.now(tz=NY).strftime("%Y-%m-%d")
    bounds = (pd.Timestamp(f"{day} 00:00", tz=NY), pd.Timestamp(f"{day} 23:59:59", tz=NY))
    t = lt.Tape(["SPY"])
    t.reset_stock(day, bounds)
    t.reset_option(day, bounds)
    ns = time.time_ns()
    rows = []
    for i in range(3):
        r = {"ns": ns + i, "time": "10:00:00", "ticker": "SPY", "right": "C", "strike": 750.0 + i, "exp": "2030-01-18", "price": 5.0,
             "size": 3000, "money": 1_500_000.0, "multi": False, "symbol": f"SPY300118C{int((750 + i) * 1000):08d}", "side": "bull",
             "q": [4.8, 5.0, ns + i - 1000], "deep": False, "codes": "I", "how": "", "ultra": 0, "exchange": "C", "trade_id": str(i)}
        rows.append((lt.option_print_key(r["symbol"], r["ns"], 5.0, 3000, "C", str(i)), r))
    t.options.add(rows)
    t.combine()
    assert len(t.orders) == 3
    monkeypatch.setattr(lw, "_data_source", None)
    yield t
    lw._close_snapshot_worker()


def test_one_legged_spread_still_gets_a_line(tape):
    o = tape.orders[0]
    o.update(multi=True, name="Call Spread", lean="Bearish", side="bear")
    o.pop("line", None)
    assert "整张偏空" in lt.order_line(o, lt.date.today())


@pytest.mark.parametrize("path", ["worker", "main"])
def test_one_broken_order_never_stops_the_page(tape, monkeypatch, path):
    if path == "main":
        monkeypatch.setattr(lw, "_build_state_bytes_via_worker", lambda s: None)
    bad = tape.orders[1]["id"]
    real = lt.slim_order

    def slim(o, *a, **k):
        if o["id"] == bad:
            raise ValueError("坏单")
        return real(o, *a, **k)
    monkeypatch.setattr(lt, "slim_order", slim)
    body = lw.rebuild_live_state(tape)
    assert body is not None and len(json.loads(body)["options"]) == 2
    health = lw.page_health(tape)
    assert health["bad_orders"] == 1 and health["page_error"] == "" and health["page_age_s"] < 5


def test_page_failure_is_reported_not_swallowed(tape, monkeypatch, capsys):
    assert lw.rebuild_live_state(tape)
    monkeypatch.setitem(lw._page_state, "error_at", 0.0)
    time.sleep(0.02)

    def boom():
        raise RuntimeError("整理失败")
    monkeypatch.setattr(tape, "combine", boom)
    assert lw.rebuild_live_state(tape) is None
    assert "整理失败" in lw.page_health(tape)["page_error"] and "画面没更新" in capsys.readouterr().err


def test_time_spans_match_the_plain_comparison():
    rnd = random.Random(3)
    for _ in range(200):
        stamps = [rnd.randint(0, 2000) for _ in range(rnd.randint(1, 30))]
        w = rnd.randint(1, 40)
        spans = db.time_spans(stamps, w)
        assert all(a[1] < b[0] for a, b in zip(spans, spans[1:]))
        for ns in range(-50, 2060, 7):
            assert db.in_spans(spans, ns) == any(abs(ns - t) <= w for t in stamps)
    assert db.in_spans(None, 5) is False
