"""暗池方向回补：只用成交前的历史 NBBO，查不到写 ?；延迟盘后单、side/badge 一致、缓存。无网络、无密钥。"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import dark_side_resolve as dsr  # noqa: E402
from quant_lab import live_flow_view as fv  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402
import live_window as lw  # noqa: E402

NY = "America/New_York"


def delayed_row(ticker, price, when, clock, **kw):
    ts = pd.Timestamp(f"2026-12-28 {clock}", tz=NY)
    ns = int(ts.tz_convert("UTC").value)
    row = {"ticker": ticker, "price": price, "size": 20000, "money": price * 20000, "when": when,
           "time": clock, "ns": ns, "at": ts, "q": None, "bid": None, "ask": None, "prev": None,
           "tick_side": None, "is_delayed": True, "conditions": ["@", "Z"], "side": "unk"}
    row.update(kw)
    return row


def test_hist_nbbo_classifies_googl_post_close_delayed():
    row = delayed_row("GOOGL", 290.16, "盘后", "17:56:48")
    cache = dsr.DirCache()
    got = dsr.resolve_row(
        row, cache=cache, allow_network=True,
        fetch_quote=lambda *a, **k: {"bp": 290.10, "ap": 290.20, "t": "2026-12-28T22:56:47Z"},
        fetch_tick=lambda *a, **k: None,
        fetch_close=lambda *a, **k: None,
    )
    assert got["dir"] == "buy" and got["badge"] == "BUY"
    assert got["dir_source"] == "quote" and got["dir_confidence"] == "high"
    assert got["delayed"] is True
    assert row["side"] == "bull"
    assert row["quote_source"] == "HIST_NBBO"


def test_hist_nbbo_sell_when_at_or_below_bid():
    row = delayed_row("GOOGL", 290.16, "盘后", "17:00:08")
    got = dsr.resolve_row(
        row, cache=dsr.DirCache(), allow_network=True,
        fetch_quote=lambda *a, **k: {"bp": 290.16, "ap": 290.30},
        fetch_tick=lambda *a, **k: None,
        fetch_close=lambda *a, **k: None,
    )
    assert (got["dir"], got["badge"], got["dir_source"]) == ("sell", "SELL", "quote")
    assert row["side"] == "bear"


def test_no_quote_stays_unknown_even_with_last_price():
    row = delayed_row("GOOGL", 290.16, "盘后", "16:07:49", prev=289.90, last_tick_dir="buy")
    got = dsr.resolve_row(row, cache=dsr.DirCache(), allow_network=True, fetch_quote=lambda *a, **k: None)
    assert (got["dir"], got["badge"], got["dir_source"]) == ("unk", "?", "")
    assert row["side"] == "unk" and dsr.needs_resolution(row)


def test_saved_guess_is_rechecked_against_the_quote():
    """以前靠涨跌猜成 BUY 的单，查到报价后以报价为准。"""
    row = delayed_row("GOOGL", 290.10, "盘中", "10:00:00", prev=289.90, side="bull", dir_source="tick", conditions=["@"])
    assert dsr.needs_resolution(row)
    got = dsr.resolve_row(row, cache=dsr.DirCache(), allow_network=True, fetch_quote=lambda *a, **k: {"bp": 290.10, "ap": 290.20})
    assert got["dir"] == "sell" and row["side"] == "bear" and not dsr.needs_resolution(row)


def test_settled_prints_never_ask_the_network():
    def boom(*a, **k):
        raise AssertionError("不该联网")
    for kw in ({"q": (290.0, 290.2), "price": 290.1}, {"conditions": ["7", "V"]}, {"conditions": ["W"]}):
        row = delayed_row("GOOGL", kw.pop("price", 290.16), "盘中", "10:00:00", **kw)
        assert dsr.resolve_row(row, cache=dsr.DirCache(), allow_network=True, fetch_quote=boom)["dir"] == "unk"


def test_close_ref_does_not_force_runtime_side():
    row = delayed_row("SPCX", 154.47, "盘后", "16:10:58")
    got = dsr.resolve_row(
        row, cache=dsr.DirCache(), allow_network=True,
        fetch_quote=lambda *a, **k: None,
        fetch_tick=lambda *a, **k: None,
        fetch_close=lambda *a, **k: {"close_ref": 153.10, "last_tick_dir": "sell"},
    )
    assert (got["dir"], got["badge"]) == ("unk", "?")
    assert row.get("close_ref") is None
    offline = dsr.close_ref_side({"price": 154.47, "close_ref": 153.10})
    assert offline["dir"] == "buy" and offline["dir_source"] == "tclf"


def test_close_ref_equal_is_offline_tclf_only():
    row = delayed_row("SPCX", 154.47, "盘后", "16:04:32", last_tick_dir="sell")
    got = dsr.resolve_row(
        row, cache=dsr.DirCache(), allow_network=True,
        fetch_quote=lambda *a, **k: None,
        fetch_tick=lambda *a, **k: None,
        fetch_close=lambda *a, **k: {"close_ref": 154.47, "last_tick_dir": "sell"},
    )
    assert got["dir"] == "unk"  # 不沿用上一笔涨跌，也不用收盘价
    assert dsr.close_ref_side({"price": 154.47, "close_ref": 154.47, "last_tick_dir": "sell"})["dir"] == "sell"


def test_stays_unknown_only_when_every_source_missing():
    row = delayed_row("GOOGL", 290.16, "夜盘", "16:04:32")
    got = dsr.resolve_row(
        row, cache=dsr.DirCache(), allow_network=True,
        fetch_quote=lambda *a, **k: None,
        fetch_tick=lambda *a, **k: None,
        fetch_close=lambda *a, **k: None,
    )
    assert got["dir"] == "unk" and got["badge"] == "?" and got["delayed"]


def test_at_print_nbbo_beats_fallback_and_is_high_confidence():
    row = delayed_row("GOOGL", 290.20, "盘中", "10:00:00", q=(290.10, 290.20), bid=290.10, ask=290.20)
    called = {"n": 0}

    def boom(*a, **k):
        called["n"] += 1
        raise AssertionError("should not fetch")

    got = dsr.resolve_row(row, cache=dsr.DirCache(), allow_network=True,
                          fetch_quote=boom, fetch_tick=boom, fetch_close=boom)
    assert called["n"] == 0
    assert (got["dir"], got["dir_source"], got["dir_confidence"]) == ("buy", "quote", "high")


def test_side_and_badge_consistent_on_data_payload():
    row = delayed_row("GOOGL", 290.16, "盘后", "17:56:48", side="bull")  # 旧 side 与 badge 曾不一致
    view_before = fv.dark_view(row)
    assert view_before["badge"] == "?"
    dsr.resolve_row(
        row, cache=dsr.DirCache(), allow_network=True,
        fetch_quote=lambda *a, **k: {"bp": 290.00, "ap": 290.10},
        fetch_tick=lambda *a, **k: None,
        fetch_close=lambda *a, **k: None,
    )
    slim = lt.slim_dark(row | {"id": 1, "ultra": False})
    state = lw.attach_flow_views({"dark": [slim], "options": [], "dark_total": []})
    out = state["dark"][0]
    assert out["dark"]["badge"] == "BUY" and out["dark"]["dir"] == "buy"
    assert out["side"] == "bull"
    assert out["dark"]["dir_source"] == "quote"


def test_cache_is_per_trade_time_not_per_second():
    cache = dsr.DirCache()
    calls = {"q": 0}

    def quote(*a, **k):
        calls["q"] += 1
        return {"bp": 290.10, "ap": 290.20}

    row1 = delayed_row("GOOGL", 290.16, "盘后", "17:56:48")
    row2 = delayed_row("GOOGL", 290.18, "盘后", "17:56:48")
    row3 = delayed_row("GOOGL", 290.18, "盘后", "17:56:48", ns=row1["ns"] + 400_000_000)  # 同一秒、不同时刻
    dsr.resolve_row(row1, cache=cache, allow_network=True, fetch_quote=quote,
                    fetch_tick=lambda *a, **k: None, fetch_close=lambda *a, **k: None)
    dsr.resolve_row(row2, cache=cache, allow_network=True, fetch_quote=quote,
                    fetch_tick=lambda *a, **k: None, fetch_close=lambda *a, **k: None)
    assert calls["q"] == 1
    dsr.resolve_row(row3, cache=cache, allow_network=True, fetch_quote=quote)
    assert calls["q"] == 2
    assert cache.hits >= 1
    assert row2["side"] == "bull"


def test_disk_cache_survives_reload(tmp_path):
    cache = dsr.DirCache(tmp_path)
    row = delayed_row("GOOGL", 290.16, "盘后", "17:56:48")
    dsr.resolve_row(row, cache=cache, allow_network=True,
                    fetch_quote=lambda *a, **k: {"bp": 290.10, "ap": 290.20},
                    fetch_tick=lambda *a, **k: None, fetch_close=lambda *a, **k: None)
    cache.save()
    reloaded = dsr.DirCache(tmp_path)
    calls = {"q": 0}

    def quote(*a, **k):
        calls["q"] += 1
        return {"bp": 1, "ap": 2}

    row2 = delayed_row("GOOGL", 290.16, "盘后", "17:56:48")
    dsr.resolve_row(row2, cache=reloaded, allow_network=True, fetch_quote=quote,
                    fetch_tick=lambda *a, **k: None, fetch_close=lambda *a, **k: None)
    assert calls["q"] == 0
    assert row2["q"] == (290.10, 290.20)


def test_resolve_dark_dirs_updates_in_place_without_network(monkeypatch):
    tape = lt.Tape(["GOOGL"])
    tape.reset_stock("2026-12-28", (pd.Timestamp("2026-12-28 09:30", tz=NY), pd.Timestamp("2026-12-28 16:00", tz=NY)))
    row = delayed_row("GOOGL", 290.16, "盘后", "17:56:48")
    tape.dark.add([(("GOOGL", row["ns"], 290.16, 20000.0), row)])

    def fake_resolve(r, **kw):
        r["q"] = (290.10, 290.20)
        r["quote_source"] = "HIST_NBBO"
        return dsr.apply_side_fields(r)

    monkeypatch.setattr(lt.dsr, "resolve_row", fake_resolve)

    class Pool:
        def map(self, fn, rows):
            return [fn(r) for r in rows]

    tape.resolve_dark_dirs(Pool())
    got = tape.dark.all()[0]
    assert got["side"] == "bull"
    assert fv.dark_side(lt.slim_dark(got | {"id": 1, "ultra": False}))["badge"] == "BUY"


def test_archive_rows_carry_resolved_side_and_source(monkeypatch):
    import dark_trades_store as ds

    p = {"time": pd.Timestamp("2026-12-28 17:56:48", tz=NY), "price": 290.16, "size": 20000.0,
         "notional": 5_803_200.0, "conditions": ["@", "Z"], "void": False, "prev_price": None}
    monkeypatch.setattr(ds.db, "big_prints", lambda *a, **k: [p])
    monkeypatch.setattr(ds.db, "prior_quote", lambda *a, **k: None)
    monkeypatch.setattr(ds.dsr, "resolve_row", lambda row, **kw: (
        row.update({"q": (290.10, 290.20), "quote_source": "HIST_NBBO"}) or dsr.apply_side_fields(row)
    ))
    bounds = (pd.Timestamp("2026-12-28 09:30", tz=NY), pd.Timestamp("2026-12-28 16:00", tz=NY))
    out = ds.rows("GOOGL", "2026-12-28", bounds)
    assert out[0]["推断方向"] == "偏买"
    assert out[0]["方向来源"] == "quote"
    assert out[0]["买价"] == 290.10 and out[0]["卖价"] == 290.20
    assert out[0]["时段"] == "盘后"
