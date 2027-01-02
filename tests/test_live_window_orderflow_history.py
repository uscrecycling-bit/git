"""SQRC看盘：夜盘窗口、休市回看、历史交易日接口、全天大单不被截断。"""
from __future__ import annotations

import io
import json
import time
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import live_window as lw  # noqa: E402
import option_trades_store as os_  # noqa: E402
import dark_trades_store as ds  # noqa: E402

from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402

HTML = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")
DAY = "2026-12-24"
BOUNDS = (pd.Timestamp(f"{DAY} 09:30", tz=ad.NY), pd.Timestamp(f"{DAY} 16:00", tz=ad.NY))


def isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_WINDOW_WATCHLIST_PATH", str(tmp_path / "watchlist.json"))
    lw.reset_watchlist_cache()
    lw.reset_history_cache()
    lw.bind_watchlist_source(None)


def _csv(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    return buf.getvalue()


def test_overnight_window_starts_sunday_eight_pm():
    assert lt.NIGHT == pd.Timedelta(hours=13, minutes=30)
    monday_open = pd.Timestamp("2026-12-28 09:30", tz=ad.NY)
    assert monday_open - lt.NIGHT == pd.Timestamp("2026-12-27 20:00", tz=ad.NY)
    tape = lt.Tape(["SPY", "QQQ"])
    tape.reset_stock("2026-12-28", (monday_open, pd.Timestamp("2026-12-28 16:00", tz=ad.NY)))
    now = pd.Timestamp("2026-12-28 00:30", tz=ad.NY)
    start = max(tape.bounds[0] - lt.NIGHT, now - pd.Timedelta(seconds=90))
    assert tape.bounds[0] - lt.NIGHT == pd.Timestamp("2026-12-27 20:00", tz=ad.NY)
    assert start == pd.Timestamp("2026-12-28 00:28:30", tz=ad.NY)


def test_dark_trades_fetches_each_symbol_separately(monkeypatch):
    tape = lt.Tape(["AVGO", "QQQ", "SPY"])
    tape.reset_stock(DAY, BOUNDS)
    seen = []

    def fake_paged(url, params, key, session=None):
        seen.append(params.get("symbols"))
        sym = params.get("symbols")
        return iter([{sym: [{"t": f"{DAY}T15:00:00Z", "x": "D", "p": 100.0, "s": 20000, "c": []}]}])

    monkeypatch.setattr(lt.ad, "_paged", fake_paged)
    tape.dark_trades(["AVGO", "QQQ", "SPY"], BOUNDS[0], BOUNDS[1])
    assert seen == ["AVGO", "QQQ", "SPY"] or set(seen) == {"AVGO", "QQQ", "SPY"}
    assert {r["ticker"] for r in tape.dark.all()} == {"AVGO", "QQQ", "SPY"}
    assert all("," not in str(s) for s in seen)


def test_closed_hours_fallback_loads_latest_archive_when_books_empty():
    tape = lt.Tape(["SPY", "NVDA"])
    tape.set_watchlist(["SPY", "NVDA"])
    tape.reset_stock("2026-12-28", (pd.Timestamp("2026-12-28 09:30", tz=ad.NY), pd.Timestamp("2026-12-28 16:00", tz=ad.NY)))
    tape.reset_option(DAY, BOUNDS)
    opt = dict(zip(os_.COLS, [DAY, "10:00:00.123", "NVDA", "NVDA270115C00200000", "2027-01-15", "看涨", 200, 10.0, 2000, 2_000_000, "", "I", 9.8, 10.2, "看多", 5000, "", "", ""], strict=True))
    dark = dict(zip(ds.COLS, [DAY, "10:00:00.123", "SPY", "盘中", 700.0, 9000.0, 6_300_000, "", "", 699.9, 700.1, "偏买", "NBBO"], strict=True))
    files = {("option_trades", DAY): _csv(pd.DataFrame([opt])), ("darkpool_trades", DAY): _csv(pd.DataFrame([dark]))}

    def archive(box, day):
        return files.get((box, day))

    tape.archive = archive
    tape.archive_list = lambda box: [DAY]
    tape.option_live = lambda: False
    tape.active = lambda: False
    tape.fallback_closed()
    s = tape.state()
    assert s["options"] and s["options"][0]["ticker"] == "NVDA"
    assert s["dark"] and s["dark"][0]["ticker"] == "SPY"
    assert tape.dark_fallback_day == DAY
    assert tape.option_fallback_day in (None, DAY)


def test_state_returns_full_intraday_tape_not_just_300():
    tape = lt.Tape(["SPY"])
    tape.reset_stock(DAY, BOUNDS)
    tape.reset_option(DAY, BOUNDS)
    rows = []
    for i in range(320):
        ns = 1_000_000_000 + i
        rows.append((("SPY", ns, 100.0, 20000.0), {"ns": ns, "time": "10:00:00", "ticker": "SPY", "price": 100.0,
                     "size": 20000.0, "money": 2_000_000.0, "when": "", "side": "bull", "ultra": False, "q": (99.9, 100.0)}))
    tape.dark.add(rows)
    s = tape.state()
    assert len(s["dark"]) == 320
    assert s["dark_count"] == 320


def test_history_endpoints_cache_and_schema(tmp_path, monkeypatch):
    isolate(tmp_path, monkeypatch)
    source = lw.Demo()
    source.tape.archive = lambda box, day: None
    source.tape.archive_list = lambda box: [DAY, "2026-12-23"]
    srv = lw.server(source, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        days = json.loads(op.open(f"http://127.0.0.1:{srv.server_port}/api/history/days").read())
        assert days["days"][0] >= days["days"][-1]
        assert DAY in days["days"]
        live = json.loads(op.open(f"http://127.0.0.1:{srv.server_port}/api/state").read())
        assert "options" in live and "dark" in live and "watchlist" in live
        hist = json.loads(op.open(f"http://127.0.0.1:{srv.server_port}/api/history?day={DAY}").read())
        deadline = time.time() + 5
        while hist.get("filling") and time.time() < deadline:
            time.sleep(0.05)
            hist = json.loads(op.open(f"http://127.0.0.1:{srv.server_port}/api/history?day={DAY}").read())
        assert hist.get("history") is True and hist.get("history_day") == DAY
        for key in ("options", "dark", "option_total", "dark_total"):
            assert key in hist
        again = json.loads(op.open(f"http://127.0.0.1:{srv.server_port}/api/history?day={DAY}").read())
        assert again["history_day"] == DAY
        with pytest.raises(urllib.error.HTTPError) as err:
            op.open(f"http://127.0.0.1:{srv.server_port}/api/history?day=not-a-day")
        assert err.value.code == 400
    finally:
        srv.shutdown()


def test_history_archive_day_uses_same_flow_schema(tmp_path, monkeypatch):
    isolate(tmp_path, monkeypatch)
    tape = lt.Tape(["SPY", "NVDA"])
    tape.set_watchlist(["SPY", "NVDA", "SPX"])
    tape.opt_day = tape.day = DAY
    opt = dict(zip(os_.COLS, [DAY, "10:00:00.123", "NVDA", "NVDA270115C00200000", "2027-01-15", "看涨", 200, 10.0, 2000, 2_000_000, "", "I", 9.8, 10.2, "看多", 5000, "", "", ""], strict=True))
    dark = dict(zip(ds.COLS, [DAY, "10:00:00.123", "SPY", "盘中", 700.0, 9000.0, 6_300_000, "", "", 699.9, 700.1, "偏买", "NBBO"], strict=True))
    files = {("option_trades", DAY): _csv(pd.DataFrame([opt])), ("darkpool_trades", DAY): _csv(pd.DataFrame([dark]))}
    tape.archive = lambda box, day: files.get((box, day))
    tape.archive_list = lambda box: [DAY]
    lw.bind_watchlist_source(tape)
    got = lw.history_payload(tape, DAY)
    assert got["history_day"] == DAY
    assert got["options"] and got["options"][0]["flow"]["badge"] in ("BULL", "BEAR", "NEUT", "?")
    assert got["dark"] and got["dark"][0]["dark"]["badge"] in ("BUY", "SELL", "?")
    cached = lw.history_payload(tape, DAY)
    assert cached["dark"][0]["ticker"] == "SPY"


def test_html_keeps_tapes_visible_and_compacts_controls():
    assert "<title>SQRC看盘</title>" in HTML
    assert 'id="histlive"' in HTML and 'id="histprev"' in HTML and 'id="histday"' in HTML and 'id="histnext"' in HTML
    assert "历史回看" in HTML
    assert 'id="watchbtn"' in HTML and 'id="watchpop"' in HTML
    assert HTML.index('id="histbar"') < HTML.index("</header>")
    assert HTML.index('id="watchbtn"') < HTML.index("</header>")
    assert 'id="so"' in HTML and 'id="sd"' in HTML
    assert "加载更多" not in HTML and ">显示全部</button>" not in HTML
    assert "function fillTape(" in HTML and "共 " in HTML
    assert "scrollTop" in HTML
    assert "keepPill" in HTML and "SWEEP" in HTML and "Delayed" in HTML
    assert 'id="watch"' in HTML
    assert "异常大单" in HTML and "const totDark=" in HTML
    assert "const totDark=" in HTML and "dsum" in HTML
    assert "自选股" in HTML and "byTime" in HTML and "暗池成交" in HTML
    assert HTML.index('id="dt"') < HTML.index('id="d"')
