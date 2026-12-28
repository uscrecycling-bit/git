"""SQRC看盘：当日大单完整列表、往日存档翻看、缓存和日期接口。"""
from __future__ import annotations

import io
import json
import sys
import threading
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import live_window as lw  # noqa: E402
from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402

HTML = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")
DAY_A, DAY_B = "2026-12-24", "2026-12-23"
BOUNDS = (pd.Timestamp("2026-12-28 09:30", tz=ad.NY), pd.Timestamp("2026-12-28 16:00", tz=ad.NY))

OPT_HDR = "日期,时间,代码,合约,到期,类型,行权价,价格,张数,成交额,组合单,条件码,买价,卖价,推断方向,当日总量,成交方式,报价时间,报价延迟ms\n"
DARK_HDR = "日期,时间,代码,时段,价格,股数,成交额,条件码,作废,买价,卖价,推断方向\n"


def isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_WINDOW_WATCHLIST_PATH", str(tmp_path / "watchlist.json"))
    monkeypatch.setenv("LIVE_WINDOW_FLOW_HISTORY_PATH", str(tmp_path / "flow.json"))
    monkeypatch.setenv("LIVE_WINDOW_DARK_FLOW_HISTORY_PATH", str(tmp_path / "dark.json"))
    lw.reset_watchlist_cache()
    lw.bind_watchlist_source(None)
    lw.clear_history_cache()


def _opt_csv(day: str, ticker: str, symbol: str, right: str, strike: float, price: float, size: int, side: str) -> bytes:
    money = price * size * 100
    row = f"{day},10:15:00.123,{ticker},{symbol},2027-01-15,{right},{strike},{price},{size},{money:.0f},,I,{price - 0.4:.2f},{price:.2f},{side},5000,SWEEP,10:14:59.900,120\n"
    return (OPT_HDR + row).encode()


def _dark_csv(day: str, ticker: str, price: float, size: int, side: str, codes: str = "") -> bytes:
    money = price * size
    bid, ask = (price - 0.06, price) if side == "偏买" else (price, price + 0.06)
    row = f"{day},11:02:00.000,{ticker},盘中,{price},{size},{money:.0f},{codes},,{bid:.2f},{ask:.2f},{side}\n"
    return (DARK_HDR + row).encode()


def archive_map():
    files = {
        ("option_trades", DAY_A): _opt_csv(DAY_A, "NVDA", "NVDA270115C00150000", "看涨", 150, 20.0, 600, "看多"),
        ("darkpool_trades", DAY_A): _dark_csv(DAY_A, "SPY", 594.84, 2000, "偏买") + _dark_csv(DAY_A, "SPY", 595.08, 1800, "偏卖", "Z").split(b"\n", 1)[1],
        ("option_trades", DAY_B): _opt_csv(DAY_B, "TSLA", "TSLA270115P00440000", "看跌", 440, 22.0, 500, "看空"),
        ("darkpool_trades", DAY_B): _dark_csv(DAY_B, "TSLA", 432.00, 2500, "偏买"),
    }
    hits = {"n": 0}

    def archive(box, day):
        hits["n"] += 1
        return files.get((box, day))

    def archive_days():
        return [DAY_A, DAY_B]

    return archive, archive_days, hits, files


def make_tape():
    tape = lt.Tape(lw.dark_names())
    tape.set_watchlist(lw.current_watchlist())
    tape.reset_stock("2026-12-28", BOUNDS)
    tape.reset_option("2026-12-28", BOUNDS)
    archive, archive_days, hits, files = archive_map()
    tape.archive = archive
    tape.archive_days = archive_days
    return tape, hits, files


def get(port, path):
    import urllib.error
    import urllib.request
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers={"Host": f"127.0.0.1:{port}"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def test_html_keeps_title_watchlist_and_adds_history_switcher():
    assert "<title>SQRC看盘</title>" in HTML
    assert "<h1>SQRC看盘</h1>" in HTML
    assert 'id="watch"' in HTML and 'id="watchform"' in HTML
    assert 'id="livebtn"' in HTML and "实时" in HTML
    assert 'id="histday"' in HTML and "上一日" in HTML and "下一日" in HTML
    assert "历史回看" in HTML
    assert "加载更多" in HTML and "显示全部" in HTML
    assert "restoreScroll" in HTML and "/api/history/days" in HTML
    assert "实时大单" not in HTML


def test_history_days_newest_first_and_skips_live_day(tmp_path, monkeypatch):
    isolate(tmp_path, monkeypatch)
    tape, _, _ = make_tape()
    assert lw.history_days(tape) == [DAY_A, DAY_B]


def test_history_payload_matches_live_format_and_keeps_tags(tmp_path, monkeypatch):
    isolate(tmp_path, monkeypatch)
    tape, _, _ = make_tape()
    got = lw.history_day_payload(tape, DAY_A)
    assert got["history_day"] == DAY_A and got["live"] is False and got["found"] is True
    assert got["options"] and got["options"][0]["ticker"] == "NVDA"
    assert got["options"][0]["flow"]["badge"] in {"BULL", "BEAR", "NEUT", "?"}
    assert any(r["ticker"] == "SPY" and r["money"] >= 1e6 for r in got["dark"])
    delayed = [r for r in got["dark"] if (r.get("dark") or {}).get("delayed")]
    assert delayed and delayed[0]["dark"]["badge"] in {"BUY", "SELL", "?"}
    dirs = {(r.get("dark") or {}).get("dir") for r in got["dark"]}
    assert "buy" in dirs and "sell" in dirs
    assert got["option_total"] and got["dark_total"]
    assert "tide" in got["flow"] and "tide" in got["dark_flow"]


def test_history_cache_does_not_reread_archive(tmp_path, monkeypatch):
    isolate(tmp_path, monkeypatch)
    tape, hits, _ = make_tape()
    first = lw.history_day_payload(tape, DAY_A)
    n = hits["n"]
    second = lw.history_day_payload(tape, DAY_A)
    assert hits["n"] == n
    assert first["options"][0]["id"] == second["options"][0]["id"]
    assert lw._hist_archive_hits[DAY_A] == 1


def test_history_missing_day_is_empty_not_fabricated(tmp_path, monkeypatch):
    isolate(tmp_path, monkeypatch)
    tape, _, _ = make_tape()
    got = lw.history_day_payload(tape, "2026-12-22")
    assert got["found"] is False and got["options"] == [] and got["dark"] == []
    assert "没有这一天的大单存档" in got["errors"]
    bad = lw.history_day_payload(tape, "12/22")
    assert bad["error"] == "bad day"


def test_local_archive_files_are_listed_without_cloning(tmp_path, monkeypatch):
    isolate(tmp_path, monkeypatch)
    root = tmp_path / "sqrc-data"
    (root / "option_trades").mkdir(parents=True)
    (root / "darkpool_trades").mkdir(parents=True)
    (root / "option_trades" / f"{DAY_B}.csv").write_bytes(_opt_csv(DAY_B, "TSLA", "TSLA270115P00440000", "看跌", 440, 22.0, 500, "看空"))
    (root / "darkpool_trades" / f"{DAY_B}.csv").write_bytes(_dark_csv(DAY_B, "TSLA", 432.00, 2500, "偏买"))
    monkeypatch.setenv("LIVE_WINDOW_ARCHIVE_DIR", str(root))
    tape = lt.Tape(lw.dark_names())
    tape.set_watchlist(lw.current_watchlist())
    tape.reset_stock("2026-12-28", BOUNDS)
    tape.reset_option("2026-12-28", BOUNDS)
    tape.archive = None
    lw.clear_history_cache()
    assert DAY_B in lw.history_days(tape)
    got = lw.history_day_payload(tape, DAY_B)
    assert got["found"] is True and got["options"][0]["ticker"] == "TSLA"


def test_history_http_endpoints_and_demo_days(tmp_path, monkeypatch):
    isolate(tmp_path, monkeypatch)
    demo = lw.Demo()
    srv = lw.server(demo, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        st, days = get(srv.server_port, "/api/history/days")
        assert st == 200 and days["days"] == [DAY_A, DAY_B]
        st, got = get(srv.server_port, f"/api/history?day={DAY_A}")
        assert st == 200 and got["history_day"] == DAY_A and got["options"] and got["dark"]
        oid = got["options"][0]["id"]
        st, card = get(srv.server_port, f"/card/{oid}?day={DAY_A}")
        assert st == 200 and card.get("ticker") == "NVDA" and "flow" in card
        st, bad = get(srv.server_port, "/api/history?day=yesterday")
        assert st == 400 and bad["error"] == "bad day"
        live = get(srv.server_port, "/data")[1]
        assert live.get("history_day") in (None, "")
        assert "watchlist" in live
        assert any((r.get("dark") or {}).get("delayed") for r in got["dark"])
    finally:
        srv.shutdown()


def test_intraday_state_is_not_capped_at_300(tmp_path, monkeypatch):
    isolate(tmp_path, monkeypatch)
    tape = lt.Tape(["SPY"])
    tape.set_watchlist(["NVDA", "SPY"])
    tape.reset_stock("2026-12-28", BOUNDS)
    tape.reset_option("2026-12-28", BOUNDS)
    tape.paths = {"NVDA": pd.Series([140.0], index=[BOUNDS[0]])}
    for i in range(320):
        px, size = 12.0, 1000
        at = f"2026-12-28T15:{i // 60:02d}:{i % 60:02d}.000000001Z"
        got = tape.option_trade({"symbol": "NVDA270115C00150000", "premium": px * size * 100, "size": size,
                                 "multi": False, "time": at, "price": px, "codes": ""})
        tape.options.add([got])
    state = lw.attach_flow_views(lw.filter_watchlist_state(tape.state()), lw.all_dark_rows(tape))
    assert state["option_count"] == 320
    assert len(state["options"]) == 320
    assert all(r.get("flow") for r in state["options"])
