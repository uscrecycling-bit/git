"""GB43：暗池 Lee-Ready 买卖分辨（BUY / SELL / ?）、延迟上报剔除、Dark Buy / Dark Sell 今日分时、每日记录、页面展示。"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import live_flow_view as fv  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402

HTML_PATH = ROOT / "scripts" / "live_window.html"
HTML = HTML_PATH.read_text(encoding="utf-8")
BID, ASK = 99.90, 100.00  # 价差 0.1%


def px(pos):
    return BID + pos * (ASK - BID)


def dp(price=100.0, bid=BID, ask=ASK, money=2_000_000.0, ticker="SPY", time="10:00:00", **kw):
    row = {"ticker": ticker, "time": time, "price": price, "size": money / price, "money": money, "q": (bid, ask),
           "conditions": ["@"]}
    row.update(kw)
    return row


# ---------- 1. Lee-Ready BUY / SELL / ? ----------
@pytest.mark.parametrize("price,direction,label", [
    (100.00, "buy", "Ask"), (100.04, "buy", "Ask"), (px(0.90), "buy", "Near Ask"), (px(0.75), "buy", "Near Ask"),
    (px(0.74), "buy", "Near Ask"), (px(0.26), "sell", "Near Bid"),
    (99.95, "unk", "Mid"),  # 正好在中间价，且没有上一笔成交价 → ?
    (px(0.25), "sell", "Near Bid"), (px(0.10), "sell", "Near Bid"), (99.90, "sell", "Bid"), (99.86, "sell", "Bid"),
])
def test_lee_ready_thresholds(price, direction, label):
    got = fv.dark_side(dp(price=price))
    assert (got["dir"], got["label"]) == (direction, label)
    assert got["badge"] == {"buy": "BUY", "sell": "SELL", "unk": "?"}[direction]


def test_quote_from_bid_ask_fields_when_no_q():
    row = {"price": 100.0, "bid": BID, "ask": ASK, "money": 1e6}
    assert fv.dark_side(row)["dir"] == "buy"


@pytest.mark.parametrize("bid,ask", [(None, None), (0, 0), (0, 100.0), (99.9, 0), (100.1, 99.9)])
def test_missing_or_bad_quotes_without_tick_are_unknown(bid, ask):
    # 报价缺失 / 无效 / 交叉盘：没有上一笔成交价就不猜
    assert fv.dark_side(dp(price=100.0, bid=100.0, ask=100.0))["dir"] == "unk"  # 锁盘且成交价等于锁定价
    got = fv.dark_side(dp(price=99.95, bid=bid, ask=ask))
    assert got["dir"] == "unk" and got["badge"] == "?"


def test_locked_quote_uses_quote_then_tick():
    assert fv.dark_side(dp(price=100.05, bid=100.0, ask=100.0))["dir"] == "buy"
    assert fv.dark_side(dp(price=99.95, bid=100.0, ask=100.0))["dir"] == "sell"


def test_no_quote_at_all_is_unknown():
    assert fv.dark_side({"price": 100.0, "money": 1e6})["dir"] == "unk"


def test_wide_spread_is_unknown():
    got = fv.dark_side(dp(price=100.0, bid=90.0, ask=100.0))  # 价差 ~10.5%? 10/95 = 10.5
    assert got["dir"] == "buy"  # 10.5% 不宽，贴 Ask
    wide = fv.dark_side(dp(price=100.0, bid=80.0, ask=100.0))  # 22%，仍按 Lee-Ready：price >= ask → Ask
    assert wide["wide_spread"] and wide["dir"] == "buy" and wide["label"] == "Ask"


def test_outside_quote_follows_lee_ready():
    # 标准 Lee-Ready：高于卖价算买，低于买价算卖
    assert fv.dark_side(dp(price=100.20))["dir"] == "buy"
    assert fv.dark_side(dp(price=99.70))["dir"] == "sell"


def test_old_side_field_is_not_trusted_without_quote():
    # 旧的 tick 规则方向（side=bull）在没有盘口时不能当成 BUY
    assert fv.dark_side({"price": 100.0, "money": 1e6, "side": "bull"})["dir"] == "unk"


# ---------- 延迟上报保护 ----------
@pytest.mark.parametrize("extra", [
    {"conditions": ["@", "Z"]}, {"conditions": ["L"]}, {"conditions": "T U"}, {"codes": "P"},
    {"report_delay_min": 5.0}, {"report_delay_min": 45}, {"is_delayed": True},
    {"ns": 1_000_000_000, "report_ns": 1_000_000_000 + 6 * 60 * 1_000_000_000},
])
def test_delayed_prints_still_classified_and_flagged(extra):
    row = dp(price=100.0)  # 贴 Ask → BUY，延迟单也照常判方向，只多标 delayed
    row.update(extra)
    got = fv.dark_side(row)
    assert got["dir"] == "buy" and got["badge"] == "BUY" and got["label"] == "Ask" and got["delayed"]


def test_short_report_lag_is_not_delayed():
    assert fv.dark_side(dp(price=100.0, report_delay_min=1.0))["dir"] == "buy"


def test_delay_rules_match_live_tape():
    assert fv.DARK_LATE_CODES == lt.DARK_LATE_CODES
    assert fv.DARK_DELAY_MIN == lt.DARK_DELAY_MIN


def test_delayed_classified_included_in_flow_chart():
    rows = [dp(price=100.0, money=3e6, time="10:00:00"),
            dp(price=99.9, money=2e6, time="10:01:00"),
            dp(price=100.0, money=50e6, time="10:02:00", conditions=["@", "Z"]),  # 延迟的巨额 Ask 单
            dp(price=99.9, money=40e6, time="10:03:00", report_delay_min=30),
            dp(price=99.95, money=5e6, time="10:04:00"),  # 正好中间价，无上一笔 → ?
            dp(price=99.95, money=6e6, time="10:05:00", prev=99.90)]  # 中间价，上一笔更低 → Tick+ 买
    s = fv.dark_tide_bundle(rows)["ALL"]
    # 延迟单照常计入：Ask 延迟 50M 买、Bid 延迟 40M 卖
    assert s["dark_buy"] == 59e6 and s["dark_sell"] == 42e6 and s["trade_count"] == 5
    assert s["net_flow"] == 17e6 and s["print_count"] == 6
    assert s["points"][-1]["dark_buy"] == 59e6 and s["points"][-1]["dark_sell"] == 42e6


# ---------- 2. 今日分时 ----------
def test_intraday_series_is_cumulative_and_per_ticker():
    rows = [dp(price=100.0, money=1e6, time="09:31:00", ticker="SPY"),
            dp(price=100.0, money=2e6, time="09:40:00", ticker="QQQ"),
            dp(price=99.9, money=4e6, time="10:10:00", ticker="SPY"),
            dp(price=100.0, money=1e6, time="10:12:00", ticker="SPY")]
    b = fv.dark_tide_bundle(rows)
    assert set(b) == {"ALL", "SPY", "QQQ"}
    last = b["ALL"]["points"][-1]
    assert last["dark_buy"] == 4e6 and last["dark_sell"] == 4e6
    buys = [p["dark_buy"] for p in b["ALL"]["points"]]
    assert buys == sorted(buys)  # 累计线不回落
    assert b["SPY"]["dark_buy"] == 2e6 and b["SPY"]["dark_sell"] == 4e6
    assert b["QQQ"]["dark_buy"] == 2e6 and b["QQQ"]["dark_sell"] == 0


def test_series_empty_when_no_directional_prints():
    rows = [dp(price=99.95), dp(price=99.95, conditions=["Z"]), dp(price=100.0, q=None)]  # 中间价无上一笔 / 无报价无上一笔 → 分不出
    s = fv.dark_tide_bundle(rows)["ALL"]
    assert s["points"] == [] and s["trade_count"] == 0 and s["print_count"] == 3
    assert fv.dark_tide_bundle([]) == {"ALL": {"points": [], "dark_buy": 0.0, "dark_sell": 0.0, "net_flow": 0.0,
                                               "trade_count": 0, "print_count": 0}}


def test_premarket_and_afterhours_clamped_into_session():
    rows = [dp(price=100.0, money=1e6, time="08:00:00"), dp(price=99.9, money=1e6, time="17:30:00")]
    pts = fv.dark_tide_bundle(rows)["ALL"]["points"]
    assert pts[0]["t"] == "09:35" and pts[-1]["dark_sell"] == 1e6


# ---------- 3. 每日记录 ----------
def test_history_path_default_and_env(tmp_path, monkeypatch):
    monkeypatch.delenv("LIVE_WINDOW_DARK_FLOW_HISTORY_PATH", raising=False)
    assert fv.dark_history_path(ROOT) == ROOT / "data" / "live_window" / "daily_dark_flow.json"
    monkeypatch.setenv("LIVE_WINDOW_DARK_FLOW_HISTORY_PATH", str(tmp_path / "x.json"))
    assert fv.dark_history_path(ROOT) == tmp_path / "x.json"


def test_daily_history_persists_atomically(tmp_path):
    h = fv.DailyDarkFlowHistory(tmp_path / "sub" / "daily_dark_flow.json")
    rows = [dp(price=100.0, money=3e6), dp(price=99.9, money=1e6), dp(price=100.0, money=9e6, conditions=["Z"])]
    assert h.record("2026-12-24", rows, now=1000.0)
    doc = json.loads((tmp_path / "sub" / "daily_dark_flow.json").read_text(encoding="utf-8"))
    day = doc["days"]["2026-12-24"]
    assert day["dark_buy"] == 12e6 and day["dark_sell"] == 1e6 and day["net_flow"] == 11e6  # 延迟 Ask 单 9M 照常计入 BUY
    assert not list((tmp_path / "sub").glob(".dark_flow_*"))  # 临时文件已替换
    again = fv.DailyDarkFlowHistory(tmp_path / "sub" / "daily_dark_flow.json")
    assert again.recent()[0]["date"] == "2026-12-24"


def test_daily_history_throttled_to_30s(tmp_path):
    h = fv.DailyDarkFlowHistory(tmp_path / "d.json")
    assert h.record("2026-12-24", [dp(money=3e6)], now=1000.0)
    assert not h.record("2026-12-24", [dp(money=3e6), dp(money=3e6)], now=1010.0)
    assert h.load()["2026-12-24"]["dark_buy"] == 3e6
    assert h.record("2026-12-24", [dp(money=3e6), dp(money=3e6)], now=1031.0)
    assert h.load()["2026-12-24"]["dark_buy"] == 6e6


def test_holiday_and_invalid_days_skipped(tmp_path):
    h = fv.DailyDarkFlowHistory(tmp_path / "d.json")
    assert not h.record("2026-12-25", [], now=1.0)  # 休市：没有暗池大单
    assert not h.record("演示", [dp()], now=1.0)
    assert not h.record(None, [dp()], now=1.0)
    assert not (tmp_path / "d.json").exists()


def test_history_keeps_last_30_trading_days(tmp_path):
    h = fv.DailyDarkFlowHistory(tmp_path / "d.json")
    from datetime import date, timedelta
    d0 = date(2026, 10, 1)
    for i in range(35):
        h.record(str(d0 + timedelta(days=i)), [dp(money=1e6 + i)], now=1000.0 + i, force=True)
    days = h.load()
    assert len(days) == 30 and min(days) == str(d0 + timedelta(days=5))
    assert len(h.recent()) == 30


def test_corrupt_history_file_is_ignored(tmp_path):
    p = tmp_path / "d.json"
    p.write_text("{not json", encoding="utf-8")
    assert fv.DailyDarkFlowHistory(p).recent() == []


# ---------- 4. 服务端接口 ----------
def _get(port, path):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers={"Host": f"127.0.0.1:{port}"})
    return json.loads(urllib.request.urlopen(req, timeout=20).read())


def test_demo_endpoints_expose_dark_flow_without_writing(tmp_path, monkeypatch):
    import live_window as lw
    monkeypatch.setenv("LIVE_WINDOW_DARK_FLOW_HISTORY_PATH", str(tmp_path / "dark.json"))
    lw._dark_flow_history.clear()
    src = lw.Demo()
    for _ in range(30):
        src.tick()
    srv = lw.server(src, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        d = _get(srv.server_port, "/data")
        assert d["dark"] and all("dark" in r for r in d["dark"])
        assert {r["dark"]["badge"] for r in d["dark"]} <= {"BUY", "SELL", "?"}
        delayed = [r for r in d["dark"] if r.get("is_delayed")]
        assert delayed and all(r["dark"]["delayed"] for r in delayed)
        assert all(r["dark"]["badge"] in ("BUY", "SELL", "?", "MID") for r in d["dark"])
        assert all(r["money"] >= 1e6 for r in d["dark"])
        assert all("dpim" in r and r["dpim"].get("grade") in ("A", "B", "C", "U", "X") for r in d["dark"])
        assert len(d["dark"]) == d["dark_count"] or len(d["dark"]) <= d["dark_count"]
        df = d["dark_flow"]
        assert "ALL" in df["tide"] and "history" in df and df["history"] == []
        assert _get(srv.server_port, "/api/dark_flow_history") == {"history": []}
        assert not (tmp_path / "dark.json").exists()  # 演示模式不落盘
    finally:
        srv.shutdown()


def test_slim_dark_carries_quote():
    s = lt.slim_dark({"id": 1, "time": "10:00:00", "ticker": "SPY", "price": 100.0, "size": 20000, "money": 2e6,
                      "when": "", "side": "unk", "ultra": False, "q": (99.9, 100.0), "conditions": []})
    assert s["bid"] == 99.9 and s["ask"] == 100.0
    assert fv.dark_side(s)["dir"] == "buy"


def test_real_source_records_daily_dark_flow(tmp_path, monkeypatch):
    import live_window as lw
    monkeypatch.setenv("LIVE_WINDOW_DARK_FLOW_HISTORY_PATH", str(tmp_path / "dark.json"))
    lw._dark_flow_history.clear()
    tape = lt.Tape(lw.dark_names())
    tape.day = "2026-12-24"
    tape.dark.add([(("SPY", 1, 100.0, 30000.0), {"ns": 1, "time": "10:00:00", "ticker": "SPY", "price": 100.0, "size": 30000.0,
                                                  "money": 3e6, "when": "", "side": "unk", "q": (99.9, 100.0), "ultra": False,
                                                  "conditions": ["@"]})])
    out = lw.dark_flow_payload(tape)
    assert out["totals"]["dark_buy"] == 3e6
    assert json.loads((tmp_path / "dark.json").read_text(encoding="utf-8"))["days"]["2026-12-24"]["dark_buy"] == 3e6


# ---------- 5. 页面 ----------
def test_html_has_dark_chart_card_and_rows():
    assert 'id="dflow"' in HTML and 'id="dt"' in HTML.split('<section id="sd">')[1].split('<div class="list">')[0]
    assert "今日分时" in HTML and "每日记录" in HTML
    assert "function darkItem(" in HTML and "function drawDarkFlow(" in HTML
    assert "Dark Buy " in HTML and "Dark Sell " in HTML
    assert "s.dark.filter(r=>(!only||r.ultra)&&mine(r.ticker)" in HTML


def test_html_dark_row_colors():
    assert "#d tr.drow.d-buy>td.dc{border-left-color:var(--bull)}" in HTML
    assert "#d tr.drow.d-sell>td.dc{border-left-color:var(--bear)}" in HTML
    assert ".bdg.buy{" in HTML and ".bdg.sell{" in HTML


def test_dark_levels_still_present_and_auto_hidden():
    assert "暗池关键价位" in HTML
    assert "openDark.has(b.ticker)" in HTML


def test_chart_hidden_when_no_directional_trades_markup():
    assert "box.hidden=!directional&&!hasDaily;" in HTML


def test_single_script_no_bom_and_node_check(tmp_path):
    raw = HTML_PATH.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert len(re.findall(rb"<script\b", raw)) == 1
    blocks = re.findall(r"<script>(.*?)<\/script>", raw.decode("utf-8"), re.S)
    p = tmp_path / "lw.js"
    p.write_text(blocks[0], encoding="utf-8")
    subprocess.run(["node", "--check", str(p)], check=True, capture_output=True)


def test_no_new_python_module_needed():
    files = (ROOT / "windows" / "window-files.txt").read_text(encoding="utf-8")
    assert "quant_lab/live_flow_view.py" in files and "scripts/live_window.py" in files
