"""GB41：英文期权单、四档方向、Net Call / Net Put 潮汐、每日记录、Top 5、空模块隐藏、指数期权默认隐藏、Gamma Flip 合理性。"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import live_flow_view as fv  # noqa: E402

HTML = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")


NS = 10_000_000_000
Q_NS = NS - 80_000_000


def leg(right="C", strike=420.0, exp="2027-01-16", money=1e6, moneyness="OTM", label="OTM 4.2%", quote_pos="靠近卖价", at="ASK",
        price=None, bid=1.90, ask=2.00):
    if price is None:
        if quote_pos == "靠近买价":
            price = 1.91
        elif at == "BID":
            price = 1.90
        elif quote_pos == "中间" or at == "MID":
            price = 1.95
        elif quote_pos == "靠近卖价" and at != "ASK":
            price = 1.99
        else:
            price = 2.00
    return {"right": right, "strike": strike, "exp": exp, "money": money, "size": 100, "moneyness": moneyness,
            "moneyness_label": label, "quote_pos": quote_pos, "at": at, "price": price, "bid": bid, "ask": ask,
            "ns": NS, "quote_ts": Q_NS, "symbol": "TSLA270116" + right + f"{int(strike * 1000):08d}"}


def order(**kw):
    base = {"ticker": "TSLA", "time": "10:00:00", "money": 2_400_000.0, "side": "bull", "lean": "Bullish", "multi": False,
            "name": "单腿看涨", "name_en": "Single Call", "legs": [leg()], "spread_pct": 0.02, "wide_spread": False,
            "ns": NS}
    base.update(kw)
    return base


# ---------- 四档方向 ----------
def test_four_tier_direction_badges():
    assert fv.direction_tier(order(side="bull")) == "bull"
    assert fv.direction_tier(order(side="bear", legs=[leg("P")])) == "bear"
    assert fv.flow_view(order())["badge"] == "BULL"
    assert fv.flow_view(order(side="bear", legs=[leg(quote_pos="靠近买价", at="BID")]))["badge"] == "BEAR"  # GB42：单腿按 NBBO 位置定方向
    straddle = order(side="combo", lean="Long vol", multi=True, name="买跨式", name_en="Long Straddle", legs=[leg("C"), leg("P")])
    assert fv.direction_tier(straddle) == "neut" and fv.flow_view(straddle)["badge"] == "NEUT"
    assert fv.direction_tier(order(side="pin", lean="Pin at middle", multi=True, name_en="Iron Condor")) == "neut"
    mid_leg = leg(quote_pos="中间", at="MID")  # GB42：单腿按 NBBO 位置定方向，中间价 → ?
    assert fv.direction_tier(order(side="mid", lean="Unclear", legs=[mid_leg])) == "unk"
    assert fv.direction_tier(order(side="unk", lean="Unclear", legs=[mid_leg])) == "unk"
    assert fv.flow_view(order(side="unk", lean="Unclear", legs=[mid_leg]))["badge"] == "?"
    box = order(side="combo", lean="Neutral", multi=True, name="箱式，借贷用", name_en="Box Spread", is_box_spread=True)
    assert fv.direction_tier(box) == "unk"


# ---------- 英文单子 ----------
def test_english_row_format():
    v = fv.flow_view(order(how="SWEEP", cond_tags=["扫单 SWEEP"], vol_gt_oi=True, confirmed_opening=True))
    assert v["contract"] == "TSLA 01/16 420C"
    assert v["amount"] == "$2.4M"
    assert v["line"].startswith("TSLA 01/16 420C · $2.4M · SWEEP · Ask · OTM 4.2%")
    assert "Vol>OI" in v["tags"] and "Opening" in v["tags"]
    assert not re.search(r"[\u4e00-\u9fff]", v["line"])
    p = fv.flow_view(order(ticker="SPY", legs=[leg("P", 590.0, "2026-12-26", quote_pos="靠近买价", at="ASK")]))
    assert p["contract"] == "SPY 12/26 590P" and "Near Bid" in p["exec"]


def test_english_multileg_repeat_and_wide():
    spread = order(multi=True, name="看涨价差", name_en="Vertical Call Spread", legs=[leg("C", 420), leg("C", 430)],
                   repeat_count=3, repeat_trend="up", wide_spread=True, spread_pct=0.18, quote_source="ewma_fallback")
    v = fv.flow_view(spread)
    assert v["contract"] == "TSLA 01/16 420C / 430C"
    assert "Multi-leg · Bull Call Spread" in v["tags"]
    assert "Repeat x3 ↑" in v["tags"]
    assert "Wide Spread (18%)" in v["tags"] and "EWMA" in v["tags"]
    assert not re.search(r"[\u4e00-\u9fff]", v["line"])


# ---------- 噪音剔除与潮汐 ----------
def test_box_wide_unknown_excluded_from_tide():
    rows = [
        order(time="09:40:00", money=1_000_000, side="bull"),
        order(time="09:50:00", money=400_000, side="bear", legs=[leg(quote_pos="靠近买价", at="BID")]),
        order(time="10:00:00", money=50_000_000, side="combo", lean="Neutral", multi=True, is_box_spread=True, name_en="Box Spread"),
        order(time="10:05:00", money=9_000_000, side="bull", wide_spread=True, spread_pct=0.2),
        order(time="10:10:00", money=9_000_000, side="unk", lean="Unclear", legs=[leg(quote_pos="中间", at="MID")]),
        order(time="10:15:00", money=9_000_000, side="combo", lean="Unclear", multi=True),
    ]
    t = fv.tide(rows)
    assert t["net_call"] == 1_000_000 and t["net_put"] == 400_000
    assert t["net_flow"] == 600_000 and t["order_count"] == 2
    calls = [p["net_call"] for p in t["points"]]
    assert calls == sorted(calls)  # 累计线不回落
    assert t["points"][-1]["net_put"] == 400_000


def test_otm_toggle_filters_tide():
    rows = [order(money=1_000_000, legs=[leg(moneyness="OTM", label="OTM 3.0%")]),
            order(money=700_000, legs=[leg(moneyness="ITM", label="ITM 1.0%")])]
    assert fv.tide(rows)["net_call"] == 1_700_000
    assert fv.tide(rows, otm_only=True)["net_call"] == 1_000_000
    b = fv.tide_bundle(rows)
    assert b["TSLA"]["otm"]["net_call"] == 1_000_000


def test_index_noise_excluded_from_market_tide_but_ticker_series_kept():
    rows = [order(ticker="SPY", money=1_000_000), order(ticker="SPX", money=80_000_000), order(ticker="NDX", money=5_000_000)]
    b = fv.tide_bundle(rows)
    assert b["ALL"]["all"]["net_call"] == 1_000_000
    assert b["SPX"]["all"]["net_call"] == 80_000_000  # 明确选中 SPX 时仍可看
    assert fv.daily_totals(rows)["net_call"] == 1_000_000
    tops = fv.top_flows(rows)
    assert [x["ticker"] for x in tops["inflow"]] == ["SPY"]


# ---------- 每日记录 ----------
def test_daily_history_atomic_persistence_and_throttle(tmp_path):
    path = tmp_path / "sub" / "daily_market_flow.json"
    h = fv.DailyFlowHistory(path)
    rows = [order(money=2_000_000, side="bull"), order(money=500_000, side="bear")]
    assert h.record("2026-12-23", rows, now=1_000_000.0)
    assert h.record("2026-12-24", rows, now=1_000_100.0)
    doc = json.loads(path.read_text(encoding="utf-8"))
    rec = doc["days"]["2026-12-24"]
    for k in ("date", "net_call", "net_put", "net_flow", "otm_net_call", "otm_net_put", "otm_net_flow", "order_count", "updated_at"):
        assert k in rec
    assert rec["net_flow"] == rec["net_call"] - rec["net_put"]
    assert not list(path.parent.glob(".flow_*"))  # 临时文件已替换
    # 30 秒内不重复写
    changed = rows + [order(money=3_000_000, side="bull")]
    assert h.record("2026-12-24", changed, now=1_000_110.0) is False
    assert h.record("2026-12-24", changed, now=1_000_140.0) is True
    assert [d["date"] for d in h.recent()] == ["2026-12-23", "2026-12-24"]


def test_daily_history_skips_holiday_zero_days_and_bad_dates(tmp_path):
    h = fv.DailyFlowHistory(tmp_path / "daily_market_flow.json")
    assert h.record("2026-12-25", [], now=5.0) is False  # 休市 / 节假日没有单
    assert h.record("演示", [order()], now=5.0) is False
    assert h.record(None, [order()], now=5.0) is False
    assert not (tmp_path / "daily_market_flow.json").exists()
    assert h.recent() == []


def test_history_path_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_WINDOW_FLOW_HISTORY_PATH", str(tmp_path / "x.json"))
    assert fv.history_path(ROOT) == tmp_path / "x.json"
    monkeypatch.delenv("LIVE_WINDOW_FLOW_HISTORY_PATH")
    assert fv.history_path(ROOT) == ROOT / "data" / "live_window" / "daily_market_flow.json"


# ---------- Top 5 ----------
def test_top5_inflow_outflow_ranking():
    rows = []
    for i, t in enumerate(["A", "B", "C", "D", "E", "F"]):
        rows.append(order(ticker=t, money=(i + 1) * 1_000_000, side="bull"))
    for i, t in enumerate(["G", "H", "I", "J", "K", "L"]):
        rows.append(order(ticker=t, money=(i + 1) * 1_000_000, side="bear", legs=[leg(quote_pos="靠近买价", at="BID")]))
    rows.append(order(ticker="A", money=500_000, side="bear", legs=[leg(quote_pos="靠近买价", at="BID")]))
    tops = fv.top_flows(rows)
    assert [x["ticker"] for x in tops["inflow"]] == ["F", "E", "D", "C", "B"]
    assert tops["inflow"][0]["net"] == 6_000_000
    assert [x["ticker"] for x in tops["outflow"]] == ["L", "K", "J", "I", "H"]
    assert tops["outflow"][0]["net"] == -6_000_000
    dark = fv.dark_top([{"ticker": "X", "money": 5, "n": 1, "top_levels": [{"price": 10.5, "usd": 3}]},
                        {"ticker": "Y", "money": 9, "n": 2, "top_levels": []}])
    assert [d["ticker"] for d in dark] == ["Y", "X"] and dark[1]["level"] == 10.5 and dark[0]["level"] is None


# ---------- Gamma Flip ----------
def test_gamma_flip_far_from_spot_is_hidden():
    walls = fv.sanitize_walls({
        "QQQ": {"spot": 680.84, "gamma_flip": 350.0, "call_wall": 700.0, "put_wall": 600.0},
        "SPY": {"spot": 740.23, "gamma_flip": 740.0},
        "GOOGL": {"spot": 292.91, "gamma_flip": 160.0},
    })
    assert walls["QQQ"]["gamma_flip"] is None and walls["QQQ"]["gamma_flip_rejected"] == 350.0
    assert walls["QQQ"]["call_wall"] == 700.0
    assert walls["SPY"]["gamma_flip"] == 740.0
    assert walls["GOOGL"]["gamma_flip"] is None


def test_real_qqq_wall_loaded_from_repo_is_sanitized():
    from quant_lab import live_tape as lt
    raw = lt.load_gex_walls(ROOT).get("QQQ")
    if not raw or raw.get("gamma_flip") is None or not raw.get("spot"):
        pytest.skip("仓库里没有 QQQ 翻转位")
    clean = fv.sanitize_walls({"QQQ": raw})["QQQ"]
    if abs(raw["gamma_flip"] / raw["spot"] - 1) > 0.25:
        assert clean["gamma_flip"] is None
    else:
        assert clean["gamma_flip"] == raw["gamma_flip"]


# ---------- 页面 ----------
def test_html_removed_buttons_and_default_filters():
    for gone in ('id="ultra"', 'id="nobox"', 'id="detail"', 'id="size"', 'id="noidx"', "纯金额≥1000万", "藏借贷</button>", "排除指数"):
        assert gone not in HTML, gone
    for keep in ('id="top"', 'id="act"', 'id="filters"', ">Options<", ">Dark Pool<", ">Crypto<", "仅单腿", "按金额"):
        assert keep in HTML, keep
    assert "const hideBox=true" in HTML and "hideBox&&r.is_box_spread" in HTML
    assert "!pick&&IDX.has" in HTML
    assert "$('noidx')" not in HTML


def test_html_english_rows_four_colors_and_uw_layout():
    assert "function optItem" in HTML and "orow" in HTML
    for word in ("BULL", "BEAR", "NEUT", "'?'"):
        assert word in HTML
    assert "#22c55e" in HTML and "#ef4444" in HTML
    assert "border-left:4px solid var(--bull)" in HTML and "border-left:4px solid var(--bear)" in HTML
    assert "function flowPills" in HTML and " ET" in HTML


def test_html_flow_chart_top5_and_empty_hiding():
    for s in ('id="flow"', "今日分时", "每日记录", 'id="flowotm"', "Net Call", "Net Put", "stroke-dasharray"):
        assert s in HTML, s
    for s in ('id="top5"', "期权净流入 Top 5", "期权净流出 Top 5", "暗池净流入 Top 5", "暗池净流出 Top 5", "jumpTicker"):
        assert s in HTML, s
    assert "box.hidden=!(hasTide||hasDaily)" in HTML
    assert "$('flowdaily').hidden=!hasDaily" in HTML
    assert "box.hidden=!(inn.length||out.length||din.length||dout.length)" in HTML
    assert "const money0=v=>v?money(v):''" in HTML
    assert ".sum').hidden=!otRows.length" in HTML
    assert "$('mkt').hidden=!rows.length" in HTML


def test_html_single_script_no_bom_and_syntax():
    raw = (ROOT / "scripts" / "live_window.html").read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    blocks = re.findall(r"<script>(.*?)<\/script>", HTML, re.S)
    assert len(blocks) == 1
    import shutil
    import subprocess
    if shutil.which("node"):
        p = ROOT / "scripts" / ".lw_check.js"
        try:
            p.write_text(blocks[0], encoding="utf-8")
            subprocess.run(["node", "--check", str(p)], check=True, capture_output=True)
        finally:
            p.unlink(missing_ok=True)


def test_demo_data_endpoint_has_flow_payload(tmp_path, monkeypatch):
    import threading
    import urllib.request
    import live_window as lw
    monkeypatch.setenv("LIVE_WINDOW_FLOW_HISTORY_PATH", str(tmp_path / "hist.json"))
    lw._flow_history.clear()
    src = lw.Demo()
    srv = lw.server(src, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        port = srv.server_port
        req = urllib.request.Request(f"http://127.0.0.1:{port}/data", headers={"Host": f"127.0.0.1:{port}"})
        d = json.loads(urllib.request.urlopen(req, timeout=20).read())
        assert d["options"] and "flow" in d["options"][0]
        assert d["options"][0]["flow"]["badge"] in ("BULL", "BEAR", "NEUT", "?")
        f = d["flow"]
        assert "ALL" in f["tide"] and "top_inflow" in f and "dark_top" in f and f["history"] == []
        assert not (tmp_path / "hist.json").exists()  # 演示模式不写每日记录
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/flow_history", headers={"Host": f"127.0.0.1:{port}"})
        assert json.loads(urllib.request.urlopen(req, timeout=10).read()) == {"history": []}
    finally:
        srv.shutdown()
