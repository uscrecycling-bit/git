"""GB42：Near Ask / Near Bid 连续打分、Stock-Tied → NEUT 并从资金图剔除、次日 OI Change 核验、录制端对齐。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import live_flow_view as fv  # noqa: E402
from quant_lab import option_sides as sides  # noqa: E402
from quant_lab import recorder_nbbo as nbbo  # noqa: E402

HTML = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")
BID, ASK = 1.90, 2.00  # 价差 5.1%，不宽


def leg(right="C", price=2.0, bid=BID, ask=ASK, **kw):
    base = {"symbol": "TSLA270116" + right + "00420000", "right": right, "strike": 420.0, "exp": "2027-01-16",
            "money": 2_400_000.0, "size": 1200, "price": price, "bid": bid, "ask": ask,
            "moneyness": "OTM", "moneyness_label": "OTM 4.2%", "prev_oi": 1000}
    base.update(kw)
    return base


def order(**kw):
    base = {"ticker": "TSLA", "time": "10:00:00", "money": 2_400_000.0, "side": "bull", "lean": "Bullish", "multi": False,
            "name": "单腿看涨", "name_en": "Single Call", "legs": [leg()], "spread_pct": 0.0513, "wide_spread": False}
    base.update(kw)
    return base


def px(pos):
    return BID + pos * (ASK - BID)


# ---------- 1. Near Ask / Near Bid ----------
@pytest.mark.parametrize("price,label", [
    (2.00, "Ask"), (2.03, "Ask"), (1.99, "Near Ask"), (px(0.75), "Near Ask"),
    (px(0.74), "Mid"), (1.95, "Mid"), (px(0.26), "Mid"),
    (px(0.25), "Near Bid"), (1.91, "Near Bid"), (1.90, "Bid"), (1.87, "Bid"),
])
def test_nbbo_continuous_scoring_labels(price, label):
    assert nbbo.nbbo_score(price, BID, ASK)["side_label"] == label


def test_nbbo_pos_value_and_unknown_quotes():
    assert nbbo.nbbo_score(1.975, BID, ASK)["nbbo_pos"] == 0.75
    for bid, ask in ((None, 2.0), (1.9, None), (0, 0), (0, 2.0), (2.0, 2.0)):
        got = nbbo.nbbo_score(1.95, bid, ask)
        assert got["nbbo_pos"] is None and got["side_label"] == ""
    wide = nbbo.nbbo_score(2.0, 1.0, 2.0)  # 价差 66%
    assert wide["wide_spread"] and wide["side_label"] == ""
    assert nbbo.nbbo_score(3.0, BID, ASK)["side_label"] == ""  # 远超盘口：报价已变，不硬分


def test_near_side_direction_by_right():
    assert fv.direction_tier(order(legs=[leg("C", 1.99)])) == "bull"   # Near Ask 买 Call
    assert fv.direction_tier(order(legs=[leg("P", 1.99)])) == "bear"   # Near Ask 买 Put
    assert fv.direction_tier(order(legs=[leg("C", 1.91)])) == "bear"   # Near Bid 卖 Call
    assert fv.direction_tier(order(legs=[leg("P", 1.91)])) == "bull"   # Near Bid 卖 Put
    assert fv.direction_tier(order(legs=[leg("C", 1.95)])) == "unk"    # Mid
    assert fv.direction_tier(order(side="bull", legs=[leg("C", 1.95, bid=None, ask=None)])) == "unk"  # 缺报价


def test_near_band_recovers_and_mid_band_is_unknown():
    # Lee-Ready：高于中间价就是主动买（0.65 → 买 Call → BULL），不再要求贴近盘口 0.75
    assert fv.direction_tier(order(side="bull", legs=[leg("C", px(0.65))])) == "bull"
    # 原来被判 mid 的，只要贴近盘口就按新规则；0.75 以上 Near Ask
    assert fv.direction_tier(order(side="mid", legs=[leg("C", px(0.8))])) == "bull"


def test_wide_spread_single_leg_unknown():
    o = order(legs=[leg("C", 2.0, bid=1.0, ask=2.0)], spread_pct=0.6667, wide_spread=True)
    # 宽价差但成交就在 Ask：主动买 Call → BULL
    assert fv.direction_tier(o) == "bull"
    assert fv.flow_view(o)["side_label"] == "Ask"
    # 宽价差且正好在中间价、没有上一笔成交价 → ?
    m = order(legs=[leg("C", 1.5, bid=1.0, ask=2.0)], spread_pct=0.6667, wide_spread=True)
    assert fv.direction_tier(m) == "unk"


def test_flow_view_exposes_nbbo_fields_and_badges():
    v = fv.flow_view(order(legs=[leg("C", 1.99)]))
    assert v["side_label"] == "Near Ask" and v["near_side"] == "Near Ask"
    assert v["nbbo_pos"] == pytest.approx(0.9)
    assert "Near Ask" in v["exec"] and v["badge"] == "BULL"
    v2 = fv.flow_view(order(legs=[leg("C", 1.91)]))
    assert "Near Bid" in v2["exec"] and v2["badge"] == "BEAR"
    assert "Near Ask" in HTML and "Near Bid" in HTML


def test_multileg_not_scored_by_single_leg_quote():
    spread = order(multi=True, side="bull", name_en="Vertical Call Spread", legs=[leg("C", 1.95), leg("C", 1.95, strike=430.0)])
    v = fv.flow_view(spread)
    assert v["tier"] == "bull" and v["nbbo_pos"] is None and v["side_label"] == ""


# ---------- 2. Stock-Contingent → NEUT ----------
def test_stock_tied_codes_match_official_opra_only():
    assert nbbo.STOCK_TIED_CODES == frozenset({"k", "n", "o", "p", "q", "r", "s"})
    for c in "knopqrs":
        assert nbbo.is_stock_contingent(c)
    for c in ["S", "f", "g", "h", "i", "j", "l", "m", "a", "e", "I", ""]:
        assert not nbbo.is_stock_contingent(c), c
    assert nbbo.is_stock_contingent("f,q")
    assert not nbbo.is_stock_contingent("S,f")


@pytest.mark.parametrize("kw", [
    {"codes": "n"}, {"codes": "q,f"}, {"how": "STOCK-TIED"}, {"cond_tags": ["带股 STOCK-TIED"]},
    {"tag": "带股 STOCK-TIED"}, {"stock_contingent": True},
])
def test_stock_contingent_forced_neut(kw):
    o = order(legs=[leg("C", 2.0)], **kw)  # 成交在 Ask，本来是 BULL
    v = fv.flow_view(o)
    assert v["tier"] == "neut" and v["badge"] == "NEUT"
    assert v["stock_contingent"] is True and "Stock-Tied" in v["tags"]


def test_normal_sweep_and_multileg_not_stock_tied():
    o = order(codes="S", how="SWEEP", legs=[leg("C", 2.0)])
    assert fv.direction_tier(o) == "bull" and not fv.flow_view(o)["stock_contingent"]
    m = order(multi=True, codes="f", side="bear", name_en="Vertical Call Spread", legs=[leg("C"), leg("C", strike=430)])
    assert fv.direction_tier(m) == "bear"


def test_stock_contingent_excluded_from_tide_daily_and_top5():
    rows = [order(time="09:40:00", money=1_000_000, legs=[leg("C", 2.0)]),
            order(time="09:45:00", money=20_000_000, legs=[leg("C", 2.0)], codes="n"),
            order(time="09:50:00", money=500_000, ticker="NVDA", legs=[leg("C", 1.90)])]
    t = fv.tide(rows)
    assert t["net_call"] == 1_000_000 and t["net_put"] == 500_000 and t["order_count"] == 2
    assert fv.daily_totals(rows)["net_call"] == 1_000_000
    tops = fv.top_flows(rows)
    assert tops["inflow"] == [{"ticker": "TSLA", "net": 1_000_000.0}]
    assert [x["ticker"] for x in tops["outflow"]] == ["NVDA"]
    assert "Stock-Tied" in HTML


# ---------- 3. 次日 OI Change ----------
def _snap_order(sym_right="C", strike=420.0, prev_oi=1000, money=2_400_000.0, price=2.0):
    l = leg(sym_right, price, strike=strike, prev_oi=prev_oi, money=money,
            symbol=f"TSLA270116{sym_right}{int(strike * 1000):08d}")
    return order(legs=[l], money=money)


def test_oi_snapshot_persistence_atomic_and_skips_empty(tmp_path):
    path = tmp_path / "sub" / "oi_snapshots.json"
    h = fv.OISnapshotHistory(path)
    assert h.record("演示", [_snap_order()], now=10.0) is False
    assert h.record("2026-12-24", [], now=10.0) is False
    assert h.record("2026-12-24", [order(money=500_000, legs=[leg(money=500_000)])], now=10.0) is False  # 没有 ≥100 万
    assert not path.exists()
    assert h.record("2026-12-24", [_snap_order()], now=10.0) is True
    doc = json.loads(path.read_text(encoding="utf-8"))
    day = doc["days"]["2026-12-24"]
    assert day["contracts"]["TSLA270116C00420000"] == 1000
    assert day["orders"][0]["contract"] == "TSLA 01/16 420C" and day["orders"][0]["money"] == 2_400_000.0
    assert not list(path.parent.glob(".oi_*"))


def test_oi_change_matching_opened_closed_flat(tmp_path):
    h = fv.OISnapshotHistory(tmp_path / "oi.json")
    rows = [_snap_order("C", 420.0, 1000, 2_400_000.0),
            _snap_order("P", 400.0, 3000, 1_500_000.0),
            _snap_order("C", 450.0, 800, 1_200_000.0),
            _snap_order("C", 500.0, 800, 1_100_000.0)]
    assert h.record("2026-12-23", rows, now=1.0, force=True)
    today_oi = {"TSLA270116C00420000": 2850, "TSLA270116P00400000": 2400, "TSLA270116C00450000": 800}  # 500C 今日缺失
    got = fv.verify_oi_change(h.load(), "2026-12-24", today_oi)
    assert got["prior_day"] == "2026-12-23"
    by = {r["symbol"]: r for r in got["rows"]}
    assert by["TSLA270116C00420000"]["status"] == "opened" and by["TSLA270116C00420000"]["oi_change"] == 1850
    assert by["TSLA270116C00420000"]["line"] == "TSLA 01/16 420C · $2.4M · OI +1,850 · Opened"
    assert by["TSLA270116P00400000"]["status"] == "closed" and by["TSLA270116P00400000"]["oi_text"] == "OI -600"
    assert by["TSLA270116C00450000"]["status"] == "flat" and by["TSLA270116C00450000"]["label"] == "Flat"
    assert "TSLA270116C00500000" not in by
    assert [r["money"] for r in got["rows"]] == sorted((r["money"] for r in got["rows"]), reverse=True)


def test_oi_change_empty_when_no_prior_or_no_today_oi(tmp_path):
    h = fv.OISnapshotHistory(tmp_path / "oi.json")
    assert fv.verify_oi_change(h.load(), "2026-12-24", {"X": 1})["rows"] == []
    h.record("2026-12-24", [_snap_order()], now=1.0, force=True)
    assert fv.verify_oi_change(h.load(), "2026-12-24", {"TSLA270116C00420000": 5})["rows"] == []  # 同一天不算次日
    assert fv.verify_oi_change(h.load(), "2026-12-28", {})["rows"] == []  # 今日 prev_oi 还没加载
    assert fv.verify_oi_change(h.load(), "演示", {"TSLA270116C00420000": 5})["rows"] == []
    assert fv.verify_oi_change(h.load(), "2026-12-28", {"TSLA270116C00420000": 1200})["rows"][0]["status"] == "opened"


def test_oi_history_path_env(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_WINDOW_OI_HISTORY_PATH", str(tmp_path / "x.json"))
    assert fv.oi_history_path(ROOT) == tmp_path / "x.json"
    monkeypatch.delenv("LIVE_WINDOW_OI_HISTORY_PATH")
    assert fv.oi_history_path(ROOT) == ROOT / "data" / "live_window" / "oi_snapshots.json"


def test_oi_change_api_and_state_payload(tmp_path, monkeypatch):
    import live_window as lw

    monkeypatch.setenv("LIVE_WINDOW_OI_HISTORY_PATH", str(tmp_path / "oi.json"))
    monkeypatch.setenv("LIVE_WINDOW_FLOW_HISTORY_PATH", str(tmp_path / "flow.json"))
    lw._oi_history.clear()
    demo = lw.Demo()
    assert lw.oi_change_payload(demo)["rows"] == []
    assert not (tmp_path / "oi.json").exists()  # 演示不落盘

    class Tape:
        opt_day = "2026-12-24"
        oi = {"TSLA270116C00420000": 2850}
        orders: list = []
        volume: dict = {}
        recorded_meta: dict = {}

    fv.OISnapshotHistory(tmp_path / "oi.json").record(
        "2026-12-23", [_snap_order()], now=1.0, force=True)
    got = lw.oi_change_payload(Tape(), [])
    assert got["rows"] and got["rows"][0]["label"] == "Opened"
    src = (ROOT / "scripts" / "live_window.py").read_text(encoding="utf-8")
    assert '"/api/oi_change"' in src and '"oi_change": oi_change_payload(source, orders)' in src


def test_html_oi_section_hidden_when_empty():
    assert 'id="oichg" hidden' in HTML
    assert "昨日大单 OI 核验" in HTML
    assert "box.hidden=!rows.length" in HTML
    assert "暂无数据" not in HTML.split('id="oichg"')[1][:400]


# ---------- 4. 录制端对齐 ----------
def _recorder(tmp_path):
    import option_side_recorder as rec
    return rec, rec.Recorder(tmp_path / "sides.enc")


def test_recorder_meta_has_nbbo_and_stock_fields(tmp_path):
    rec, r = _recorder(tmp_path)
    sym = "TSLA270116C00420000"
    k = sides.key(sym, 1_000, 1.99, 1200)
    r.codes[k] = "n"
    r._store(sym, 1_000, 1.99, 1200, [BID, ASK, 900], "成交前", "live")
    m = r.meta[k]
    assert m["near_side"] == "Near Ask" and m["side_label"] == "Near Ask"
    assert m["nbbo_pos"] == pytest.approx(0.9)
    assert m["codes"] == "n" and m["stock_contingent"] is True and m["nbbo_lean"] == "neut"
    assert m["quote_source"] == "live" and "prev_oi" in m and "cum_vol" in m  # 旧字段保留
    k2 = sides.key(sym, 2_000, 1.91, 1200)
    r.codes[k2] = "S"
    r._store(sym, 2_000, 1.91, 1200, [BID, ASK, 1900], "成交前", "live")
    assert r.meta[k2]["near_side"] == "Near Bid" and r.meta[k2]["stock_contingent"] is False
    assert r.meta[k2]["nbbo_lean"] == "bear"
    k3 = sides.key(sym, 3_000, 1.95, 1200)
    r._store_missing(sym, 3_000, 1.95, 1200)
    assert r.meta[k3]["near_side"] == "" and r.meta[k3]["nbbo_pos"] is None
    put = "TSLA270116P00420000"
    k4 = sides.key(put, 4_000, 1.99, 1200)
    r._store(put, 4_000, 1.99, 1200, [BID, ASK, 3900], "成交前", "live")
    assert r.meta[k4]["nbbo_lean"] == "bear"


def test_recorder_saved_state_has_prev_oi_snapshot_and_old_readers_work(tmp_path, monkeypatch):
    # Synthetic encryption key only: these are offline serialization tests.
    monkeypatch.setenv("APCA_API_SECRET_KEY", "synthetic-offline-test-key")
    rec, r = _recorder(tmp_path)
    sym = "TSLA270116C00420000"
    r.oi.oi = {sym: 1500}
    r.oi.loaded_day = "2026-12-24"
    r._store(sym, 1_000, 2.0, 1200, [BID, ASK, 900], "成交前", "live")
    r.save()
    got = sides.unseal((tmp_path / "sides.enc").read_bytes())
    assert got["prev_oi"] == {sym: 1500} and got["prev_oi_day"] == "2026-12-24"
    assert set(got) >= {"quotes", "spans", "market", "meta", "cum_vol"}
    assert got["quotes"][sides.key(sym, 1_000, 2.0, 1200)] == [BID, ASK, 900]
    # 重启续录：条件码表能恢复
    r.codes["abc"] = "q"
    r.save()
    r2 = rec.Recorder(tmp_path / "sides.enc")
    assert r2.codes.get("abc") == "q"


def test_recorder_reads_old_sides_file_without_new_keys(tmp_path, monkeypatch):
    # Synthetic encryption key only: these are offline serialization tests.
    monkeypatch.setenv("APCA_API_SECRET_KEY", "synthetic-offline-test-key")
    rec, _ = _recorder(tmp_path)
    old = {"quotes": {"k": [1.0, 1.1, 5]}, "spans": [[1, 2]], "market": []}
    (tmp_path / "old.enc").write_bytes(sides.seal(old))
    r = rec.Recorder(tmp_path / "old.enc")
    assert r.quotes == {"k": [1.0, 1.1, 5]} and r.codes == {} and r.meta == {}


def test_recorder_codes_text_preserves_case():
    import option_side_recorder as rec
    assert rec.codes_text(["S"]) == "S"
    assert rec.codes_text("s") == "s"
    assert rec.codes_text(None) == ""
    assert nbbo.is_stock_contingent(rec.codes_text(["s"])) and not nbbo.is_stock_contingent(rec.codes_text(["S"]))
