"""暗池买卖方向修复：标准 Lee-Ready（报价测试 → 中间价 → tick 规则），每日 CSV 桥接与实时覆盖。"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import darkpool_direction as dd  # noqa: E402
from quant_lab import live_flow_view as fv  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402

NY = "America/New_York"
BID, ASK = 99.90, 100.10  # 中间价 100.00


def dp(price, bid=BID, ask=ASK, **kw):
    row = {"ticker": "TSLA", "time": "10:00:00", "price": price, "size": 20000, "money": price * 20000,
           "q": (bid, ask) if bid is not None or ask is not None else None, "conditions": ["@"]}
    row.update(kw)
    return row


# ---------- 报价测试 ----------
@pytest.mark.parametrize("price,direction,label", [
    (100.10, "buy", "Ask"), (100.25, "buy", "Ask"),
    (99.90, "sell", "Bid"), (99.80, "sell", "Bid"),
    (100.06, "buy", "Near Ask"),   # 价差上半区
    (99.94, "sell", "Near Bid"),   # 价差下半区
])
def test_quote_test(price, direction, label):
    got = fv.dark_side(dp(price))
    assert (got["dir"], got["label"]) == (direction, label)


def test_bid_equals_100_boundary():
    assert fv.dark_side(dp(99.90))["label"] == "Bid"


# ---------- 正好中间价 → tick 规则 ----------
def test_exact_midpoint_uses_tick_test():
    up = fv.dark_side(dp(100.00, prev=99.95))
    dn = fv.dark_side(dp(100.00, prev=100.05))
    assert (up["dir"], up["badge"], up["label"]) == ("buy", "BUY", "Tick+")
    assert (dn["dir"], dn["badge"], dn["label"]) == ("sell", "SELL", "Tick-")


def test_exact_midpoint_without_prev_is_unknown():
    got = fv.dark_side(dp(100.00))
    assert (got["dir"], got["badge"], got["label"]) == ("unk", "?", "Mid")


def test_zero_tick_continuation_prev_is_previous_different_price():
    tape = lt.Tape(["TSLA"])
    base = 1_000_000_000
    for i, p in enumerate([99.90, 99.90, 100.00, 100.00]):
        tape._note_print("TSLA", base + i, p)
    # 第二笔 100.00 是零涨跌，参照仍是上一个不同价 99.90 → 上涨延续
    assert tape.prev_different_price("TSLA", base + 3, 100.00) == 99.90
    assert tape.prev_different_price("TSLA", base + 2, 100.00) == 99.90
    assert tape.prev_different_price("TSLA", base, 99.90) is None


def test_prev_price_is_time_ordered_despite_late_arrival():
    tape = lt.Tape(["TSLA"])
    tape._note_print("TSLA", 30, 101.0)
    tape._note_print("TSLA", 10, 99.0)
    tape._note_print("TSLA", 20, 100.0)  # 晚到的补报
    tape._note_print("TSLA", 20, 100.0)  # 分页重叠重复
    assert tape.prev_different_price("TSLA", 30, 101.0) == 100.0
    assert tape.prev_different_price("TSLA", 20, 100.0) == 99.0


# ---------- 报价缺失 → tick 规则 ----------
@pytest.mark.parametrize("bid,ask", [(None, None), (0, 0), (100.2, 100.0)])
def test_missing_quote_uses_tick_test(bid, ask):
    assert fv.dark_side(dp(100.0, bid, ask, prev=99.5))["label"] == "Tick+"
    assert fv.dark_side(dp(100.0, bid, ask, prev=100.5))["label"] == "Tick-"
    got = fv.dark_side(dp(100.0, bid, ask))
    assert got["dir"] == "unk" and got["badge"] == "?"


def test_tick_equal_prev_is_unknown():
    assert fv.dark_side(dp(100.0, None, None, prev=100.0))["dir"] == "unk"


def test_archive_tick_side_only_when_quote_and_prev_cannot_classify():
    assert fv.dark_side(dp(100.00, tick_side="bear"))["label"] == "Tick-"
    assert fv.dark_side(dp(100.00, prev=99.0, tick_side="bear"))["label"] == "Tick+"  # 自己的 prev 优先
    assert fv.dark_side(dp(100.10, tick_side="bear"))["label"] == "Ask"  # 报价测试优先
    assert fv.dark_side(dp(100.00, side="bull"))["dir"] == "unk"  # 普通 side 不当依据


def test_delayed_uses_tick_and_is_flagged():
    got = fv.dark_side(dp(100.00, prev=99.0, conditions=["@", "Z"]))
    assert got["dir"] == "buy" and got["badge"] == "BUY" and got["label"] == "Tick+" and got["delayed"]
    unk = fv.dark_side(dp(100.00, conditions=["@", "Z"]))  # 中间价且无上一笔：延迟单允许 ? + Delayed
    assert unk["dir"] == "unk" and unk["delayed"]


def test_slim_dark_passes_prev_and_tick_side():
    s = lt.slim_dark({"id": 1, "time": "10:00:00", "ticker": "TSLA", "price": 100.0, "size": 20000, "money": 2e6,
                      "when": "", "side": "unk", "ultra": False, "q": (BID, ASK), "prev": 99.5, "tick_side": None})
    assert s["prev"] == 99.5
    assert fv.dark_side(s)["label"] == "Tick+"


def test_refresh_dark_prev_after_backfill():
    tape = lt.Tape(["TSLA"])
    tape.dark.add([(("TSLA", 50, 100.0, 20000.0), {"ns": 50, "time": "10:00:00", "ticker": "TSLA", "price": 100.0,
                                                   "size": 20000.0, "money": 2e6, "when": "", "side": "unk",
                                                   "prev": None, "ultra": False, "q": (BID, ASK)})])
    tape.refresh_dark_prev()
    assert tape.dark.all()[0]["prev"] is None
    tape._note_print("TSLA", 40, 99.8)  # 之后补到更早的成交
    tape.refresh_dark_prev()
    assert tape.dark.all()[0]["prev"] == 99.8


def test_html_shows_tick_labels():
    html = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")
    assert "DARKB={buy:'BUY',sell:'SELL',mid:'MID',unk:'?'}" in html
    assert "function darkDir(r)" in html


# ---------- 每日 direction_daily.csv：Lee-Ready ----------
def ts(s):
    return pd.Timestamp(f"2026-12-18 {s}", tz=NY)


def frame(rows, cols):
    d = pd.DataFrame(rows, columns=["time", *cols])
    d.index = pd.DatetimeIndex([ts(x) for x in d.pop("time")])
    return d


def test_daily_lee_ready_midpoint_halves_and_tick():
    trades = frame([("09:59:59", 99.95, 100, "Q"),          # 场内，作为上一笔
                    ("10:00:01", 100.06, 100, "D"),          # 上半区 → buy
                    ("10:00:02", 99.94, 100, "D"),           # 下半区 → sell
                    ("10:00:03", 100.00, 100, "D"),          # 中间价，上一笔 99.94 → tick 买
                    ("10:00:04", 100.10, 100, "D")], ["price", "size", "exchange"])
    trades["conditions"] = [["@"]] * len(trades)
    allt = dd.attach_prev_price(trades)
    off = allt[allt["exchange"] == "D"]
    q = frame([(f"10:00:0{i}.9", BID, ASK) for i in range(0, 4)], ["bid", "ask"])  # 每笔成交前 0.5 秒的报价
    m = dd.lee_ready(dd.match_quotes(off, q))
    assert list(m["side"]) == ["buy", "sell", "buy", "buy"]
    assert list(m["method"]) == ["quote", "quote", "tick", "quote"]
    s = dd.daily_summary(m, "2026-12-18", "TSLA")
    assert s["unknown_notional"] == 0
    assert s["estimated_buy_notional"] + s["estimated_sell_notional"] == pytest.approx(s["off_notional"])


def test_daily_quote_at_same_timestamp_is_not_used():
    trades = frame([("10:00:01", 100.10, 100)], ["price", "size"])
    q = frame([("10:00:00", 100.20, 100.30), ("10:00:01", BID, ASK)], ["bid", "ask"])
    m = dd.match_quotes(trades, q, max_age_s=5)
    assert m["bid"].iloc[0] == 100.20  # 同一时刻的报价不用，取严格更早的


def test_daily_stale_quote_falls_back_to_tick():
    trades = frame([("09:50:00", 99.0, 1), ("10:00:05", 100.0, 1)], ["price", "size"])
    allt = dd.attach_prev_price(trades)
    q = frame([("09:00:00", BID, ASK)], ["bid", "ask"])
    m = dd.lee_ready(dd.match_quotes(allt.iloc[[1]], q, max_age_s=1))
    assert m["side"].iloc[0] == "buy" and m["method"].iloc[0] == "tick"


def test_daily_unclassifiable_stays_unknown():
    trades = frame([("10:00:05", 100.0, 1)], ["price", "size"])
    allt = dd.attach_prev_price(trades)
    m = dd.lee_ready(dd.match_quotes(allt, frame([], ["bid", "ask"])))
    assert m["side"].iloc[0] == "unknown"


# ---------- 每日记录桥接 + 实时覆盖 ----------
def test_direction_csv_bridge_and_live_override(tmp_path):
    d = tmp_path / "data" / "darkpool"
    d.mkdir(parents=True)
    (d / "direction_daily.csv").write_text(
        "session_date,ticker,estimated_buy_notional,estimated_sell_notional,complete,quality_status\n"
        "2026-12-17,TSLA,300,100,True,ok\n"
        "2026-12-17,NVDA,200,250,True,ok\n"
        "2026-12-18,TSLA,50,80,True,ok\n", encoding="utf-8")
    base = fv.repo_dark_daily(tmp_path)
    assert base["2026-12-17"]["dark_buy"] == 500 and base["2026-12-17"]["dark_sell"] == 350
    assert base["2026-12-17"]["net_flow"] == 150
    live = [{"date": "2026-12-18", "dark_buy": 9.0, "dark_sell": 1.0, "net_flow": 8.0},
            {"date": "2026-12-21", "dark_buy": 5.0, "dark_sell": 7.0, "net_flow": -2.0}]
    merged = fv.merge_daily_history(base, live)
    assert [r["date"] for r in merged] == ["2026-12-17", "2026-12-18", "2026-12-21"]
    assert merged[0]["source"] == "repo_csv"
    assert merged[1]["dark_buy"] == 9.0 and merged[1]["source"] == "live"  # 同一天以实时为准
    assert merged[2]["net_flow"] == -2.0


def test_repo_direction_csv_columns_present():
    base = fv.repo_dark_daily(ROOT)
    assert base and all(v["dark_buy"] >= 0 and v["dark_sell"] >= 0 for v in base.values())


# ---------- 暗池 UI：正常单只显示 BUY / SELL；延迟单保留并标 Delayed；只算 >= $1M ----------
def test_normal_unclassified_hidden_delayed_kept():
    normal_unk = dp(100.00, money=2e6)
    delayed_unk = dp(100.00, money=2e6, conditions=["@", "Z"])
    buy = dp(100.10, money=2e6)
    small = dp(100.10, money=5e5)
    assert fv.dark_row_visible(normal_unk)
    assert fv.dark_row_visible(delayed_unk)
    assert fv.dark_row_visible(buy)
    assert not fv.dark_row_visible(small)


def test_display_totals_use_lee_ready_and_1m_floor():
    rows = [dp(100.10, money=3e6),
            dp(99.90, money=2e6),
            dp(100.00, money=4e6),
            dp(100.00, money=1e6, conditions=["L"]),
            dp(100.10, money=9e5)]
    out = fv.dark_display_totals(rows, [{"ticker": "TSLA", "top_levels": [{"price": 100.0}]}])
    assert len(out) == 1
    b = out[0]
    assert b["bull"] == 3e6 and b["bear"] == 2e6 and b["mid"] == 5e6 and b["n"] == 4
    assert b["top_levels"] == [{"price": 100.0}]


def test_flow_chart_ignores_prints_below_1m():
    s = fv.dark_tide_bundle([dp(100.10, money=2e6), dp(99.90, money=5e5)])["ALL"]
    assert s["dark_buy"] == 2e6 and s["dark_sell"] == 0 and s["print_count"] == 1


def test_html_dark_list_filters_and_no_unknown_total_column():
    html = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")
    assert "darkDir(r)!=='unk'||!!(r.dark||{}).delayed" not in html
    assert "d-mid" in html and "价差外" in html
    assert "MID" in html
    assert "异常大单" in html and "总额" in html and 'tbody id="dt"' in html
    assert "money0(b.mid+b.unk+(b.combo||0))" not in html.split("const totDark=")[1].split("function darkRows")[0]


def test_daily_direction_only_counts_prints_at_least_1m():
    assert dd.MIN_NOTIONAL == 1_000_000.0
    trades = frame([("10:00:00", 100.0, 20_000, "D"),
                    ("10:00:01", 100.0, 10_000, "D"),
                    ("10:00:02", 100.0, 9_999, "D"),
                    ("10:00:03", 100.0, 50_000, "Q")],
                   ["price", "size", "exchange"])
    trades["direction_eligible"] = True
    trades["off_exchange"] = trades["exchange"] == "D"
    off = dd.eligible_off_exchange(trades)
    assert list(off["size"]) == [20_000, 10_000]
    assert len(dd.eligible_off_exchange(trades, min_notional=0)) == 3


def test_bridge_uses_block_columns_when_present(tmp_path):
    d = tmp_path / "data" / "darkpool"
    d.mkdir(parents=True)
    (d / "direction_daily.csv").write_text(
        "session_date,ticker,estimated_buy_notional,estimated_sell_notional,block_buy_notional,block_sell_notional,complete,quality_status\n"
        "2026-12-18,TSLA,5000,4000,300,100,True,ok\n"
        "2026-12-18,NVDA,9000,9000,200,250,True,ok\n", encoding="utf-8")
    out = fv.repo_dark_daily(tmp_path)
    assert out["2026-12-18"]["dark_buy"] == 500 and out["2026-12-18"]["dark_sell"] == 350
