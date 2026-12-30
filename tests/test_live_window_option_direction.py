"""期权单腿方向：Lee-Ready 主动性（中间价两侧）+ tick 规则兜底，映射到四档 BULL / BEAR / NEUT / ?。"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import live_flow_view as fv  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402

HTML = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")


NS = 10_000_000_000
Q_NS = NS - 80_000_000


def leg(right="C", price=2.0, bid=1.90, ask=2.00, **kw):
    base = {"symbol": "TSLA270116" + right + "00420000", "right": right, "strike": 420.0, "exp": "2027-01-16",
            "money": 2_400_000.0, "size": 1200, "price": price, "bid": bid, "ask": ask, "moneyness": "OTM",
            "ns": NS, "quote_ts": Q_NS}
    base.update(kw)
    return base


def order(**kw):
    base = {"ticker": "TSLA", "time": "10:00:00", "money": 2_400_000.0, "side": "unk", "lean": "Unclear", "multi": False,
            "name": "单腿看涨", "name_en": "Single Call", "legs": [leg()], "spread_pct": 0.0513, "wide_spread": False,
            "ns": NS}
    base.update(kw)
    return base


def px(pos, bid=1.90, ask=2.00):
    return bid + pos * (ask - bid)


# ---------- 中间价两侧 → 方向（原来 0.25–0.75 一律 ?）----------
@pytest.mark.parametrize("right,pos,tier", [
    ("C", 0.7222, "bull"),   # 买 Call
    ("P", 0.7222, "bear"),   # 买 Put
    ("C", 0.28, "bear"),     # 卖 Call
    ("P", 0.28, "bull"),     # 卖 Put
    ("C", 0.60, "bull"),     # 0.60 边界属于卖价一侧（OCIM：0.40 < AT < 0.60 才是 MID）
    ("C", 0.40, "bear"),     # 0.40 边界属于买价一侧
    ("P", 0.40, "bull"),
    ("P", 0.60, "bear"),
])
def test_between_mid_and_near_band_gets_direction(right, pos, tier):
    o = order(legs=[leg(right, px(pos))])
    assert fv.direction_tier(o) == tier
    assert fv.flow_view(o)["badge"] == fv.TIER_BADGE[tier]


def test_labels_follow_lee_ready():
    assert fv.flow_view(order(legs=[leg("C", px(0.65))]))["side_label"] == "Near Ask"
    assert fv.flow_view(order(legs=[leg("C", px(0.35))]))["side_label"] == "Near Bid"
    assert fv.flow_view(order(legs=[leg("C", 2.0)]))["side_label"] == "Ask"
    assert fv.flow_view(order(legs=[leg("C", 1.90)]))["side_label"] == "Bid"
    assert fv.flow_view(order(legs=[leg("C", 1.95)]))["side_label"] == "Mid"


def test_exact_midpoint_without_prev_is_unknown():
    assert fv.direction_tier(order(side="bull", legs=[leg("C", 1.95)])) == "unk"


# ---------- tick 规则只作备注，不能变成 BULL / BEAR ----------
@pytest.mark.parametrize("right,prev,label", [
    ("C", 1.90, "Mid"),
    ("C", 1.99, "Mid"),
    ("P", 1.90, "Mid"),
    ("P", 1.99, "Mid"),
])
def test_exact_midpoint_tick_is_note_only(right, prev, label):
    v = fv.flow_view(order(legs=[leg(right, 1.95, prev=prev)]))
    assert v["tier"] == "unk" and v["side_label"] == label


def test_missing_quote_is_unknown_even_with_tick():
    assert fv.direction_tier(order(legs=[leg("C", 5.0, bid=None, ask=None, prev=4.8, quote_ts=None)])) == "unk"
    assert fv.direction_tier(order(legs=[leg("P", 5.0, bid=None, ask=None, prev=4.8, quote_ts=None)])) == "unk"
    assert fv.direction_tier(order(legs=[leg("C", 5.0, bid=None, ask=None, prev=5.2, quote_ts=None)])) == "unk"
    assert fv.direction_tier(order(legs=[leg("P", 5.0, bid=None, ask=None, prev=5.2, quote_ts=None)])) == "unk"
    assert fv.direction_tier(order(side="bull", ocim_direction="BULL", legs=[leg("C", 5.0, bid=None, ask=None, quote_ts=None)])) == "unk"
    note = fv.option_aggressor(leg("C", 5.0, bid=None, ask=None, prev=4.8, quote_ts=None))
    assert note["aggressor"] is None and note["label"] == "Tick+"


def test_zero_bid_quote():
    # bid = 0、ask > 0 是真实盘口：成交在 Ask → 主动买。空买价仍是没有报价。
    assert fv.direction_tier(order(legs=[leg("C", 0.05, bid=0.0, ask=0.05)])) == "bull"
    assert fv.direction_tier(order(legs=[leg("P", 0.05, bid=0.0, ask=0.05)])) == "bear"
    assert fv.direction_tier(order(legs=[leg("C", 0.05, bid=None, ask=0.05)])) == "unk"
    # 未到 Ask 时 tick 只作备注，不定向
    assert fv.direction_tier(order(legs=[leg("C", 0.03, bid=0.0, ask=0.05)])) == "bull"
    assert fv.direction_tier(order(legs=[leg("C", 0.03, bid=0.0, ask=0.05, prev=0.02)])) == "bull"
    assert fv.direction_tier(order(legs=[leg("C", 0.01, bid=0.0, ask=0.05, prev=0.02)])) == "bear"


def test_stale_and_after_trade_quotes_are_unknown():
    stale = leg("C", 2.0, quote_ts=NS - 2_000_000_000)
    after = leg("C", 2.0, quote_ts=NS + 1)
    assert fv.direction_tier(order(legs=[stale], ocim_direction="BULL", side="bull")) == "unk"
    assert fv.direction_tier(order(legs=[after], ocim_direction="BULL", side="bull")) == "unk"


def test_far_outside_nbbo_uses_tick_not_quote():
    # 远超盘口（> 半个价差）：报价多半已变，不按盘口硬分；tick 也不能定向
    far = leg("C", 3.0, bid=1.90, ask=2.00)
    assert fv.direction_tier(order(legs=[far])) == "unk"
    assert fv.direction_tier(order(legs=[far | {"prev": 2.8}])) == "unk"
    assert fv.direction_tier(order(legs=[far | {"prev": 3.2}])) == "unk"
    # 半个价差以内的超出盘口仍按盘口
    assert fv.direction_tier(order(legs=[leg("C", 2.04)])) == "bull"
    assert fv.direction_tier(order(legs=[leg("P", 1.86)])) == "bull"


def test_prev_equal_price_is_not_a_tick():
    assert fv.direction_tier(order(legs=[leg("C", 1.95, prev=1.95)])) == "unk"


# ---------- 保持不变的规则 ----------
def test_stock_tied_still_neut_and_box_still_unknown():
    assert fv.direction_tier(order(legs=[leg("C", px(0.65))], codes="n")) == "neut"
    box = order(multi=True, side="combo", lean="Neutral", name_en="Box Spread", is_box_spread=True,
                legs=[leg("C"), leg("P")])
    assert fv.direction_tier(box) == "unk"


def test_multileg_keeps_structure_direction():
    spread = order(multi=True, side="bear", lean="Bearish", name_en="Vertical Call Spread",
                   legs=[leg("C", px(0.65)), leg("C", px(0.65), strike=430.0)])
    assert fv.direction_tier(spread) == "bear"
    unclear = order(multi=True, side="combo", lean="Unclear", name_en="Vertical Call Spread",
                    legs=[leg("C", 2.0), leg("C", 1.9, strike=430.0)])
    assert fv.direction_tier(unclear) == "unk"


def test_four_tier_badges_unchanged():
    assert fv.TIER_BADGE == {"bull": "BULL", "bear": "BEAR", "neut": "NEUT", "unk": "?"}


def test_detail_card_uses_same_tier_as_list():
    assert "const ctier=tierOf(c);" in HTML
    src = (ROOT / "scripts" / "live_window.py").read_text(encoding="utf-8")
    assert 'card = card | {"flow": fv.flow_view(card)}' in src


# ---------- 窗口记录期权成交，给 tick 规则提供上一笔不同成交价 ----------
def test_tape_tracks_previous_option_print():
    tape = lt.Tape([])
    sym = "TSLA270116C00420000"
    tape._note_opt_print(sym, 1_000, 5.0)
    tape._note_opt_print(sym, 2_000, 5.0)
    tape._note_opt_print(sym, 3_000, 5.2)
    assert tape.prev_opt_price(sym, 3_000, 5.2) == 5.0
    assert tape.prev_opt_price(sym, 2_500, 5.0) is None
    assert tape.prev_opt_price(sym, 4_000, 5.2) == 5.0
    assert tape.prev_opt_price("OTHER", 4_000, 5.2) is None
    tape.reset_option(None, None)
    assert tape.prev_opt_price(sym, 4_000, 5.2) is None


def test_slim_order_carries_prev():
    o = {"id": 1, "ns": 10, "time": "10:00:00", "ticker": "TSLA", "name": "Call", "lean": "Unclear", "side": "mid",
         "multi": False, "money": 2_400_000.0, "ultra": False, "how": "",
         "legs": [{"symbol": "TSLA270116C00420000", "right": "C", "strike": 420.0, "exp": "2027-01-16", "size": 1200,
                  "money": 2_400_000.0, "act": 0, "at": "MID", "prev": 1.9}],
         "quotes": {"TSLA270116C00420000": [1.9, 2.0, None]}}
    slim = lt.slim_order(o)
    assert slim["legs"][0]["prev"] == 1.9
