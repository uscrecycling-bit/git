
"""实时大单窗口：英文期权单格式、四档方向、Net Call / Net Put 潮汐、每日资金记录、Top 5。

只做展示层计算，不改任何研究模块。输入是 live_tape.slim_order 的结果（带逐腿 moneyness、spread、报价位置）。
"""
from __future__ import annotations

import json
from collections import defaultdict
import os
import re
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

from quant_lab import live_monitor as lm
from quant_lab import recorder_nbbo as nbbo

WIDE = 0.15
FLIP_MAX_DEV = 0.25  # Gamma Flip 离现价超过 25% 视为不可信（例如 QQQ 350 vs 现价 681）
HISTORY_KEEP = 60
HISTORY_SHOW = 20
WRITE_EVERY = 30.0

INDEX_NOISE = frozenset({"SPX", "SPXW", "VIX", "VIXW", "NDX", "NDXP", "RUT", "RUTW", "XSP"})
NEUTRAL_WORDS = ("STRADDLE", "STRANGLE", "CONDOR", "BUTTERFLY", "CALENDAR", "IRON")
STRATEGY_EN = {
    "Vertical Call Spread": "Call Spread", "Vertical Put Spread": "Put Spread",
    "Straddle or Synthetic": "Straddle / Synthetic", "Strangle or Risk Reversal": "Strangle / Risk Reversal",
    "Synthetic": "Synthetic Stock", "Box (financing)": "Box Spread",
    "Roll / Straddle Calendar": "Straddle Roll", "Combo leg (others not seen)": "Combo Leg",
}


def _text(o: dict) -> str:
    return " ".join(str(o.get(k) or "") for k in ("name", "name_en", "ocim_structure")).upper()


def is_box(o: dict) -> bool:
    if o.get("is_box_spread"):
        return True
    t = _text(o)
    return "BOX" in t or "箱式" in t or "借贷" in t


def stock_contingent(o: dict) -> bool:
    """带股票的期权单（OPRA stock/options 多腿条件码 k/n/o/p/q/r/s，或 STOCK-TIED 标签）。"""
    if o.get("stock_contingent"):
        return True
    legs = o.get("legs") or []
    codes = [o.get("codes")] + [l.get("codes") for l in legs]
    texts = [o.get("how"), o.get("tag"), o.get("cond_tags")]
    for l in legs:
        texts += [l.get("how"), l.get("cond_tags")]
    for c in codes:
        if nbbo.split_codes(c) & nbbo.STOCK_TIED_CODES:
            return True
    return nbbo.is_stock_contingent(None, *texts)


def _legacy_label(l: dict) -> str:
    """没有盘口字段的旧格式行：沿用原来的中文位置文字。"""
    qp, at = str(l.get("quote_pos") or ""), str(l.get("at") or "")
    if qp == "靠近卖价":
        return "Ask" if at == "ASK" else "Near Ask"
    if qp == "靠近买价":
        return "Bid" if at == "BID" else "Near Bid"
    if qp == "高过卖价":
        return "Ask"
    if qp in ("低于买价", "低过买价"):
        return "Bid"
    if qp == "中间":
        return "Mid"
    return {"ASK": "Ask", "BID": "Bid", "MID": "Mid"}.get(at, "")


def nbbo_fields(o: dict) -> dict:
    """单腿单的 NBBO 位置与 Lee-Ready 主动性标签；多腿单不按单腿盘口打分（返回空）。

    side_label ∈ Ask / Near Ask / Bid / Near Bid / Tick+ / Tick- / Mid / ""。
    主动性按 #401：位置 ≥ 60% = 主动买，≤ 40% = 主动卖，中间不定向。
    没有成交前 0–1.5 秒有效报价时，tick 只作备注，方向保持不明。
    """
    legs = o.get("legs") or []
    if not legs or o.get("multi") or len(legs) != 1:
        return {"nbbo_pos": None, "side_label": ""}
    l = dict(legs[0])
    if l.get("ns") is None:
        l["ns"] = o.get("ns")
    if l.get("quote_ts") is None:
        quotes = (o.get("quotes") or {}).get(l.get("symbol"))
        if isinstance(quotes, (list, tuple)) and len(quotes) > 2:
            l["quote_ts"] = quotes[2]
        elif o.get("quote_ts") is not None:
            l["quote_ts"] = o.get("quote_ts")
        if l.get("bid") is None and o.get("bid") is not None:
            l["bid"] = o.get("bid")
        if l.get("ask") is None and o.get("ask") is not None:
            l["ask"] = o.get("ask")
    if l.get("price") is not None and ("bid" in l or "ask" in l):
        got = option_aggressor(l)
        return {"nbbo_pos": got["nbbo_pos"], "side_label": got["label"]}
    return {"nbbo_pos": None, "side_label": ""}


LEE_OUTSIDE_POS = 1.0  # #401：超出买卖价一个价差以上，报价和成交对不上


def option_aggressor(l: dict) -> dict:
    """单腿期权成交的主动性（Lee-Ready）：aggressor ∈ buy / sell / None。

    1. 报价测试：有效盘口（bid >= 0、ask > bid）、报价时间不晚于成交、且成交前 0–1.5 秒内
       位置 = (成交价 − 买价) ÷ (卖价 − 买价)，按 #401：
       - ≥ 60% → buy（price >= ask 记 Ask，否则 Near Ask）
       - ≤ 40% → sell（price <= bid 记 Bid，否则 Near Bid）
       - 40%–60% 之间 → Mid（tick 只作备注）
       超出买卖价一个价差以上 → 方向不明。
    2. 没有上述有效报价：方向不明。tick 规则只作备注（Tick+ / Tick-），不能变成买或卖。
    3. 报价晚于成交一律不算。
    """
    price, bid, ask = _fnum(l.get("price")), _fnum(l.get("bid")), _fnum(l.get("ask"))
    q_ns = l.get("quote_ts", l.get("quote_ts_ns", l.get("q_ns")))
    trade_ns = l.get("ns", l.get("execution_ts"))
    pos = None
    at_mid = False
    aggressor, label = None, ""
    quote_ok = False
    if bid is not None and ask is not None and bid >= 0 and ask > bid:
        if q_ns is None or trade_ns is None:
            quote_ok = False
        else:
            try:
                from quant_lab.live_nbbo import quote_valid_for_direction
                quote_ok = quote_valid_for_direction(bid, ask, q_ns, trade_ns)
            except Exception:
                quote_ok = False
    if quote_ok and price is not None:
        pos = (price - bid) / (ask - bid)
        if -LEE_OUTSIDE_POS <= pos <= 1 + LEE_OUTSIDE_POS:
            if pos >= 0.60 - 1e-12:
                aggressor, label = "buy", ("Ask" if price >= ask - 1e-9 else "Near Ask")
            elif pos <= 0.40 + 1e-12:
                aggressor, label = "sell", ("Bid" if price <= bid + 1e-9 else "Near Bid")
            else:
                at_mid = True
    tick_note = ""
    prev = _fnum(l.get("prev"))
    if prev is None:
        prev = _fnum(l.get("prev_price"))
    if price is not None and prev is not None and prev > 0 and abs(price - prev) > 1e-9:
        tick_note = "Tick+" if price > prev else "Tick-"
    if aggressor is None and at_mid:
        label = "Mid"
    elif aggressor is None and tick_note:
        label = tick_note  # note only; aggressor stays None so direction stays ?
    sp = None
    if bid is not None and ask is not None and bid >= 0 and ask > bid:
        sp = (ask - bid) / ((ask + bid) / 2)
    return {"aggressor": aggressor, "label": label, "nbbo_pos": None if pos is None else round(pos, 4),
            "spread_pct": None if sp is None else round(sp, 4), "tick_note": tick_note}


def direction_tier(o: dict) -> str:
    """四档：bull / bear / neut（中性策略）/ unk（方向不明，页面打 ?）。

    带股票的单（Stock-Tied）方向不明，与 classify_single_leg 一致。单腿单按 #401：主动买 Call / 主动卖 Put = BULL，
    主动买 Put / 主动卖 Call = BEAR。没有成交前 0–1.5 秒有效报价 = ?。tick 规则只作备注。
    已知不赌涨跌的组合结构保持原来的 NEUT。
    """
    if stock_contingent(o):
        return "unk"
    if is_box(o):
        return "unk"
    ocim_dir = str(o.get("ocim_direction") or "").upper()
    if ocim_dir == "NEUT":
        return "neut"
    lean = str(o.get("lean") or "")
    text = _text(o)
    if o.get("side") == "pin" or lean in ("Neutral", "Long vol", "Short vol", "Pin at middle", "Away from middle"):
        return "neut"
    if o.get("multi") and any(w in text for w in NEUTRAL_WORDS) and o.get("side") not in ("mid", "unk") and lean not in ("Unclear", ""):
        return "neut"
    try:
        from quant_lab.live_tape import order_has_valid_quote_evidence
        has_quote = order_has_valid_quote_evidence(o)
    except Exception:
        has_quote = False
    if ocim_dir in ("BULL", "BEAR") and not has_quote:
        return "unk"
    if ocim_dir == "BULL":
        return "bull"
    if ocim_dir == "BEAR":
        return "bear"
    if ocim_dir == "UNKNOWN" and o.get("multi"):
        return "unk"
    legs = o.get("legs") or []
    if legs and not o.get("multi") and len(legs) == 1:
        if not has_quote:
            return "unk"
        lab = nbbo_fields(o)["side_label"]
        right = str(legs[0].get("right") or "").upper()
        if lab in ("Ask", "Near Ask"):
            return "bull" if right == "C" else "bear"
        if lab in ("Bid", "Near Bid"):
            return "bear" if right == "C" else "bull"
        return "unk"
    side = o.get("side")
    if side in ("bull", "bear") and not has_quote:
        return "unk"
    if side == "bull":
        return "bull"
    if side == "bear":
        return "bear"
    lean = str(o.get("lean") or "")
    text = _text(o)
    if side == "pin" or lean in ("Neutral", "Long vol", "Short vol", "Pin at middle", "Away from middle"):
        return "neut"
    if o.get("multi") and any(w in text for w in NEUTRAL_WORDS) and side not in ("mid", "unk") and lean not in ("Unclear", ""):
        return "neut"
    return "unk"


TIER_BADGE = {"bull": "BULL", "bear": "BEAR", "neut": "NEUT", "unk": "?"}


def usd(v) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return ""
    a = abs(v)
    sign = "-" if v < 0 else ""
    if a >= 1e9:
        return sign + "$" + format(a / 1e9, ".2f") + "B"
    if a >= 1e6:
        return sign + "$" + format(a / 1e6, ".1f") + "M"
    if a >= 1e3:
        return sign + "$" + format(a / 1e3, ".0f") + "K"
    return sign + "$" + format(a, ".0f")


def _md(exp) -> str:
    exp = str(exp or "")
    return exp[5:7] + "/" + exp[8:10] if len(exp) >= 10 else exp


def _k(strike) -> str:
    try:
        return format(float(strike), "g")
    except (TypeError, ValueError):
        return str(strike)


def contract_en(o: dict) -> str:
    legs = o.get("legs") or []
    t = str(o.get("ticker") or "")
    if not legs:
        return t
    if not o.get("multi") or len(legs) == 1:
        l = legs[0]
        return t + " " + _md(l.get("exp")) + " " + _k(l.get("strike")) + str(l.get("right") or "")
    same = all(l.get("exp") == legs[0].get("exp") for l in legs)
    parts = [("" if same else _md(l.get("exp")) + " ") + _k(l.get("strike")) + str(l.get("right") or "") for l in legs[:4]]
    head = (t + " " + _md(legs[0].get("exp")) + " ") if same else (t + " ")
    return head + " / ".join(parts) + (" …" if len(legs) > 4 else "")


def strategy_en(o: dict) -> str:
    if not o.get("multi"):
        return ""
    raw = str(o.get("name_en") or o.get("name") or "")
    if raw in STRATEGY_EN:
        name = STRATEGY_EN[raw]
    elif raw and not re.search(r"[\u4e00-\u9fff]", raw) and raw not in ("Call", "Put"):
        name = raw.replace("_", " ").title() if raw.isupper() else raw
    else:
        name = ""
    lean = str(o.get("lean") or "")
    if name in ("Call Spread", "Put Spread") and lean in ("Bullish", "Bearish"):
        name = ("Bull " if lean == "Bullish" else "Bear ") + name
    return name


_EXEC = [("SWEEP", "SWEEP"), ("BLOCK", "BLOCK"), ("SPLIT", "SPLIT"), ("FLOOR", "FLOOR"), ("CROSS", "CROSS")]


def execution_tags(o: dict) -> list[str]:
    legs = o.get("legs") or []
    text = " ".join([str(o.get("tag") or ""), str(o.get("how") or ""), *[str(x) for x in o.get("cond_tags") or []],
                     *[str(l.get("how") or "") for l in legs], *[str(x) for l in legs for x in (l.get("cond_tags") or [])]]).upper()
    out = [lab for key, lab in _EXEC if key in text]
    if legs and not o.get("multi"):
        pos = nbbo_fields(o)["side_label"]
        if pos:
            out.append(pos)
    return out


def moneyness_tag(o: dict) -> str:
    legs = o.get("legs") or []
    if not legs:
        return ""
    l = legs[0] if len(legs) == 1 else max(legs, key=lambda x: x.get("money") or 0)
    lab = str(l.get("moneyness_label") or "")
    if lab:
        return lab
    m = str(l.get("moneyness") or "")
    return m if m in ("ATM", "OTM", "ITM") else ""


def context_tags(o: dict) -> list[str]:
    tags = []
    m = moneyness_tag(o)
    if m:
        tags.append(m)
    if o.get("vol_gt_oi"):
        tags.append("Vol>OI")
    if o.get("confirmed_opening") or o.get("all_opening_legs"):
        tags.append("Opening")
    if o.get("ocim_tag"):
        tags.append(str(o["ocim_tag"]))
    elif o.get("multi"):
        s = strategy_en(o)
        tags.append("Multi-leg" + (" · " + s if s else ""))
    rc = int(o.get("repeat_count") or 0)
    if rc >= 2:
        arrow = {"up": " ↑", "down": " ↓"}.get(o.get("repeat_trend") or "", "")
        tags.append("Repeat x" + str(rc) + arrow)
    sp = o.get("spread_pct")
    if o.get("wide_spread") and sp is not None:
        tags.append("Wide Spread (" + format(float(sp) * 100, ".0f") + "%)")
    if o.get("quote_source") == "ewma_fallback" or "ewma_fallback" in (o.get("quote_sources") or []):
        tags.append("EWMA")
    if is_box(o) and not any("Box Spread" in t for t in tags):
        tags.append("Box Spread")
    if stock_contingent(o):
        tags.append("Stock-Tied")
    return tags


def flow_view(o: dict) -> dict:
    tier = direction_tier(o)
    ex, tg = execution_tags(o), context_tags(o)
    nb = nbbo_fields(o)
    parts = [contract_en(o), usd(o.get("money")), *ex, *tg]
    return {"tier": tier, "badge": TIER_BADGE[tier], "contract": contract_en(o), "amount": usd(o.get("money")),
            "line": " · ".join(p for p in parts if p), "exec": ex, "tags": tg, "strategy": strategy_en(o),
            "nbbo_pos": nb["nbbo_pos"], "side_label": nb["side_label"], "near_side": nb["side_label"],
            "stock_contingent": stock_contingent(o)}


def _minutes(t) -> int | None:
    try:
        h, m = str(t).split(":")[:2]
        return int(h) * 60 + int(m)
    except (TypeError, ValueError):
        return None


def is_otm(o: dict) -> bool:
    legs = o.get("legs") or []
    if not legs:
        return False
    l = legs[0] if len(legs) == 1 else max(legs, key=lambda x: x.get("money") or 0)
    return str(l.get("moneyness") or "") == "OTM" or str(l.get("moneyness_label") or "").startswith("OTM")


def flow_eligible(o: dict) -> bool:
    """剔除箱式借贷、带股票的对冲单（Stock-Tied）、宽价差（>15%）和方向不明 / 中性 / 未判定的单。"""
    if is_box(o) or stock_contingent(o):
        return False
    sp = o.get("spread_pct")
    if o.get("wide_spread") or (sp is not None and float(sp) > WIDE):
        return False
    return direction_tier(o) in ("bull", "bear")


def contribution(o: dict) -> tuple[float, float]:
    """(net_call, net_put)。看涨单记入 Net Call，看跌单记入 Net Put；净流 = Net Call − Net Put。"""
    tier = direction_tier(o)
    money = float(o.get("money") or 0)
    if tier == "bull":
        return money, 0.0
    if tier == "bear":
        return 0.0, money
    return 0.0, 0.0


def tide(orders: list[dict], ticker: str | None = None, otm_only: bool = False, step: int = 5) -> dict:
    rows = [o for o in orders if flow_eligible(o) and (not ticker or o.get("ticker") == ticker) and (not otm_only or is_otm(o))]
    start, end = 9 * 60 + 30, 16 * 60
    n = (end - start) // step
    nc, npu, cnt = [0.0] * n, [0.0] * n, [0] * n
    used = 0
    for o in rows:
        m = _minutes(o.get("time"))
        if m is None:
            continue
        i = min(max((m - start) // step, 0), n - 1)
        a, b = contribution(o)
        nc[i] += a
        npu[i] += b
        cnt[i] += 1
        used += 1
    pts, c1, c2 = [], 0.0, 0.0
    last = max((i for i in range(n) if cnt[i]), default=-1)
    for i in range(last + 1):
        c1 += nc[i]
        c2 += npu[i]
        mm = start + (i + 1) * step
        pts.append({"t": format(mm // 60, "02d") + ":" + format(mm % 60, "02d"), "net_call": round(c1, 2), "net_put": round(c2, 2)})
    return {"points": pts, "net_call": round(c1, 2), "net_put": round(c2, 2), "net_flow": round(c1 - c2, 2), "order_count": used}


def _finish_tide(nc: list[float], npu: list[float], cnt: list[int], used: int, start: int = 9 * 60 + 30, step: int = 5) -> dict:
    n = len(nc)
    last = -1
    for i in range(n - 1, -1, -1):
        if cnt[i]:
            last = i
            break
    pts, c1, c2 = [], 0.0, 0.0
    for i in range(last + 1):
        c1 += nc[i]
        c2 += npu[i]
        mm = start + (i + 1) * step
        pts.append({"t": f"{mm // 60:02d}:{mm % 60:02d}", "net_call": round(c1, 2), "net_put": round(c2, 2)})
    return {"points": pts, "net_call": round(c1, 2), "net_put": round(c2, 2), "net_flow": round(c1 - c2, 2), "order_count": used}


def tide_bundle(orders: list[dict]) -> dict:
    """Single-pass O(N) tide bundle for ALL (excluding index noise) and every ticker."""
    start, end, step = 9 * 60 + 30, 16 * 60, 5
    n = (end - start) // step

    def _new_acc():
        return ([0.0] * n, [0.0] * n, [0] * n, 0)

    tickers: set[str] = set()
    all_mkt = _new_acc()
    otm_mkt = _new_acc()
    by_all: dict[str, list] = {}
    by_otm: dict[str, list] = {}

    for o in orders:
        tk_raw = o.get("ticker")
        tk = str(tk_raw) if tk_raw else ""
        if tk:
            tickers.add(tk)
        if not flow_eligible(o):
            continue
        m = _minutes(o.get("time"))
        if m is None:
            continue
        i = min(max((m - start) // step, 0), n - 1)
        a, b = contribution(o)
        otm = is_otm(o)
        if tk.upper() not in INDEX_NOISE:
            nc, npu, cnt, used = all_mkt
            nc[i] += a
            npu[i] += b
            cnt[i] += 1
            all_mkt = (nc, npu, cnt, used + 1)
            if otm:
                nc, npu, cnt, used = otm_mkt
                nc[i] += a
                npu[i] += b
                cnt[i] += 1
                otm_mkt = (nc, npu, cnt, used + 1)
        if tk:
            acc = by_all.get(tk)
            if acc is None:
                acc = [[0.0] * n, [0.0] * n, [0] * n, 0]
                by_all[tk] = acc
            acc[0][i] += a
            acc[1][i] += b
            acc[2][i] += 1
            acc[3] += 1
            if otm:
                oacc = by_otm.get(tk)
                if oacc is None:
                    oacc = [[0.0] * n, [0.0] * n, [0] * n, 0]
                    by_otm[tk] = oacc
                oacc[0][i] += a
                oacc[1][i] += b
                oacc[2][i] += 1
                oacc[3] += 1

    empty = {"points": [], "net_call": 0.0, "net_put": 0.0, "net_flow": 0.0, "order_count": 0}
    out: dict[str, dict] = {
        "ALL": {
            "all": _finish_tide(*all_mkt, start=start, step=step),
            "otm": _finish_tide(*otm_mkt, start=start, step=step),
        }
    }
    for t in sorted(tickers):
        acc = by_all.get(t)
        oacc = by_otm.get(t)
        out[t] = {
            "all": _finish_tide(acc[0], acc[1], acc[2], acc[3], start=start, step=step) if acc else dict(empty),
            "otm": _finish_tide(oacc[0], oacc[1], oacc[2], oacc[3], start=start, step=step) if oacc else dict(empty),
        }
    return out


def daily_totals(orders: list[dict]) -> dict:
    orders = [o for o in orders if str(o.get("ticker") or "").upper() not in INDEX_NOISE]
    a = tide(orders)
    b = tide(orders, otm_only=True)
    return {"net_call": a["net_call"], "net_put": a["net_put"], "net_flow": a["net_flow"],
            "otm_net_call": b["net_call"], "otm_net_put": b["net_put"], "otm_net_flow": b["net_flow"],
            "order_count": a["order_count"]}


def top_flows(orders: list[dict], limit: int = 5) -> dict:
    by: dict[str, float] = {}
    for o in orders:
        if not flow_eligible(o) or str(o.get("ticker") or "").upper() in INDEX_NOISE:
            continue
        a, b = contribution(o)
        t = str(o.get("ticker"))
        by[t] = by.get(t, 0.0) + a - b
    inflow = sorted(((t, v) for t, v in by.items() if v > 0), key=lambda x: -x[1])[:limit]
    outflow = sorted(((t, v) for t, v in by.items() if v < 0), key=lambda x: x[1])[:limit]
    return {"inflow": [{"ticker": t, "net": round(v, 2)} for t, v in inflow],
            "outflow": [{"ticker": t, "net": round(v, 2)} for t, v in outflow]}


def dark_top(dark_total: list[dict], limit: int = 5) -> list[dict]:
    rows = sorted((b for b in dark_total or [] if (b.get("money") or 0) > 0), key=lambda b: -(b.get("money") or 0))[:limit]
    out = []
    for b in rows:
        lv = (b.get("top_levels") or [None])[0]
        out.append({"ticker": b.get("ticker"), "money": round(float(b.get("money") or 0), 2), "n": b.get("n"),
                    "level": lv.get("price") if lv else None, "level_usd": lv.get("usd") if lv else None})
    return out


def sane_flip(flip, spot):
    try:
        f = float(flip)
    except (TypeError, ValueError):
        return None
    if f != f:
        return None
    try:
        s = float(spot)
    except (TypeError, ValueError):
        return flip
    if s <= 0:
        return flip
    return None if abs(f / s - 1) > FLIP_MAX_DEV else flip


def sanitize_walls(walls: dict) -> dict:
    out = {}
    for t, w in (walls or {}).items():
        if not isinstance(w, dict):
            out[t] = w
            continue
        w = dict(w)
        if w.get("gamma_flip") is not None:
            fixed = sane_flip(w.get("gamma_flip"), w.get("spot"))
            if fixed is None:
                w["gamma_flip_rejected"] = w.get("gamma_flip")
                w["gamma_flip"] = None
        out[t] = w
    return out


def history_path(root: Path) -> Path:
    env = os.environ.get("LIVE_WINDOW_FLOW_HISTORY_PATH", "").strip()
    return Path(env) if env else Path(root) / "data" / "live_window" / "daily_market_flow.json"


class DailyFlowHistory:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.last_write = 0.0
        self.last_sig = None

    def load(self) -> dict:
        try:
            doc = json.loads(self.path.read_text(encoding="utf-8"))
            days = doc.get("days", doc) if isinstance(doc, dict) else {}
            return {k: v for k, v in days.items() if isinstance(v, dict) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(k))}
        except Exception:  # noqa: BLE001
            return {}

    def record(self, day: str | None, orders: list[dict], now: float | None = None, force: bool = False) -> bool:
        """写入当天记录。日期不是 YYYY-MM-DD、或当天没有任何大单时不写（休市 / 节假日不留 0 记录）。"""
        if not day or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(day)) or not orders:
            return False
        totals = daily_totals(orders)
        now = time.time() if now is None else now
        sig = (day, totals["net_call"], totals["net_put"], totals["order_count"], len(orders))
        with self.lock:
            if not force and self.last_sig is not None and now - self.last_write < WRITE_EVERY:
                return False
            if sig == self.last_sig and not force:
                return False
            days = self.load()
            days[day] = {"date": day, **totals,
                         "updated_at": datetime.fromtimestamp(now).astimezone().isoformat(timespec="seconds")}
            keep = dict(sorted(days.items())[-HISTORY_KEEP:])
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".flow_", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump({"days": keep}, f, ensure_ascii=False, indent=1)
                os.replace(tmp, self.path)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
            self.last_write, self.last_sig = now, sig
            return True

    def recent(self, limit: int = HISTORY_SHOW) -> list[dict]:
        days = self.load()
        return [days[k] | {"date": k} for k in sorted(days)[-limit:]]



# ---------- 次日 OI Change 核验 ----------
OI_KEEP = 15
OI_BIG = 1_000_000  # 指数 / ETF 期权 OI 核验门槛；个股跟 option_large_order_threshold


def oi_history_path(root: Path) -> Path:
    env = os.environ.get("LIVE_WINDOW_OI_HISTORY_PATH", "").strip()
    return Path(env) if env else Path(root) / "data" / "live_window" / "oi_snapshots.json"


def _int_or_none(v):
    try:
        if v is None or v == "":
            return None
        f = float(v)
        if f != f or f < 0:
            return None
        return int(round(f))
    except (TypeError, ValueError):
        return None


def oi_day_snapshot(orders: list[dict]) -> dict:
    """当天合约 prev_oi + ≥100 万大单（按合约合并）。返回 {contracts: {sym: prev_oi}, orders: [...]}。"""
    contracts: dict[str, int] = {}
    big: dict[str, dict] = {}
    for o in orders or []:
        for l in o.get("legs") or []:
            sym = l.get("symbol")
            oi = _int_or_none(l.get("prev_oi"))
            if sym and oi is not None and sym not in contracts:
                contracts[sym] = oi
        legs = o.get("legs") or []
        if len(legs) != 1 or o.get("multi"):
            legs_iter = legs  # 多腿：每条 ≥100 万的腿单独核验
        else:
            legs_iter = legs
        for l in legs_iter:
            sym = l.get("symbol")
            if not sym:
                continue
            money = float(l.get("money") or 0) if (o.get("multi") and len(legs) > 1) else float(o.get("money") or 0)
            if o.get("multi") and len(legs) > 1 and not money:
                try:
                    money = float(l.get("price") or 0) * float(l.get("size") or 0) * 100
                except (TypeError, ValueError):
                    money = 0.0
            floor = lm.option_large_order_threshold(o.get("ticker") or l.get("symbol") or "")
            if money < floor:
                continue
            row = big.get(sym)
            if row is None:
                big[sym] = {"symbol": sym, "ticker": o.get("ticker"), "exp": l.get("exp"), "strike": l.get("strike"),
                            "right": l.get("right"), "money": round(money, 2), "orders": 1,
                            "prev_oi": _int_or_none(l.get("prev_oi")), "tier": direction_tier(o),
                            "contract": str(o.get("ticker") or "") + " " + _md(l.get("exp")) + " " + _k(l.get("strike")) + str(l.get("right") or "")}
            else:
                row["orders"] += 1
                row["money"] = round(max(row["money"], money), 2)
                if row.get("prev_oi") is None:
                    row["prev_oi"] = _int_or_none(l.get("prev_oi"))
    return {"contracts": contracts, "orders": sorted(big.values(), key=lambda r: -r["money"]), "combos": oi_day_combos(orders)}


OI_COMBOS = 80  # 每天最多跟踪这么多张组合，金额大的优先
OI_OPENED, OI_CLOSED = 0.5, -0.3  # 持仓变化 ÷ 当天大单张数，和 scripts/option_oi_track.py 一致


def oi_day_combos(orders: list[dict]) -> list[dict]:
    """当天的组合大单。同样几条腿、同样比例方向的多张合成一张，张数相加。"""
    found: dict[tuple, dict] = {}
    for o in orders or []:
        legs = [l for l in (o.get("legs") or []) if l.get("symbol") and _int_or_none(l.get("size"))]
        if not o.get("multi") or len({l["symbol"] for l in legs}) < 2:
            continue
        key = tuple(sorted({l["symbol"] for l in legs}))
        row = found.setdefault(key, {"ticker": o.get("ticker"), "name": o.get("name"), "money": 0.0, "orders": 0, "tier": direction_tier(o), "legs": {}})
        row["money"] = round(row["money"] + float(o.get("money") or 0), 2)
        row["orders"] += 1
        if row["tier"] != direction_tier(o):
            row["tier"] = "unk"  # 同样几条腿、方向不一致：不硬选一个
        for l in legs:
            leg = row["legs"].setdefault(l["symbol"], {"symbol": l["symbol"], "size": 0, "prev_oi": _int_or_none(l.get("prev_oi")),
                                                       "contract": _md(l.get("exp")) + " " + _k(l.get("strike")) + str(l.get("right") or "")})
            leg["size"] += int(_int_or_none(l["size"]) or 0)
    rows = sorted(found.values(), key=lambda r: -r["money"])[:OI_COMBOS]
    return [r | {"legs": list(r["legs"].values())} for r in rows]


def verify_combo_oi(day_doc: dict, today_oi: dict) -> list[dict]:
    """整张组合的次日持仓核对。每条腿：变化 ÷ 当天组合张数；再合成一个说法。

    都增加 = 多半新开仓；都减少 = 多半平仓；有增有减 = 多半移仓；其他 = 看不出。
    持仓是整个合约的净变化，别人的成交也在里面，只作旁证，不改当天判出的多空。
    """
    combos = (day_doc or {}).get("combos") or []
    total: dict[str, int] = defaultdict(int)
    for c in combos:
        for l in c.get("legs") or []:
            total[l["symbol"]] += int(l.get("size") or 0)
    out = []
    for c in combos:
        legs = []
        for l in c.get("legs") or []:
            y = _int_or_none(l.get("prev_oi"))
            if y is None:
                y = _int_or_none(((day_doc or {}).get("contracts") or {}).get(l["symbol"]))
            t = _int_or_none(today_oi.get(l["symbol"]))
            change = None if y is None or t is None else t - y
            share = None if change is None or not total[l["symbol"]] else change / total[l["symbol"]]
            state = "none" if share is None else "opened" if share >= OI_OPENED else "closed" if share <= OI_CLOSED else "unclear"
            legs.append(l | {"oi_change": change, "state": state})
        states = {l["state"] for l in legs}
        if "none" in states:
            status, label = "none", "缺持仓数据"
        elif states == {"opened"}:
            status, label = "opened", "多半新开仓"
        elif states == {"closed"}:
            status, label = "closed", "多半平仓"
        elif states == {"opened", "closed"}:
            status, label = "rolled", "多半移仓"
        else:
            status, label = "unclear", "看不出"
        out.append(c | {"legs": legs, "status": status, "label": label})
    return out


class OISnapshotHistory:
    """按美东交易日保存合约 prev_oi 与 ≥100 万大单，供次日 OI Change 核验。原子写入；没有大单的日子不写。"""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.last_write = 0.0
        self.last_sig = None

    def load(self) -> dict:
        try:
            doc = json.loads(self.path.read_text(encoding="utf-8"))
            days = doc.get("days", doc) if isinstance(doc, dict) else {}
            return {k: v for k, v in days.items() if isinstance(v, dict) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(k))}
        except Exception:  # noqa: BLE001
            return {}

    def record(self, day: str | None, orders: list[dict], now: float | None = None, force: bool = False) -> bool:
        if not day or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(day)) or not orders:
            return False
        snap = oi_day_snapshot(orders)
        if not snap["orders"]:
            return False
        now = time.time() if now is None else now
        sig = (day, len(snap["orders"]), len(snap["contracts"]), sum(r["orders"] for r in snap["orders"]))
        with self.lock:
            if not force and self.last_sig is not None and (now - self.last_write < WRITE_EVERY or sig == self.last_sig):
                return False
            days = self.load()
            days[day] = {"date": day, **snap, "updated_at": datetime.fromtimestamp(now).astimezone().isoformat(timespec="seconds")}
            keep = dict(sorted(days.items())[-OI_KEEP:])
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".oi_", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump({"days": keep}, f, ensure_ascii=False, separators=(",", ":"))
                os.replace(tmp, self.path)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
            self.last_write, self.last_sig = now, sig
            return True


def verify_oi_change(history: dict, today: str | None, today_oi: dict) -> dict:
    """上一交易日 ≥100 万大单合约 vs 今日 prev_oi：oi_change = today_oi - yesterday_oi。

    >0 → OI +X · Opened；<0 → OI -X · Closed；=0 → OI ~0 · Flat。今日 OI 或昨日 OI 缺失的合约不算已核验。
    """
    empty = {"prior_day": None, "today": today, "rows": [], "combos": []}
    if not today or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(today)) or not today_oi:
        return empty
    prior = [d for d in sorted(history or {}) if d < today]
    if not prior:
        return empty
    day = prior[-1]
    rows = []
    for r in (history[day].get("orders") or []):
        sym = r.get("symbol")
        y = _int_or_none(r.get("prev_oi"))
        if y is None:
            y = _int_or_none((history[day].get("contracts") or {}).get(sym))
        t = _int_or_none(today_oi.get(sym))
        if y is None or t is None:
            continue
        ch = t - y
        status, label = ("opened", "Opened") if ch > 0 else ("closed", "Closed") if ch < 0 else ("flat", "Flat")
        oi_text = "OI ~0" if ch == 0 else "OI " + ("+" if ch > 0 else "-") + format(abs(ch), ",")
        line = " · ".join([str(r.get("contract") or sym), usd(r.get("money")), oi_text, label])
        rows.append({"symbol": sym, "ticker": r.get("ticker"), "contract": r.get("contract"), "money": r.get("money"),
                     "orders": r.get("orders"), "yesterday_oi": y, "today_oi": t, "oi_change": ch,
                     "status": status, "label": label, "oi_text": oi_text, "tier": r.get("tier"), "line": line})
    rows.sort(key=lambda r: -float(r.get("money") or 0))
    return {"prior_day": day, "today": today, "rows": rows, "combos": verify_combo_oi(history[day], today_oi)}


# ---------- 暗池买卖分辨（Lee-Ready / 实时正股 NBBO）与暗池资金图 ----------
DARK_HISTORY_KEEP = 30
DARK_HISTORY_SHOW = 30
DARK_LATE_CODES = frozenset({"Z", "L", "U", "P"})  # 与 live_tape.DARK_LATE_CODES 一致
DARK_DELAY_MIN = 5.0  # 上报比成交晚 ≥5 分钟算延迟上报（与 live_tape.DARK_DELAY_MIN 一致）
DARK_BADGE = {"buy": "BUY", "sell": "SELL", "unk": "?"}


def _fnum(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if f != f else f


def dark_quote(r: dict) -> tuple:
    """暗池单成交前的正股 NBBO：(bid, ask)。原始行存 q=(bp, ap)，展示行可带 bid / ask。"""
    q = r.get("q")
    if isinstance(q, (list, tuple)) and len(q) >= 2:
        return q[0], q[1]
    return r.get("bid"), r.get("ask")


def dark_delayed(r: dict) -> bool:
    """延迟 / 乱序上报：已算好的 is_delayed，或延迟 ≥5 分钟，或条件码 Z、L、U、P。"""
    if r.get("is_delayed"):
        return True
    delay = _fnum(r.get("report_delay_min"))
    trade_ns, report_ns = r.get("trade_ns") or r.get("ns"), r.get("report_ns")
    if delay is None and report_ns and trade_ns:
        try:
            delay = (int(report_ns) - int(trade_ns)) / 60e9
        except (TypeError, ValueError):
            delay = None
    if delay is not None and delay >= DARK_DELAY_MIN:
        return True
    found: set[str] = set()
    for conds in (r.get("conditions"), r.get("codes")):
        if isinstance(conds, str):
            conds = [c.strip() for c in conds.replace(",", " ").split()]
        try:
            found |= {str(c).strip().upper() for c in (conds or [])}
        except TypeError:
            pass
    return bool(DARK_LATE_CODES & found)


def _classified(base: dict, direction: str, label: str, delayed: bool, source: str, confidence: str) -> dict:
    badge = "BUY" if direction == "buy" else "SELL" if direction == "sell" else "?"
    return base | {"dir": direction, "badge": badge, "label": label, "delayed": delayed,
                   "dir_source": source, "dir_confidence": confidence}


def dark_side(r: dict) -> dict:
    """暗池买卖方向（标准 Lee-Ready）：dir ∈ buy / sell / unk，badge ∈ BUY / SELL / ?。

    1. 报价测试：成交前有效 NBBO（bid > 0、ask > 0、ask >= bid）
       - 高于中间价 → BUY；低于中间价 → SELL
       - 正好在中间价 → 进入 tick 规则
       - dir_source=quote，dir_confidence=high
    2. tick 规则（正好在中间价，或报价缺失 / 无效 / 交叉盘）：
       与成交时刻之前最近一笔不同成交价 prev 比
       - price > prev → BUY · Tick+；price < prev → SELL · Tick-
       - 零涨跌沿用 last_tick_dir（上一非零 tick）
       - 没有 prev 时，可用已保存的 tick_side
       - dir_source=tick，dir_confidence=inferred
    3. 不用前一日收盘价强行给方向。分不出才 ?（正好中间价时标 Mid）
    延迟 / 乱序上报照常判方向，只额外标 delayed=True。旧的 side 字段不作为依据。
    """
    bid, ask = dark_quote(r)
    got = nbbo.nbbo_score(r.get("price"), bid, ask)
    base = {"nbbo_pos": got["nbbo_pos"], "spread_pct": got["spread_pct"], "wide_spread": bool(got["wide_spread"]),
            "bid": _fnum(bid), "ask": _fnum(ask)}
    # 延迟 / 乱序上报也照常做方向分析（报价测试 → tick 规则），只额外标 delayed=True 显示 Delayed 标签
    delayed = dark_delayed(r)
    price, b, a = _fnum(r.get("price")), _fnum(bid), _fnum(ask)
    at_mid = False
    if price is not None and b is not None and a is not None and b > 0 and a > 0 and a >= b:
        mid = (a + b) / 2
        if a > b and price >= a:
            return _classified(base, "buy", "Ask", delayed, "quote", "high")
        if a > b and price <= b:
            return _classified(base, "sell", "Bid", delayed, "quote", "high")
        if abs(price - mid) > 1e-9:
            if price > mid:
                return _classified(base, "buy", "Ask" if a == b else "Near Ask", delayed, "quote", "high")
            return _classified(base, "sell", "Bid" if a == b else "Near Bid", delayed, "quote", "high")
        at_mid = True
    prev = _fnum(r.get("prev"))
    if prev is None:
        prev = _fnum(r.get("prev_price"))
    tick = None
    if price is not None and prev is not None and prev > 0 and abs(price - prev) > 1e-9:
        tick = "buy" if price > prev else "sell"
    elif price is not None and prev is not None and abs(price - prev) <= 1e-9 and r.get("last_tick_dir") in ("buy", "sell", "bull", "bear"):
        tick = "buy" if r.get("last_tick_dir") in ("buy", "bull") else "sell"
    elif r.get("last_tick_dir") in ("buy", "sell", "bull", "bear") and (prev is None or (price is not None and abs(price - prev) <= 1e-9)):
        tick = "buy" if r.get("last_tick_dir") in ("buy", "bull") else "sell"
    elif r.get("tick_side") in ("bull", "bear", "buy", "sell"):
        tick = "buy" if r.get("tick_side") in ("bull", "buy") else "sell"
    if tick == "buy":
        return _classified(base, "buy", "Tick+", delayed, "tick", "inferred")
    if tick == "sell":
        return _classified(base, "sell", "Tick-", delayed, "tick", "inferred")
    return _classified(base, "unk", "Mid" if at_mid else "", delayed, "", "")


DARK_MIN_NOTIONAL = 1_000_000.0  # 暗池只算单笔 ≥ $1,000,000（与 live_tape.DARK_BIG 一致，不随期权分层改）
DARK_UNUSUAL_NOTIONAL = float(lm.DARK_UNUSUAL)  # 暗池异常大单 ≥ $10,000,000


def dark_big_enough(r: dict) -> bool:
    m = _fnum(r.get("money"))
    return m is not None and m >= DARK_MIN_NOTIONAL


def dark_row_visible(r: dict) -> bool:
    """暗池列表：单笔 ≥ $1M 全部显示。BUY / SELL / MID / ? 都保留，? 带原因。"""
    return dark_big_enough(r)


def dark_display_totals(rows: list[dict], totals: list[dict]) -> list[dict]:
    """暗池今日合计按显示方向（Lee-Ready）重算：bull = BUY 金额，bear = SELL 金额，
    unk / mid / combo = 延迟且分不出方向的金额；只算 ≥ $1M。保留原有 top_levels 等价位字段。"""
    by: dict[str, dict] = {}
    for r in rows or []:
        if not dark_big_enough(r):
            continue
        t = str(r.get("ticker"))
        s = dark_side(r)
        b = by.setdefault(t, {"n": 0, "money": 0.0, "bull": 0.0, "bear": 0.0, "unk": 0.0, "mid": 0.0, "ultra": 0,
                             "buy_n": 0, "sell_n": 0, "ultra_buy": 0, "ultra_sell": 0, "big_buy": 0, "big_sell": 0,
                             "unusual_buy": 0, "unusual_sell": 0, "latest": ""})
        money = float(r.get("money") or 0)
        b["n"] += 1
        b["money"] += money
        front = str((r.get("dpim") or {}).get("front") or (r.get("dpim") or {}).get("label") or "")
        if front in ("BUY", "BULL") or (not front and s["dir"] == "buy"):
            b["bull"] += money
        elif front in ("SELL", "BEAR") or (not front and s["dir"] == "sell"):
            b["bear"] += money
        elif front == "MID" or s.get("label") == "Mid" or s.get("badge") == "MID" or r.get("direction") == "MID":
            b["mid"] += money
        else:
            b["unk"] += money
        ultra = bool(r.get("ultra")) or money >= 50_000_000
        b["ultra"] += 1 if ultra else 0
        unusual = money >= DARK_UNUSUAL_NOTIONAL
        if s["dir"] == "buy":
            b["buy_n"] += 1
            b["big_buy"] += 1
            if ultra:
                b["ultra_buy"] += 1
            if unusual:
                b["unusual_buy"] += 1
        elif s["dir"] == "sell":
            b["sell_n"] += 1
            b["big_sell"] += 1
            if ultra:
                b["ultra_sell"] += 1
            if unusual:
                b["unusual_sell"] += 1
        stamp = str(r.get("time") or "")[:8]
        if stamp > b["latest"]:
            b["latest"] = stamp
    old = {str(b.get("ticker")): b for b in totals or []}
    out = []
    for t, b in by.items():
        base = dict(old.get(t) or {"ticker": t})
        base.update({"n": b["n"], "money": round(b["money"], 2), "bull": round(b["bull"], 2), "bear": round(b["bear"], 2),
                     "unk": round(b["unk"], 2), "mid": round(b["mid"], 2), "combo": 0.0, "pin": 0.0, "ultra": b["ultra"],
                     "buy_n": b["buy_n"], "sell_n": b["sell_n"], "ultra_buy": b["ultra_buy"], "ultra_sell": b["ultra_sell"],
                     "big_buy": b["big_buy"], "big_sell": b["big_sell"],
                     "unusual_buy": b["unusual_buy"], "unusual_sell": b["unusual_sell"], "latest": b["latest"]})
        out.append(base)
    return sorted(out, key=lambda b: (-int(b.get("n") or 0), -float(b.get("money") or 0)))


def dark_view(r: dict) -> dict:
    s = dark_side(r)
    shares = _fnum(r.get("size"))
    return s | {"shares": int(round(shares)) if shares is not None else None, "amount": usd(r.get("money"))}


def dark_tide_bundle(rows: list[dict]) -> dict:
    out = {"ALL": _dark_series(list(rows or []))}
    for t in sorted({str(r.get("ticker")) for r in rows or [] if r.get("ticker")}):
        out[t] = _dark_series([r for r in rows if str(r.get("ticker")) == t])
    return out


def _dark_series(rows: list[dict], step: int = 5) -> dict:
    start, end = 9 * 60 + 30, 16 * 60
    n = (end - start) // step
    buy, sell, cnt = [0.0] * n, [0.0] * n, [0] * n
    used = 0
    for r in rows:
        if not dark_big_enough(r):  # 暗池只算 ≥ $1M
            continue
        s = dark_side(r)
        if s["dir"] not in ("buy", "sell"):
            continue
        m = _minutes(r.get("time"))
        if m is None:
            continue
        i = min(max((m - start) // step, 0), n - 1)
        money = float(r.get("money") or 0)
        if s["dir"] == "buy":
            buy[i] += money
        else:
            sell[i] += money
        cnt[i] += 1
        used += 1
    pts, c1, c2 = [], 0.0, 0.0
    last = max((i for i in range(n) if cnt[i]), default=-1)
    for i in range(last + 1):
        c1 += buy[i]
        c2 += sell[i]
        mm = start + (i + 1) * step
        pts.append({"t": format(mm // 60, "02d") + ":" + format(mm % 60, "02d"), "dark_buy": round(c1, 2), "dark_sell": round(c2, 2)})
    return {"points": pts, "dark_buy": round(c1, 2), "dark_sell": round(c2, 2), "net_flow": round(c1 - c2, 2),
            "trade_count": used, "print_count": sum(1 for r in rows if dark_big_enough(r))}


def dark_daily_totals(rows: list[dict]) -> dict:
    s = _dark_series(list(rows or []))
    return {"dark_buy": s["dark_buy"], "dark_sell": s["dark_sell"], "net_flow": s["net_flow"],
            "trade_count": s["trade_count"], "print_count": s["print_count"]}


def dark_history_path(root: Path) -> Path:
    env = os.environ.get("LIVE_WINDOW_DARK_FLOW_HISTORY_PATH", "").strip()
    return Path(env) if env else Path(root) / "data" / "live_window" / "daily_dark_flow.json"


class DailyDarkFlowHistory:
    """按交易日保存全市场暗池 Dark Buy / Dark Sell（原子写入，最多每 30 秒一次，保留最近 30 个交易日）。"""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.last_write = 0.0
        self.last_sig = None

    def load(self) -> dict:
        try:
            doc = json.loads(self.path.read_text(encoding="utf-8"))
            days = doc.get("days", doc) if isinstance(doc, dict) else {}
            return {k: v for k, v in days.items() if isinstance(v, dict) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(k))}
        except Exception:  # noqa: BLE001
            return {}

    def record(self, day: str | None, rows: list[dict], now: float | None = None, force: bool = False) -> bool:
        """当天没有任何暗池大单时不写（休市 / 节假日不留 0 记录）。"""
        if not day or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(day)) or not rows:
            return False
        totals = dark_daily_totals(rows)
        now = time.time() if now is None else now
        sig = (day, totals["dark_buy"], totals["dark_sell"], totals["trade_count"], len(rows))
        with self.lock:
            if not force and self.last_sig is not None and now - self.last_write < WRITE_EVERY:
                return False
            if sig == self.last_sig and not force:
                return False
            days = self.load()
            days[day] = {"date": day, **totals,
                         "updated_at": datetime.fromtimestamp(now).astimezone().isoformat(timespec="seconds")}
            keep = dict(sorted(days.items())[-DARK_HISTORY_KEEP:])
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".dark_flow_", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump({"days": keep}, f, ensure_ascii=False, indent=1)
                os.replace(tmp, self.path)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
            self.last_write, self.last_sig = now, sig
            return True

    def recent(self, limit: int = DARK_HISTORY_SHOW) -> list[dict]:
        days = self.load()
        return [days[k] | {"date": k} for k in sorted(days)[-limit:]]


# ---------- 仓库历史 CSV → 每日记录底图（只读） ----------
BRIDGE_SHOW = 30


def _csv_num(v):
    try:
        x = float(str(v).strip())
    except (TypeError, ValueError):
        return None
    return None if x != x else x


def _read_csv(path: Path) -> list[dict]:
    import csv
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    except Exception:  # noqa: BLE001  文件缺失 / 损坏都不影响窗口
        return []


def _is_day(s) -> bool:
    return bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(s or "").strip()))


def repo_option_daily(root: Path) -> dict:
    """data/option_flow/<TICKER>.csv → 按交易日汇总的底图。

    注意：Alpaca 历史期权没有报价，CSV 里的 big_call_premium / big_put_premium 是「大单 Call 成交额 / 大单 Put 成交额」，
    不是按盘口判定的主动买卖方向。这里如实映射：net_call = 大单 Call 成交额，net_put = 大单 Put 成交额，
    net_flow = 两者之差，并标 basis="call_put_premium"、source="repo_csv"。缺列或空值的行跳过，不补数。
    指数期权（INDEX_NOISE）剔除，SPY / QQQ / IWM 和个股保留。
    """
    folder = Path(root) / "data" / "option_flow"
    out: dict[str, dict] = {}
    if not folder.is_dir():
        return out
    for p in sorted(folder.glob("*.csv")):
        for r in _read_csv(p):
            day = str(r.get("session_date") or "").strip()
            t = str(r.get("ticker") or p.stem).strip().upper()
            if not _is_day(day) or t in INDEX_NOISE:
                continue
            c, q = _csv_num(r.get("big_call_premium")), _csv_num(r.get("big_put_premium"))
            if c is None or q is None:
                continue
            e = out.setdefault(day, {"date": day, "net_call": 0.0, "net_put": 0.0, "net_flow": 0.0,
                                     "tickers": 0, "source": "repo_csv", "basis": "call_put_premium"})
            e["net_call"] += c
            e["net_put"] += q
            e["tickers"] += 1
    for e in out.values():
        e["net_call"], e["net_put"] = round(e["net_call"], 2), round(e["net_put"], 2)
        e["net_flow"] = round(e["net_call"] - e["net_put"], 2)
    return out


def repo_dark_daily(root: Path) -> dict:
    """data/darkpool/direction_daily.csv → 按交易日汇总的暗池方向底图。

    该文件有真实的方向估算列 estimated_buy_notional / estimated_sell_notional（Alpaca SIP 场外成交 TRF/ADF 代码 D，
    按成交前 NBBO 判定主动买 / 主动卖；价差内、报价陈旧等记 unknown，不强行分方向）。
    目前只覆盖 AMD / NVDA / TSLA，且含券商内部化，不等于纯暗池大单。只累计 complete=True 且 quality_status=ok 的行；
    缺方向列时返回空（不拆分无方向的周度暗池股数）。
    """
    path = Path(root) / "data" / "darkpool" / "direction_daily.csv"
    out: dict[str, dict] = {}
    for r in _read_csv(path):
        day = str(r.get("session_date") or "").strip()
        if not _is_day(day):
            continue
        if str(r.get("complete", "True")).strip().lower() not in ("true", "1", "") \
                or str(r.get("quality_status", "ok")).strip().lower() not in ("ok", ""):
            continue
        if "block_buy_notional" in r or "block_sell_notional" in r:
            # 暗池只算 ≥ $1M：block_* 是单笔 ≥ $1,000,000 的买 / 卖成交额，与实时窗口口径一致
            b, s = _csv_num(r.get("block_buy_notional")), _csv_num(r.get("block_sell_notional"))
        else:
            b, s = _csv_num(r.get("estimated_buy_notional")), _csv_num(r.get("estimated_sell_notional"))
        if b is None or s is None:
            continue
        e = out.setdefault(day, {"date": day, "dark_buy": 0.0, "dark_sell": 0.0, "net_flow": 0.0,
                                 "tickers": [], "source": "repo_csv", "basis": "offexchange_nbbo_estimate"})
        e["dark_buy"] += b
        e["dark_sell"] += s
        e["tickers"].append(str(r.get("ticker") or "").strip().upper())
    for e in out.values():
        e["dark_buy"], e["dark_sell"] = round(e["dark_buy"], 2), round(e["dark_sell"], 2)
        e["net_flow"] = round(e["dark_buy"] - e["dark_sell"], 2)
        e["tickers"] = sorted(set(e["tickers"]))
    return out


def merge_daily_history(baseline: dict, live: list[dict] | dict, limit: int = BRIDGE_SHOW) -> list[dict]:
    """CSV 底图在下，实时落盘 JSON 在上：同一天以实时记录为准。按日期排序，保留最近 limit 个交易日。"""
    merged = {k: dict(v) | {"date": k} for k, v in (baseline or {}).items() if isinstance(v, dict)}
    rows = live.values() if isinstance(live, dict) else (live or [])
    for v in rows:
        if isinstance(v, dict) and _is_day(v.get("date")):
            merged[str(v["date"])] = dict(v) | {"source": v.get("source", "live")}
    return [merged[k] for k in sorted(merged)[-limit:]]


# ---------- 本地日线均线 SMA20 / SMA50 / SMA200（只读 data/kline，零额外接口） ----------
SMA_WINDOWS = (20, 50, 200)
_sma_cache: dict = {}


def daily_smas(root: Path, ticker: str) -> dict:
    """从 data/kline/<TICKER>.csv（没有则 data/kline_long/）的日收盘价算简单均线。

    只返回数据足够的均线（例如不足 200 个交易日就不给 sma200）；文件缺失 / 损坏返回 {}。按文件修改时间缓存。
    """
    import csv
    t = str(ticker or "").strip().upper()
    if not t or not re.fullmatch(r"[A-Z0-9.\-]{1,12}", t):
        return {}
    path = Path(root) / "data" / "kline" / f"{t}.csv"
    if not path.is_file():
        path = Path(root) / "data" / "kline_long" / f"{t}.csv"
    try:
        st = path.stat()
    except OSError:
        return {}
    key = (str(path), st.st_mtime_ns, st.st_size)
    hit = _sma_cache.get(str(path))
    if hit and hit[0] == key:
        return dict(hit[1])
    closes: list[float] = []
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            rd = csv.reader(f)
            header = next(rd, None) or []
            col_i = next((i for i, c in enumerate(header) if c and c.strip().lower() in ("close", "收盘", "收盘价")), None)
            dcol_i = next((i for i, c in enumerate(header) if c and c.strip().lower() in ("日期", "date")), None)
            if col_i is None:
                return {}
            if dcol_i is not None:
                pairs: list[tuple[str, float]] = []
                prev_d = ""
                sorted_ok = True
                for row in rd:
                    if len(row) <= col_i or len(row) <= dcol_i:
                        continue
                    v = _csv_num(row[col_i])
                    if v is not None and v > 0:
                        d = row[dcol_i]
                        if d < prev_d:
                            sorted_ok = False
                        prev_d = d
                        pairs.append((d, v))
                if not sorted_ok:
                    pairs.sort(key=lambda x: x[0])
                closes = [v for _, v in pairs]
            else:
                for row in rd:
                    if len(row) <= col_i:
                        continue
                    v = _csv_num(row[col_i])
                    if v is not None and v > 0:
                        closes.append(v)
    except Exception:  # noqa: BLE001
        return {}
    out = {f"sma{n}": round(sum(closes[-n:]) / n, 2) for n in SMA_WINDOWS if len(closes) >= n}
    if len(_sma_cache) > 1024:
        _sma_cache.clear()
    _sma_cache[str(path)] = (key, dict(out))
    return out


# ---------- GB45: 单票透视卡（UW Ticker Overview，只用内存状态 + 本地文件，零额外接口） ----------
def _sym_ok(symbol) -> str:
    t = str(symbol or "").strip().upper()
    return t if re.fullmatch(r"[A-Z0-9.\-]{1,12}", t) else ""


def ticker_flow_summary(orders: list[dict], symbol: str) -> dict:
    """该股今日期权大单：Net Call / Net Put（按资金流口径，剔除箱式、Stock-Tied、宽价差、方向不明）、净权利金、笔数、偏多 / 偏空占比。"""
    t = _sym_ok(symbol)
    rows = [o for o in orders or [] if str(o.get("ticker") or "").upper() == t]
    nc = npu = 0.0
    bull = bear = 0
    for o in rows:
        if flow_eligible(o):
            a, b = contribution(o)
            nc += a
            npu += b
        tier = direction_tier(o)
        bull += tier == "bull"
        bear += tier == "bear"
    decided = bull + bear
    return {"net_call": round(nc, 2), "net_put": round(npu, 2), "net_flow": round(nc - npu, 2),
            "order_count": len(rows), "bull_count": bull, "bear_count": bear,
            "bull_share": round(bull / decided * 100, 1) if decided else None,
            "bear_share": round(bear / decided * 100, 1) if decided else None}


def ticker_dark_summary(rows: list[dict], symbol: str) -> dict:
    """该股今日暗池大单：BUY / SELL / 净流与笔数。没有暗池大单时 print_count = 0（页面自动隐藏）。"""
    t = _sym_ok(symbol)
    mine = [r for r in rows or [] if str(r.get("ticker") or "").upper() == t and dark_big_enough(r)]
    s = _dark_series(mine)
    shown = [r for r in mine if dark_row_visible(r)]
    return {"dark_buy": s["dark_buy"], "dark_sell": s["dark_sell"], "net_flow": s["net_flow"],
            "trade_count": s["trade_count"], "print_count": len(shown)}


def ticker_levels(wall: dict | None, spot) -> dict:
    """Call Wall / Put Wall / Gamma Flip（离现价超过 25% 不给）。缺失的键直接不返回。"""
    w = wall if isinstance(wall, dict) else {}
    out: dict = {}
    for k in ("call_wall", "put_wall"):
        v = _fnum(w.get(k))
        if v is not None and v > 0:
            out[k] = v
    ref = spot if spot is not None else w.get("spot")
    gf = w.get("gamma_flip")
    if gf is not None:
        gf = sane_flip(gf, ref)
        gf = _fnum(gf) if gf is not None else None
        if gf is not None and gf > 0:
            out["gamma_flip"] = gf
    return out


def ticker_overview(root: Path, symbol: str, orders: list[dict], dark_rows: list[dict], walls: dict,
                   spot=None, expected: dict | None = None, with_sma: bool = True) -> dict:
    t = _sym_ok(symbol)
    if not t:
        return {"error": "bad symbol"}
    wall = (walls or {}).get(t) if isinstance(walls, dict) else None
    wall = wall if isinstance(wall, dict) else {}
    px = _fnum(spot)
    if px is None or px <= 0:
        px = _fnum(wall.get("spot"))
    if px is None or px <= 0:
        spots = [_fnum(o.get("spot")) for o in orders or [] if str(o.get("ticker") or "").upper() == t]
        spots = [s for s in spots if s is not None and s > 0]
        px = spots[-1] if spots else None
    out: dict = {"symbol": t, "spot": round(px, 2) if px is not None and px > 0 else None}
    if with_sma:
        try:
            for k, v in daily_smas(root, t).items():
                out[k] = v
        except Exception:  # noqa: BLE001
            pass
    out |= ticker_levels(wall, out["spot"])
    em = expected or {}
    if em.get("expected_move_pct") is not None:
        for k in ("expected_move_pct", "expected_move_low", "expected_move_high", "em_source"):
            if em.get(k) is not None:
                out[k] = em[k]
    out["options"] = ticker_flow_summary(orders, t)
    out["dark"] = ticker_dark_summary(dark_rows, t)
    return out
