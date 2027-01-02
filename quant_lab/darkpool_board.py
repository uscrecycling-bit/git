"""场外（含暗池）大单看板：单笔 ≥ 500 万美元的场外成交按股票汇总。观察用，0 票。

- 场外 = 交易所代码 D（FINRA ADF/TRF），含暗池和券商内部化，不能称“纯暗池”。
- 方向：与成交**之前** 1 秒内最近一条 NBBO 比，≥ ask 算买，≤ bid 算卖；价差内部、
  无有效报价、特殊条件码（均价、衍生定价、迟报等）、收盘后成交一律“未知”，不硬分。
- 未知单不猜单笔买卖，只算“大单成本”（成交均价），看收盘价在成本上方还是下方。只用组合单（7/V）和价差中间单；
  均价、衍生定价、迟报等成交的价格不是当时市价，不进成本。“承接 / 派发”是观察标签，未经检验；
  尾盘上涨本来就会让收盘价高于当天均价，所以同时给出全天 VWAP 作对照。
- 参考买卖（ref_*，看板图用）：Lee-Ready，每笔都分。成交价高于成交前买卖中间价算买，低于算卖；正好在中间或没有有效报价，
  看比上一个不同的成交价高还是低。组合单和收盘后的单也照样分，不可分占比另列在 CSV。
- 收盘后大单不定方向，下一交易日看开盘和收盘是否站上它的成交均价。
- 场外成交可能延迟上报，时间戳附近的报价不一定是撮合时的报价，方向只是推断。
- 逐笔只在内存处理，只输出按股票的派生汇总。
"""
from __future__ import annotations

import pandas as pd

from quant_lab import alpaca_data as ad
# Live / resolve lookback: latest valid NBBO strictly before the print.
QUOTE_LOOKBACK_RTH_S = 60.0
QUOTE_LOOKBACK_EXT_S = 300.0

BIG = 5_000_000
ULTRA = 50_000_000
PRE_OPEN = pd.Timedelta(hours=5, minutes=30)  # 盘前 04:00 起；只作对账列，不计入总额
AFTER_CLOSE = pd.Timedelta(minutes=30)  # 收盘后继续收 30 分钟：收盘价大宗和补报
VOID = {"canceled", "cancelled", "incorrect"}
MIN_CLASSIFIED = 0.5  # 盘中大单金额至少一半能分出方向，才给整体偏买 / 偏卖
CONTINGENT = {"7", "V"}  # 组合单（股票腿），价格仍是当时市价附近
COST_MIN = 20_000_000  # 未知单不到 2000 万或少于 2 笔，不给成本结论
BAND = 0.002  # 距成本 ±0.2% 以内算贴近
MAX_GAP = 0.3  # 隔日价格差超过 30% 视为拆股等，不比较
SIDES = ("buy", "sell", "unknown")


def _iso_ns(t: pd.Timestamp) -> str:
    return t.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.") + f"{t.microsecond * 1000 + t.nanosecond:09d}Z"


def big_prints(symbol: str, bounds, session=None, floor: float = BIG) -> list[dict]:
    """逐页读取成交，只留场外大单，避免把 SPY 全天逐笔放进内存。"""
    params = {"start": ad._iso(bounds[0] - PRE_OPEN), "end": ad._iso(bounds[1] + AFTER_CLOSE), "limit": 10000, "feed": "sip"}
    out, last, prev = [], None, None  # prev = 上一个不同的成交价（全部成交，不只场外）
    for page in ad._paged(f"{ad.BASE}/{symbol}/trades", params, "trades", session):
        for r in page:
            if last is not None and r["p"] != last:
                prev = last
            last = r["p"]
            if r.get("x") != ad.OFF_EXCHANGE or r["p"] * r["s"] < floor:
                continue
            trade_id = r.get("i", r.get("id", r.get("trade_id")))
            out.append({"time": pd.Timestamp(r["t"]).tz_convert(ad.NY), "price": float(r["p"]), "size": float(r["s"]),
                        "notional": float(r["p"] * r["s"]), "conditions": r.get("c") or [], "void": r.get("u") in VOID, "prev_price": prev,
                        "trade_id": None if trade_id in (None, "") else str(trade_id)})
    return out


def quote_lookback_s(t: pd.Timestamp) -> float:
    """Regular hours: 60s. Extended / overnight: 300s. Premarket quotes can be several seconds old."""
    ts = pd.Timestamp(t)
    if ts.tzinfo is None:
        ts = ts.tz_localize(ad.NY)
    else:
        ts = ts.tz_convert(ad.NY)
    clock = ts.hour * 60 + ts.minute + ts.second / 60.0
    if (9 * 60 + 30) <= clock < (16 * 60):
        return QUOTE_LOOKBACK_RTH_S
    return QUOTE_LOOKBACK_EXT_S


def _quote_ts(q: dict) -> pd.Timestamp | None:
    try:
        qt = pd.Timestamp(q["t"])
    except Exception:  # noqa: BLE001
        return None
    if qt.tzinfo is None:
        qt = qt.tz_localize("UTC")
    return qt


def prior_quote(symbol: str, t: pd.Timestamp, session=None, lookback_s: float | None = None) -> dict | None:
    """Latest valid SIP NBBO strictly before execution time. Records quote ts and age."""
    ts = pd.Timestamp(t)
    if ts.tzinfo is None:
        ts = ts.tz_localize(ad.NY)
    lookback = float(lookback_s if lookback_s is not None else quote_lookback_s(ts))
    start = ts - pd.Timedelta(seconds=lookback)
    trade_utc = ts.tz_convert("UTC")
    params = {"start": _iso_ns(start), "end": _iso_ns(ts), "limit": 1000,
              "feed": "sip", "sort": "desc"}
    for page in ad._paged(f"{ad.BASE}/{symbol}/quotes", params, "quotes", session):
        for q in page or []:
            qt = _quote_ts(q)
            if qt is None or qt >= trade_utc:
                continue
            try:
                bp, ap = float(q.get("bp") or 0), float(q.get("ap") or 0)
            except (TypeError, ValueError):
                continue
            if bp > 0 and ap > 0 and ap >= bp:
                age = (trade_utc - qt.tz_convert("UTC")).total_seconds()
                return {**q, "bp": bp, "ap": ap, "t": q.get("t"), "quote_age_s": age}
    return None


def side_of(price: float, q: dict | None) -> str:
    bid, ask = (q or {}).get("bp") or 0, (q or {}).get("ap") or 0
    if not 0 < bid < ask:
        return "unknown"
    return "buy" if price >= ask else "sell" if price <= bid else "unknown"


def ref_side(price: float, q: dict | None, prev_price: float | None) -> str:
    """Lee-Ready：先比中间价，分不出再看上一个不同的成交价。"""
    bid, ask = (q or {}).get("bp") or 0, (q or {}).get("ap") or 0
    mid = (bid + ask) / 2 if 0 < bid <= ask else None
    base = mid if mid is not None and abs(price - mid) > 1e-9 else prev_price
    return "unknown" if base is None or price == base else "buy" if price > base else "sell"


def tag(prints: list[dict], close: pd.Timestamp, quote) -> list[dict]:
    out = []
    for p in prints:
        after = p["time"] >= close
        special = bool(ad.SKIP_CONDITIONS.intersection(p["conditions"]))
        q = quote(p["time"])
        side = "unknown" if after or special else side_of(p["price"], q)
        out.append({**p, "after": after, "special": special, "side": side, "ref": ref_side(p["price"], q, p.get("prev_price"))})
    return out


def vwap(rows: list[dict]) -> float | None:
    size = sum(p["size"] for p in rows)
    return sum(p["notional"] for p in rows) / size if size else None


def position(price: float | None, cost: float | None) -> str:
    if not price or not cost:
        return ""
    gap = price / cost - 1
    return "站上" if gap > BAND else "跌破" if gap < -BAND else "贴近"


def cost_view(tagged: list[dict], close_price: float | None, day_vwap: float | None) -> dict:
    """未知单的大单成本与收盘价位置。"""
    unknown = [p for p in tagged if not p["after"] and p["side"] == "unknown"]
    usable = [p for p in unknown if not (ad.SKIP_CONDITIONS.intersection(p["conditions"]) - CONTINGENT)]
    notional = sum(p["notional"] for p in usable)
    cost = vwap(usable) if len(usable) >= 2 and notional >= COST_MIN else None
    where = position(close_price, cost)
    return {"cost_trades": len(usable), "cost_notional": float(notional), "unknown_cost": cost, "close": close_price,
            "day_vwap": day_vwap, "close_vs_cost": round(close_price / cost - 1, 5) if cost and close_price else None,
            "close_vs_vwap": round(close_price / day_vwap - 1, 5) if day_vwap and close_price else None,
            "cost_view": {"站上": "承接", "跌破": "派发", "贴近": "贴近"}.get(where, "样本少"),
            "after_cost": vwap([p for p in tagged if p["after"]])}


def follow_up(prev_after_cost: float | None, open_price: float | None, close_price: float | None) -> dict:
    """上一交易日收盘后大单的成交均价，今天开盘 / 收盘在哪一边。"""
    ok = bool(prev_after_cost and prev_after_cost > 0 and open_price and close_price
              and abs(open_price / prev_after_cost - 1) <= MAX_GAP)
    return {"prev_after_cost": prev_after_cost if ok else None,
            "open_vs_prev_after": position(open_price, prev_after_cost) if ok else "",
            "close_vs_prev_after": position(close_price, prev_after_cost) if ok else ""}


def summarize(symbol: str, session_date, tagged: list[dict], pre: list[dict] = ()) -> dict:
    row = {"session_date": str(pd.Timestamp(session_date).date()), "ticker": symbol, "trades": len(tagged),
           "notional": sum(p["notional"] for p in tagged)}
    day = [p for p in tagged if not p["after"]]
    for s in SIDES:
        mine = [p for p in day if p["side"] == s]
        row[f"{s}_notional"] = sum(p["notional"] for p in mine)
        row[f"ultra_{s}"] = sum(p["notional"] >= ULTRA for p in mine)
        row[f"big_{s}"] = sum(p["notional"] < ULTRA for p in mine)
    for s in SIDES[:2]:
        mine = [p for p in tagged if p["ref"] == s]
        row[f"ref_{s}_trades"], row[f"ref_{s}_notional"] = len(mine), float(sum(p["notional"] for p in mine))
        row[f"ref_ultra_{s}"] = sum(p["notional"] >= ULTRA for p in mine)
        row[f"ref_big_{s}"] = sum(p["notional"] < ULTRA for p in mine)
    ref_total = row["ref_buy_notional"] + row["ref_sell_notional"]
    row["ref_buy_share"] = round(row["ref_buy_notional"] / ref_total, 4) if ref_total else None
    row["ref_lean"] = ("" if not ref_total or row["ref_buy_notional"] == row["ref_sell_notional"]
                       else "买" if row["ref_buy_notional"] > row["ref_sell_notional"] else "卖")
    after = [p for p in tagged if p["after"]]
    row["after_trades"], row["after_notional"] = len(after), sum(p["notional"] for p in after)
    row["after_ultra"] = sum(p["notional"] >= ULTRA for p in after)
    row["pre_trades"], row["pre_notional"] = len(pre), float(sum(p["notional"] for p in pre))
    codes: dict[str, float] = {}
    for p in day:
        for c in sorted(ad.SKIP_CONDITIONS.intersection(p["conditions"])):
            codes[c] = codes.get(c, 0.0) + p["notional"]
    row["special_codes"] = " ".join(f"{c}:{v / 1e6:.0f}M" for c, v in sorted(codes.items(), key=lambda x: -x[1]))
    row["special_notional"] = sum(p["notional"] for p in day if p["special"])
    known, total = row["buy_notional"] + row["sell_notional"], sum(p["notional"] for p in day)
    row["classified_fraction"] = round(known / total, 4) if total else None
    row["lean"] = ("不明" if not total or known / total < MIN_CLASSIFIED or row["buy_notional"] == row["sell_notional"]
                   else "偏买" if row["buy_notional"] > row["sell_notional"] else "偏卖")
    row["unsignable_share"] = round((row["special_notional"] + row["after_notional"]) / row["notional"], 4) if row["notional"] else None
    row["latest"] = max(p["time"] for p in tagged).strftime("%H:%M:%S") if tagged else ""
    return {k: round(v, 2) if isinstance(v, float) and k not in {"classified_fraction", "ref_buy_share", "unsignable_share"} else v for k, v in row.items()}


def day_bar(symbol: str, session_date, close: pd.Timestamp, session=None) -> dict:
    """当日不复权日线，和逐笔成交价同口径。end 用收盘时刻：只写日期会算到当天 24:00，免费档返回 403。"""
    day = str(pd.Timestamp(session_date).date())
    params = {"timeframe": "1Day", "start": ad._iso(day), "end": ad._iso(close), "adjustment": "raw", "feed": "sip", "limit": 1}
    bars = ad._get(f"{ad.BASE}/{symbol}/bars", params, session).get("bars") or []
    if not bars or str(pd.Timestamp(bars[0]["t"]).tz_convert(ad.NY).date()) != day:
        return {}
    return {"open": bars[0]["o"], "close": bars[0]["c"], "vwap": bars[0].get("vw")}


def build(symbol: str, session_date, bounds, session=None, prev_after_cost: float | None = None) -> dict:
    found = big_prints(symbol, bounds, session)
    void = [p for p in found if p["void"]]
    prints = [p for p in found if not p["void"]]
    pre = [p for p in prints if p["time"] < bounds[0]]
    regular = [p for p in prints if p["time"] >= bounds[0]]
    tagged = tag(regular, bounds[1], lambda t: prior_quote(symbol, t, session))
    bar = day_bar(symbol, session_date, bounds[1], session)
    row = summarize(symbol, session_date, tagged, pre)
    extra = {"void_trades": len(void), "void_notional": float(sum(p["notional"] for p in void)),
             **cost_view(tagged, bar.get("close"), bar.get("vwap")),
             **follow_up(prev_after_cost, bar.get("open"), bar.get("close"))}
    pct = {"close_vs_cost", "close_vs_vwap"}
    return row | {k: round(v, 4) if isinstance(v, float) and k not in pct else v for k, v in extra.items()}
