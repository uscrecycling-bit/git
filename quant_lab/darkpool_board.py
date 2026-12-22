"""场外（含暗池）大单看板：单笔 ≥ 500 万美元的场外成交按股票汇总。观察用，0 票。

- 场外 = 交易所代码 D（FINRA ADF/TRF），含暗池和券商内部化，不能称“纯暗池”。
- 方向：与成交**之前** 1 秒内最近一条 NBBO 比，≥ ask 算买，≤ bid 算卖；价差内部、
  无有效报价、特殊条件码（均价、衍生定价、迟报等）、收盘后成交一律“未知”，不硬分。
- 场外成交可能延迟上报，时间戳附近的报价不一定是撮合时的报价，方向只是推断。
- 逐笔只在内存处理，只输出按股票的派生汇总。
"""
from __future__ import annotations

import pandas as pd

from quant_lab import alpaca_data as ad
from quant_lab.darkpool_direction import MAX_QUOTE_AGE_S

BIG = 5_000_000
ULTRA = 50_000_000
PRE_OPEN = pd.Timedelta(hours=5, minutes=30)  # 盘前 04:00 起；只作对账列，不计入总额
AFTER_CLOSE = pd.Timedelta(minutes=10)  # 收盘后继续收 10 分钟：收盘价大宗和补报
VOID = {"canceled", "cancelled", "incorrect"}
MIN_CLASSIFIED = 0.5  # 盘中大单金额至少一半能分出方向，才给整体偏买 / 偏卖
SIDES = ("buy", "sell", "unknown")


def _iso_ns(t: pd.Timestamp) -> str:
    return t.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.") + f"{t.microsecond * 1000 + t.nanosecond:09d}Z"


def big_prints(symbol: str, bounds, session=None) -> list[dict]:
    """逐页读取成交，只留场外大单，避免把 SPY 全天逐笔放进内存。"""
    params = {"start": ad._iso(bounds[0] - PRE_OPEN), "end": ad._iso(bounds[1] + AFTER_CLOSE), "limit": 10000, "feed": "sip"}
    out = []
    for page in ad._paged(f"{ad.BASE}/{symbol}/trades", params, "trades", session):
        for r in page:
            if r.get("x") != ad.OFF_EXCHANGE or r.get("u") in VOID or r["p"] * r["s"] < BIG:
                continue
            out.append({"time": pd.Timestamp(r["t"]).tz_convert(ad.NY), "price": float(r["p"]), "size": float(r["s"]),
                        "notional": float(r["p"] * r["s"]), "conditions": r.get("c") or []})
    return out


def prior_quote(symbol: str, t: pd.Timestamp, session=None) -> dict | None:
    """成交前最近一条报价；严格早于成交时间。"""
    params = {"start": _iso_ns(t - pd.Timedelta(seconds=MAX_QUOTE_AGE_S)), "end": _iso_ns(t), "limit": 10,
              "feed": "sip", "sort": "desc"}
    for q in ad._get(f"{ad.BASE}/{symbol}/quotes", params, session).get("quotes") or []:
        if pd.Timestamp(q["t"]) < t:
            return q
    return None


def side_of(price: float, q: dict | None) -> str:
    bid, ask = (q or {}).get("bp") or 0, (q or {}).get("ap") or 0
    if not 0 < bid < ask:
        return "unknown"
    return "buy" if price >= ask else "sell" if price <= bid else "unknown"


def tag(prints: list[dict], close: pd.Timestamp, quote) -> list[dict]:
    out = []
    for p in prints:
        after = p["time"] >= close
        special = bool(ad.SKIP_CONDITIONS.intersection(p["conditions"]))
        side = "unknown" if after or special else side_of(p["price"], quote(p["time"]))
        out.append({**p, "after": after, "special": special, "side": side})
    return out


def summarize(symbol: str, session_date, tagged: list[dict], pre: list[dict] = ()) -> dict:
    row = {"session_date": str(pd.Timestamp(session_date).date()), "ticker": symbol, "trades": len(tagged),
           "notional": sum(p["notional"] for p in tagged)}
    day = [p for p in tagged if not p["after"]]
    for s in SIDES:
        mine = [p for p in day if p["side"] == s]
        row[f"{s}_notional"] = sum(p["notional"] for p in mine)
        row[f"ultra_{s}"] = sum(p["notional"] >= ULTRA for p in mine)
        row[f"big_{s}"] = sum(p["notional"] < ULTRA for p in mine)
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
    row["latest"] = max(p["time"] for p in tagged).strftime("%H:%M:%S") if tagged else ""
    return {k: round(v, 2) if isinstance(v, float) and k != "classified_fraction" else v for k, v in row.items()}


def build(symbol: str, session_date, bounds, session=None) -> dict:
    prints = big_prints(symbol, bounds, session)
    pre = [p for p in prints if p["time"] < bounds[0]]
    regular = [p for p in prints if p["time"] >= bounds[0]]
    return summarize(symbol, session_date, tag(regular, bounds[1], lambda t: prior_quote(symbol, t, session)), pre)
