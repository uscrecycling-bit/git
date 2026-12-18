"""场外成交（TRF/ADF，含暗池）主动方向估算 —— 观察用，不进正式评分。

方法（见 shared/设计/SQRC-暗池数据接通与方向估算-P0.md）：
- 只取常规时段、交易所代码 D（FINRA ADF/TRF）、不含特殊条件码、非收盘竞价的成交。
- 每笔成交与其**之前**最近一条 NBBO 报价匹配（merge_asof backward，绝不用未来报价）。
- 成交价 ≥ ask → 主动买代理；≤ bid → 主动卖代理；价差内部、报价陈旧、锁盘/交叉盘、无报价 → unknown。
- unknown 不记作零，也不强行分方向；输出覆盖率。买 + 卖 + unknown = 合格成交额（守恒）。
- 代码 D 包含 ATS 和券商内部化（非 ATS），不能称“纯暗池”，也不能称“机构净买”。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant_lab import alpaca_data as ad

MAX_QUOTE_AGE_S = 1.0
BLOCK_DOLLARS = 1_000_000


def quotes(symbol: str, start, end, session=None) -> pd.DataFrame:
    """SIP NBBO 报价：bid, ask（纽约时间索引）。只保留需要的列，省内存。"""
    params = {"start": ad._iso(start), "end": ad._iso(end), "limit": 10000, "feed": "sip"}
    ts, bp, ap = [], [], []
    for page in ad._paged(f"{ad.BASE}/{symbol}/quotes", params, "quotes", session):
        for q in page:
            ts.append(q["t"])
            bp.append(q.get("bp", np.nan))
            ap.append(q.get("ap", np.nan))
    if not ts:
        return pd.DataFrame(columns=["bid", "ask"])
    d = pd.DataFrame({"bid": np.asarray(bp, float), "ask": np.asarray(ap, float)},
                     index=pd.to_datetime(pd.Series(ts), utc=True).dt.tz_convert(ad.NY))
    return d.sort_index()


def eligible_off_exchange(t: pd.DataFrame) -> pd.DataFrame:
    """t 为 alpaca_data.classify() 的输出。"""
    return t.loc[t["off_exchange"] & t["direction_eligible"]].copy()


def match_quotes(off: pd.DataFrame, q: pd.DataFrame, max_age_s: float = MAX_QUOTE_AGE_S) -> pd.DataFrame:
    off = off.sort_index()
    if off.empty:
        out = off.copy()
        for c in ("bid", "ask", "quote_age_s"):
            out[c] = pd.Series(dtype=float)
        out["side"] = pd.Series(dtype=object)
        return out
    left = off.reset_index(names="time")
    if q.empty:
        right = pd.DataFrame({"qtime": pd.Series(dtype=left["time"].dtype), "bid": [], "ask": []})
    else:
        right = q.reset_index(names="qtime")[["qtime", "bid", "ask"]]
        right["qtime"] = right["qtime"].astype(left["time"].dtype)
    m = pd.merge_asof(left, right, left_on="time", right_on="qtime", direction="backward", allow_exact_matches=True)
    m["quote_age_s"] = (m["time"] - m["qtime"]).dt.total_seconds()
    valid = m["bid"].gt(0) & m["ask"].gt(0) & m["ask"].gt(m["bid"]) & m["quote_age_s"].le(max_age_s)
    side = np.where(valid & (m["price"] >= m["ask"]), "buy",
                    np.where(valid & (m["price"] <= m["bid"]), "sell", "unknown"))
    m["side"] = side
    m["inside_spread"] = valid & (m["price"] > m["bid"]) & (m["price"] < m["ask"])
    m["invalid_quote"] = ~valid
    return m.set_index("time")


def daily_summary(m: pd.DataFrame, session_date, ticker: str, total_off_volume: float | None = None) -> dict:
    notional = m["price"] * m["size"]
    by = notional.groupby(m["side"]).sum() if len(m) else pd.Series(dtype=float)
    buy, sell, unk = (float(by.get(k, 0.0)) for k in ("buy", "sell", "unknown"))
    elig = float(notional.sum())
    block = notional >= BLOCK_DOLLARS
    bb = float(notional[block & m["side"].eq("buy")].sum()) if len(m) else 0.0
    bs = float(notional[block & m["side"].eq("sell")].sum()) if len(m) else 0.0
    age = m["quote_age_s"].dropna()
    return {
        "session_date": str(pd.Timestamp(session_date).date()),
        "ticker": ticker,
        "source": "alpaca_sip_trades+quotes",
        "scope": "TRF/ADF(D) 常规时段 合格成交；含 ATS 与内部化",
        "off_trades": int(len(m)),
        "off_volume": float(m["size"].sum()) if len(m) else 0.0,
        "off_notional": round(elig, 2),
        "estimated_buy_notional": round(buy, 2),
        "estimated_sell_notional": round(sell, 2),
        "unknown_notional": round(unk, 2),
        "inside_spread_notional": round(float(notional[m["inside_spread"]].sum()) if len(m) else 0.0, 2),
        "invalid_quote_notional": round(float(notional[m["invalid_quote"]].sum()) if len(m) else 0.0, 2),
        "classified_notional_fraction": round((buy + sell) / elig, 4) if elig else np.nan,
        "net_aggressor_estimate": round(buy - sell, 2),
        "block_buy_notional": round(bb, 2),
        "block_sell_notional": round(bs, 2),
        "quote_age_median_ms": round(float(age.median()) * 1000, 3) if len(age) else np.nan,
        "quote_age_p95_ms": round(float(age.quantile(0.95)) * 1000, 3) if len(age) else np.nan,
        "max_quote_age_s": MAX_QUOTE_AGE_S,
        "complete": True,
        "quality_status": "ok" if elig and (buy + sell) / elig >= 0.05 else "low_coverage",
    }


def price_levels(m: pd.DataFrame, session_date, ticker: str, pct: float = 0.005) -> pd.DataFrame:
    """按真实逐笔成交价分档（默认 0.5%），每档买/卖/未知成交额。"""
    if m.empty:
        return pd.DataFrame()
    ref = float(m["price"].median())
    step = ref * pct
    lvl = (np.floor(m["price"] / step) * step).round(2)
    n = m["price"] * m["size"]
    g = pd.DataFrame({"level": lvl, "side": m["side"], "n": n}).pivot_table(index="level", columns="side", values="n", aggfunc="sum", fill_value=0.0)
    for c in ("buy", "sell", "unknown"):
        if c not in g:
            g[c] = 0.0
    g = g[["buy", "sell", "unknown"]].round(2).reset_index()
    g.insert(0, "ticker", ticker)
    g.insert(0, "session_date", str(pd.Timestamp(session_date).date()))
    return g
