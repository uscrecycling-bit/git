"""每日扫描器：Gamma Squeeze 突破 + Martin Luk 买入信号。只发信号给自己，不自动下单。

两个扫描器的信号都标"观察"：规则来自公开资料，还没在我们的数据上回测验证。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant_lab import levels as lv


def read_watchlist(path) -> list[str]:
    out = []
    for line in open(path, encoding="utf-8"):
        t = line.split("#")[0].strip().upper()
        if t:
            out.append(t)
    return list(dict.fromkeys(out))


def ema(s: pd.Series | pd.DataFrame, n: int):
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


# ===================== Gamma Squeeze =====================

def gamma_metrics(chain: pd.DataFrame, spot: float, prev_close: float) -> dict:
    """chain 列：type、strike、openInterest、volume、impliedVolatility、dte（雅虎当日期权链）。
    OI 是当天开盘前的持仓（交易所隔夜更新），所以"call 墙"代表当天开盘时做市商的对冲压力位。"""
    o, issue = lv.clean_options(chain, spot)
    if o.empty:
        return {"问题": issue or "无有效期权数据"}
    near = o[o["dte"] <= 45]
    calls = near[near["type"] == "call"]
    puts = near[near["type"] == "put"]
    lv_out = lv.option_levels(o, spot, iv_ok=not issue, max_dte=45)
    c_oi = calls.groupby("strike")["openInterest"].sum()
    above_prev = c_oi[c_oi.index > prev_close]
    wall_prev = float(above_prev.idxmax()) if len(above_prev) else np.nan   # 昨收上方最大的 call 墙
    crossed = c_oi[(c_oi.index > prev_close) & (c_oi.index <= spot)]          # 今天被突破的行权价
    big = c_oi.quantile(0.8) if len(c_oi) else np.inf
    c_vol, p_vol = calls["volume"].fillna(0).sum(), puts["volume"].fillna(0).sum()
    otm = calls[calls["strike"] > spot]
    return {
        "问题": issue,
        "call墙": lv_out.get("call_wall"),
        "昨收上方call墙": wall_prev,
        "突破call墙": bool(len(crossed) and crossed.max() >= big) or (not np.isnan(wall_prev) and spot > wall_prev),
        "突破的行权价": ",".join(f"{k:g}" for k in crossed[crossed >= big].index) or "",
        "put墙": lv_out.get("put_wall"),
        "GEX": lv_out.get("gex_total", np.nan),
        "翻转位": lv_out.get("gamma_flip", np.nan),
        "认购认沽量比": c_vol / p_vol if p_vol > 0 else np.nan,
        "价外call量/OI": otm["volume"].fillna(0).sum() / max(otm["openInterest"].sum(), 1),
        "call成交量": c_vol,
        "ATM_IV": _atm_iv(near, spot),
        "call_OI": float(calls["openInterest"].sum()),
        "put_OI": float(puts["openInterest"].sum()),
        "PC_OI": float(puts["openInterest"].sum() / max(calls["openInterest"].sum(), 1)),
    }


def _atm_iv(o: pd.DataFrame, spot: float) -> float:
    """最近到期日、离现价最近的行权价上 call/put 隐含波动率的平均。"""
    if o.empty or "impliedVolatility" not in o:
        return np.nan
    exp = o["dte"].min()
    e = o[o["dte"] == exp]
    k = e.iloc[(e["strike"] - spot).abs().argsort()[:2]]["strike"].unique()
    iv = e[e["strike"].isin(k)]["impliedVolatility"]
    iv = iv[(iv > 0.01) & (iv < 5)]
    return float(iv.mean()) if len(iv) else np.nan


def gamma_score(m: dict, ret: float, vol_ratio: float) -> tuple[int, list[str]]:
    """4 个条件：①突破 call 墙 ②负 gamma（做市商追涨对冲）③价外 call 放量（新开仓）④股价放量上涨。"""
    why = []
    if m.get("突破call墙"):
        why.append(f"突破 call 墙 {m.get('突破的行权价') or m.get('昨收上方call墙')}")
    g = m.get("GEX", np.nan)
    if not np.isnan(g) and g < 0:
        why.append("净 GEX 为负")
    if m.get("价外call量/OI", 0) >= 0.5 and (m.get("认购认沽量比") or 0) >= 1.5:
        why.append(f"价外 call 放量（量/OI {m['价外call量/OI']:.1f}，C/P {m['认购认沽量比']:.1f}）")
    if ret >= 0.03 and vol_ratio >= 1.5:
        why.append(f"放量上涨 {ret:+.1%}，量 {vol_ratio:.1f}×")
    return len(why), why


# ===================== Martin Luk =====================

def luk_signals(px: dict[str, pd.DataFrame], adr_min: float = 0.05, rs_top: float = 0.10) -> dict[str, pd.DataFrame]:
    """px：Open/High/Low/Close/Volume 宽表（日线）。返回最后一天触发的信号表和市场状态。

    选股（领涨股）：ADR(20) ≥ 5%；3 个月或 6 个月涨幅在股票池前 10%（Luk 用全市场前 2%，S&P 池子小所以放宽）；
                    收盘 > EMA21 > EMA50，EMA50 向上。
    形态（收盘确认版，盘中 5 分钟/开盘区间突破这里做不到）：
      突破   收盘创 20 日新高；前 10 天收敛（EMA9/21/50 粘合 或 前一天是内包日）；量 ≥ 1.5× 50 日均量；收在当天上 1/3
      EP     跳空 ≥ 8%，量 ≥ 3× 均量，收盘 ≥ 开盘（事件驱动的跳空突破）
      回踩   1/3/6 个月涨 ≥ 30% 的强势股，盘中跌破 EMA9 或 EMA21 后收回其上，收阳（"洗盘后收回"）
    止损 = 当天最低价；仓位 = 0.5% 账户风险 / 止损幅度；止盈跟 9 EMA。
    """
    o, h, l, c, v = (px[k] for k in ("Open", "High", "Low", "Close", "Volume"))
    adr = (h / l - 1).rolling(20, min_periods=15).mean()
    e9, e21, e50 = ema(c, 9), ema(c, 21), ema(c, 50)
    r63, r126 = c / c.shift(63) - 1, c / c.shift(126) - 1
    rs = pd.concat([r63.rank(axis=1, pct=True), r126.rank(axis=1, pct=True)]).groupby(level=0).max()
    trend = (c > e21) & (e21 > e50) & (e50 > e50.shift(5))
    leader = (adr >= adr_min) & (rs >= 1 - rs_top) & trend
    vol50 = v.rolling(50, min_periods=30).mean().shift(1)
    vr = v / vol50
    rng = (h - l).replace(0, np.nan)
    close_pos = (c - l) / rng
    hi20 = h.rolling(20).max().shift(1)
    conv = ((e9 - e21).abs() / c < 0.02) & ((e21 - e50).abs() / c < 0.04)
    inside = (h.shift(1) <= h.shift(2)) & (l.shift(1) >= l.shift(2))
    tight = conv.shift(1).rolling(10).max().astype(bool) | inside
    brk = leader & (c > hi20) & tight & (vr >= 1.5) & (close_pos >= 2 / 3)
    gap = o / c.shift(1) - 1
    ep = (gap >= 0.08) & (vr >= 3) & (c >= o) & (adr >= adr_min * 0.6)
    strong = (pd.concat([c / c.shift(n) - 1 for n in (21, 63, 126)]).groupby(level=0).max() >= 0.30)
    flush = ((l < e9) & (c > e9)) | ((l < e21) & (c > e21))
    pull = strong & trend & flush & (c > o) & (adr >= adr_min * 0.8)

    return {"突破": brk, "EP跳空": ep, "回踩收回": pull, "leader": leader, "adr": adr, "rs": rs, "vr": vr,
            "e9": e9, "r63": r63, "c": c, "l": l}


def luk_scan(px: dict[str, pd.DataFrame], spy: pd.Series, adr_min: float = 0.05, rs_top: float = 0.10) -> tuple[pd.DataFrame, dict]:
    """最后一天触发的信号表 + 市场状态（规则见 luk_signals）。"""
    S = luk_signals(px, adr_min, rs_top)
    brk, ep, pull, leader, adr, rs, vr, e9, r63, c, l = (S[k] for k in ("突破", "EP跳空", "回踩收回", "leader", "adr", "rs", "vr", "e9", "r63", "c", "l"))
    d = c.index[-1]
    rows = []
    for name, sig in (("突破", brk), ("EP跳空", ep), ("回踩收回", pull)):
        hit = sig.loc[d]
        for t in hit[hit.fillna(False)].index:
            risk = c.at[d, t] / l.at[d, t] - 1
            rows.append({"代码": t, "形态": name, "收盘": c.at[d, t], "止损(当日低)": l.at[d, t],
                         "止损幅度": risk, "建议仓位(0.5%风险)": min(0.005 / risk, 0.25) if risk > 0 else np.nan,
                         "9EMA": e9.at[d, t], "ADR": adr.at[d, t], "RS分位": rs.at[d, t],
                         "量比": vr.at[d, t], "3月涨幅": r63.at[d, t],
                         "备注": "止损 >5% 太宽：等回踩或用盘中 5 分钟K线低点" if risk > 0.05 else ""})
    sig = pd.DataFrame(rows)
    n_lead = leader.sum(axis=1)
    sp21 = ema(spy, 21)
    market = {"日期": d, "领涨股数": int(n_lead.iloc[-1]), "20天前领涨股数": int(n_lead.iloc[-21]) if len(n_lead) > 21 else None,
              "SPY>21EMA": bool(spy.iloc[-1] > sp21.iloc[-1]), "SPY>50日均线": bool(spy.iloc[-1] > spy.rolling(50).mean().iloc[-1])}
    return sig, market


# ===================== VCP 突破（Minervini）=====================

def vcp_signals(px: dict[str, pd.DataFrame], rs_min: float = 0.70) -> dict[str, pd.DataFrame]:
    """收盘确认版 VCP 突破。
    趋势模板：收盘 > 50 日 > 150 日 > 200 日均线，200 日线 20 天内向上；距 52 周高点 ≤25%，比 52 周低点高 ≥30%；
              3/6 个月涨幅分位 ≥ 70%。
    收缩：把最近 60 天分成 3 段（各 20 天），每段振幅（高−低)/高 依次变小，最后一段 ≤ 12%；
          突破前 10 天平均量 < 50 日均量（缩量）。
    突破：收盘 > 前 20 天最高价（枢轴），量 ≥ 1.4× 50 日均量。
    止损 = 最近 5 天最低价，但最多 8%（Minervini 的上限）；跟 21EMA 出场。
    """
    h, l, c, v = (px[k] for k in ("High", "Low", "Close", "Volume"))
    m50, m150, m200 = (c.rolling(n, min_periods=int(n * 0.8)).mean() for n in (50, 150, 200))
    hi52, lo52 = h.rolling(252, min_periods=200).max(), l.rolling(252, min_periods=200).min()
    r63, r126 = c / c.shift(63) - 1, c / c.shift(126) - 1
    rs = pd.concat([r63.rank(axis=1, pct=True), r126.rank(axis=1, pct=True)]).groupby(level=0).max()
    tmpl = ((c > m50) & (m50 > m150) & (m150 > m200) & (m200 > m200.shift(20))
            & (c >= 0.75 * hi52) & (c >= 1.3 * lo52) & (rs >= rs_min))

    def depth(a, b):  # t-a 到 t-b 天（不含 t）的振幅
        hh = h.shift(b + 1).rolling(a - b).max()
        ll = l.shift(b + 1).rolling(a - b).min()
        return (hh - ll) / hh

    d1, d2, d3 = depth(60, 40), depth(40, 20), depth(20, 0)
    contract = (d1 > d2) & (d2 > d3) & (d3 <= 0.12)
    vol50 = v.rolling(50, min_periods=30).mean().shift(1)
    dry = v.shift(1).rolling(10).mean() < vol50
    pivot = h.shift(1).rolling(20).max()
    brk = tmpl & contract & dry & (c > pivot) & (v >= 1.4 * vol50)
    stop = np.maximum(l.rolling(5).min(), c * 0.92)
    return {"VCP突破": brk, "stop": stop, "trail": ema(c, 21), "c": c, "vr": v / vol50, "rs": rs, "d3": d3}


# ===================== 纸面交易复盘 =====================

def trade_outcome(o: pd.Series, l: pd.Series, c: pd.Series, trail: pd.Series, signal_day, stop: float,
                  max_hold: int = 60, cost: float = 0.001) -> dict:
    """单笔信号按回测同样的规则走一遍：次日开盘买；盘中破止损按止损价（开盘已破按开盘价）；
    收盘跌破移动线 → 次日开盘卖；最多 max_hold 天。还没走完就返回"持有中"和浮动 R。"""
    idx = c.index
    t = idx.searchsorted(pd.Timestamp(signal_day), side="right")  # 信号日之后第一天
    if t >= len(idx):
        return {"状态": "待买入"}
    entry = float(o.iloc[t])
    if not np.isfinite(entry) or entry <= stop:
        return {"状态": "跳空低开放弃", "买入": entry}
    risk = entry - stop
    k = t
    while k < len(idx) and k <= t + max_hold - 1:
        if l.iloc[k] <= stop:
            px = min(float(o.iloc[k]), stop) if k > t else stop
            return _done("止损", entry, px, risk, cost, idx[k], k - t + 1)
        if c.iloc[k] < trail.iloc[k]:
            if k + 1 < len(idx):
                return _done("跌破均线出场", entry, float(o.iloc[k + 1]), risk, cost, idx[k + 1], k - t + 2)
            return {"状态": "明天开盘卖", "买入": entry, "现价": float(c.iloc[k]), "R": (c.iloc[k] - entry) / risk, "持有天": k - t + 1}
        k += 1
    if k > t + max_hold - 1:
        return _done("到期", entry, float(c.iloc[k - 1]), risk, cost, idx[k - 1], max_hold)
    return {"状态": "持有中", "买入": entry, "现价": float(c.iloc[-1]), "R": (float(c.iloc[-1]) - entry) / risk, "持有天": len(idx) - t}


def _done(why, entry, exit_px, risk, cost, day, n):
    pnl = exit_px - entry - cost * (entry + exit_px)
    return {"状态": why, "买入": entry, "卖出": exit_px, "R": pnl / risk, "收益": pnl / entry, "出场日": day, "持有天": n}
