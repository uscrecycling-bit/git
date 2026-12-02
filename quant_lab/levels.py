"""机构阻力位 / 支撑位：把几类"大资金会在意的价位"放在一起，找重合的地方。

来源（全部用免费数据）：
1. 锚定 VWAP   从关键日期（52 周高点、低点、近期放量日、年初、一年前）起的成交量加权均价，
               代表那批买家的平均成本；机构常用它判断谁在赚、谁被套。
2. 成交量分布  按价格统计成交量，成交密集区（HVN）是筹码堆积处，常成为阻力/支撑；
               成交稀疏区（LVN）价格容易快速穿过。
3. 期权        各行权价的未平仓量（OI）和做市商 gamma 估算：看涨 OI 最大的行权价（call wall）
               常像天花板，看跌 OI 最大的（put wall）常像地板。
4. 均线        20/50/100/200 日均线，很多机构规则直接用它们。
5. 整数关口与分析师目标价。

最后把相距 1% 以内的价位合并成一个区域，来源越多、越重要，分数越高。
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


# ---------- 1. 锚定 VWAP ----------
def anchored_vwap(d: pd.DataFrame, anchor) -> float:
    w = d.loc[anchor:]
    tp = (w["High"] + w["Low"] + w["Close"]) / 3
    v = w["Volume"]
    return float((tp * v).sum() / v.sum()) if v.sum() > 0 else float("nan")


def vwap_anchors(d: pd.DataFrame, n_volume_days: int = 3) -> dict[str, pd.Timestamp]:
    last = d.iloc[-252:]
    a = {
        "52周高点起": last["High"].idxmax(),
        "52周低点起": last["Low"].idxmin(),
        "近60日低点起": d.iloc[-60:]["Low"].idxmin(),
        "一年前起": last.index[0],
    }
    ytd = d.index[d.index.year == d.index[-1].year]
    if len(ytd):
        a["年初起"] = ytd[0]
    for dt in d.iloc[-60:]["Volume"].nlargest(n_volume_days).index:
        a[f"放量日{dt.date()}起"] = dt
    return a


# ---------- 2. 成交量分布 ----------
def volume_profile(d: pd.DataFrame, bin_pct: float = 0.005) -> pd.Series:
    """每天的成交量平均摊到当天最高-最低区间，返回 价格 → 成交量。"""
    lo, hi = d["Low"].min(), d["High"].max()
    step = d["Close"].iloc[-1] * bin_pct
    edges = np.arange(lo, hi + step, step)
    centers = (edges[:-1] + edges[1:]) / 2
    prof = np.zeros(len(centers))
    for h, l, v in zip(d["High"].values, d["Low"].values, d["Volume"].values):
        if not (v > 0) or not np.isfinite(h) or not np.isfinite(l):
            continue
        m = (centers >= l) & (centers <= h)
        if not m.any():
            m[np.argmin(np.abs(centers - (h + l) / 2))] = True
        prof[m] += v / m.sum()
    return pd.Series(prof, index=centers)


def hvn_lvn(prof: pd.Series, n: int = 5, smooth: int = 3) -> tuple[list[float], list[float]]:
    """成交密集峰（HVN）和成交稀疏谷（LVN）。"""
    s = prof.rolling(smooth, center=True, min_periods=1).mean()
    v = s.values
    peaks = [i for i in range(1, len(v) - 1) if v[i] >= v[i - 1] and v[i] >= v[i + 1] and v[i] > 0]
    troughs = [i for i in range(1, len(v) - 1) if v[i] <= v[i - 1] and v[i] <= v[i + 1]]
    peaks = sorted(peaks, key=lambda i: -v[i])[:n]
    med = np.median(v[v > 0]) if (v > 0).any() else 0
    troughs = [i for i in troughs if v[i] < 0.5 * med]
    return [float(s.index[i]) for i in sorted(peaks)], [float(s.index[i]) for i in troughs]


# ---------- 3. 期权 ----------
def _bs_gamma(s, k, t, iv, r=0.04):
    if t <= 0 or iv <= 0 or s <= 0 or k <= 0:
        return 0.0
    d1 = (math.log(s / k) + (r + iv * iv / 2) * t) / (iv * math.sqrt(t))
    return math.exp(-d1 * d1 / 2) / math.sqrt(2 * math.pi) / (s * iv * math.sqrt(t))


def clean_options(opt: pd.DataFrame, spot: float) -> tuple[pd.DataFrame, str]:
    """过滤明显错误的期权数据（盘后雅虎常返回错的行权价或 IV）。返回（数据, 问题说明）。"""
    o = opt.copy()
    o = o[(o["strike"] > 0.5 * spot) & (o["strike"] < 1.5 * spot)]
    o = o[o["openInterest"].fillna(0) > 0]
    issue = ""
    if o.empty or o["openInterest"].sum() < 1000:
        return o.iloc[0:0], "未平仓量几乎为 0（数据无效，可能是盘后/周末抓取）"
    near = o.loc[(o["strike"] / spot - 1).abs().nsmallest(6).index]
    med_iv = near["impliedVolatility"].median() if len(near) else np.nan
    if not (0.05 < med_iv < 3):
        issue = f"平值隐含波动率 {med_iv:.0%} 不合理，gamma 估算不可用（OI 仍可参考）"
    return o, issue


def option_levels(opt: pd.DataFrame, spot: float, iv_ok: bool = True, max_dte: int = 45) -> dict:
    """opt 需要列：type(call/put)、strike、openInterest、impliedVolatility、dte。"""
    o = opt[opt["dte"] <= max_dte]
    oi = o.groupby(["type", "strike"])["openInterest"].sum()
    calls = oi.get("call", pd.Series(dtype=float))
    puts = oi.get("put", pd.Series(dtype=float))
    out = {
        "call_wall": float(calls[calls.index > spot].idxmax()) if (calls.index > spot).any() else np.nan,
        "put_wall": float(puts[puts.index < spot].idxmax()) if (puts.index < spot).any() else np.nan,
        "top_calls": calls.sort_values(ascending=False).head(5),
        "top_puts": puts.sort_values(ascending=False).head(5),
    }
    if iv_ok:
        g = []
        for _, r in o.iterrows():
            gm = _bs_gamma(spot, r["strike"], max(r["dte"], 0.5) / 365, r["impliedVolatility"])
            sign = 1 if r["type"] == "call" else -1  # 常见假设：做市商持有客户卖出的看涨、卖给客户看跌
            g.append((r["strike"], sign * gm * r["openInterest"] * 100 * spot * spot * 0.01))
        gex = pd.DataFrame(g, columns=["strike", "gex"]).groupby("strike")["gex"].sum()
        out["gex"] = gex
        out["gex_total"] = float(gex.sum())
        cum = gex.sort_index().cumsum()
        flip = cum[(cum.shift(1) < 0) & (cum >= 0)]
        out["gamma_flip"] = float(flip.index[0]) if len(flip) else np.nan
        out["gex_top"] = gex.abs().sort_values(ascending=False).head(3).index.tolist()
    return out


# ---------- 5. 合并 ----------
def cluster_levels(levels: list[tuple[float, str, float]], spot: float, tol: float = 0.01) -> pd.DataFrame:
    """levels: (价格, 来源说明, 权重)。相距 tol 以内的合并。"""
    lv = sorted([x for x in levels if np.isfinite(x[0]) and x[0] > 0], key=lambda x: x[0])
    groups: list[list] = []
    for p, lab, w in lv:
        if groups and p <= groups[-1][0][0] * (1 + tol):
            groups[-1].append((p, lab, w))
        else:
            groups.append([(p, lab, w)])
    rows = []
    for g in groups:
        ws = np.array([x[2] for x in g])
        ps = np.array([x[0] for x in g])
        rows.append({
            "价位": float((ps * ws).sum() / ws.sum()),
            "下沿": float(ps.min()), "上沿": float(ps.max()),
            "分数": float(ws.sum()),
            "来源": "；".join(x[1] for x in g),
        })
    df = pd.DataFrame(rows)
    if len(df):
        df["距现价"] = df["价位"] / spot - 1
    return df
