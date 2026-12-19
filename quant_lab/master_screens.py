"""三位选股大师的规则（2026-12-06 用户：“选三个好的大师来选股”“好股票要在底部建仓”“你不需要判断，提供各种信号”）。

只出“候选信号”（谁入选、排第几），买不买由技术面、资金面、情绪面综合判断。数据全部点时（按 SEC 申报日）。
- 格林布拉特 神奇公式（2005）：资本回报率 ROC = 营业利润 ÷（净营运资本 + 固定资产）高，盈利收益率 EY = 营业利润 ÷ 企业价值 高；
  两个排名相加。剔除金融、公用事业（原书做法）。
- 皮奥特洛斯基 F 分数（2000）：账面市值比最高 20%（便宜股）里，F 分数（9 项财务改善）高的；同分按更便宜排。
- 林奇 PEG（《彼得·林奇的成功投资》）：市盈率 ÷（EPS 3 年年化增速 ×100）< 1，增速 5%–50%，有息负债 ÷ 股东权益 < 1；PEG 越低越好。
- 底部条件（用户：好股票在底部建仓）：离 52 周高点跌 ≥20%，且收盘重新站上 20 日线（止跌回升）。
💭 观察信号，0 票；统一回测通过才进 SQM。不构成投资建议。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FIELDS = ["营业利润", "营收", "经营现金流", "总资产", "流动资产", "流动负债", "有息负债", "现金", "固定资产",
          "股东权益", "净利润", "F分数", "F项数", "EPS3年增速"]
MASTERS = ["格林布拉特", "皮奥特洛斯基", "林奇"]
EXCLUDE_SECTORS = {"XLF", "XLU"}  # 神奇公式原书剔除金融和公用事业


def asof(fund: pd.DataFrame, dates: pd.DatetimeIndex, max_age_days: int = 450) -> dict[str, pd.DataFrame]:
    """长表按 usable_from_session 对齐；兼容旧快照时回退到 filed。"""
    dates = pd.DatetimeIndex(dates)
    out = {}
    f = fund[fund["field"].isin(FIELDS)].copy()
    f["filed"] = pd.to_datetime(f["filed"])
    f["available"] = (pd.to_datetime(f["usable_from_session"], errors="coerce").fillna(f["filed"])
                      if "usable_from_session" in f else f["filed"])
    left = pd.DataFrame({"date": dates.astype("datetime64[ns]")})
    for field, g in f.groupby("field"):
        cols = {}
        for tk, e in g.groupby("ticker"):
            order = ["available", "filed"] + (["period_end"] if "period_end" in e else []) + (["accession"] if "accession" in e else [])
            e = e[order[:2] + (["period_end"] if "period_end" in e else []) + (["accession"] if "accession" in e else []) + ["value"]]
            e = e.sort_values(order).drop_duplicates("available", keep="last")
            e = e.rename(columns={"available": "date"})
            e["date"] = e["date"].astype("datetime64[ns]")
            e["_t"] = e["date"]
            m = pd.merge_asof(left, e, on="date", direction="backward")
            age = (m["date"] - m["filed"]).dt.days
            cols[tk] = m["value"].where(age <= max_age_days).to_numpy()
        out[field] = pd.DataFrame(cols, index=dates)
    return out


def scores(P: dict[str, pd.DataFrame], mcap: pd.DataFrame, sector: dict[str, str] | None = None) -> dict[str, pd.DataFrame]:
    """每位大师一个分数面板（越大越好；不入选为 NaN）。mcap：调仓日 × 股票 市值（股数 × 未复权收盘）。"""
    g = lambda k: P.get(k, pd.DataFrame()).reindex(index=mcap.index, columns=mcap.columns)  # noqa: E731
    out = {}
    # 格林布拉特
    ebit = g("营业利润")
    ev = mcap + g("有息负债").fillna(0) - g("现金").fillna(0)
    cap = (g("流动资产") - g("流动负债")).clip(lower=0).fillna(0) + g("固定资产")
    ok = (ebit > 0) & (ev > 0) & (cap > 0)
    if sector:
        excl = [t for t in mcap.columns if sector.get(t) in EXCLUDE_SECTORS]
        ok.loc[:, excl] = False
    ey, roc = (ebit / ev).where(ok), (ebit / cap).where(ok)
    out["格林布拉特"] = (ey.rank(axis=1, pct=True) + roc.rank(axis=1, pct=True)).where(ok)
    # 皮奥特洛斯基
    bm = (g("股东权益") / mcap).where(g("股东权益") > 0)
    cheap = bm.ge(bm.quantile(.8, axis=1), axis=0)
    f = g("F分数")
    out["皮奥特洛斯基"] = (f + bm.rank(axis=1, pct=True) * .5).where(cheap & f.notna() & (g("F项数") >= 7))
    # 林奇
    ni = g("净利润")
    pe = (mcap / ni).where(ni > 0)
    gr = g("EPS3年增速")
    de = (g("有息负债").fillna(0) / g("股东权益")).where(g("股东权益") > 0)
    peg = pe / (gr * 100)
    okl = (gr >= .05) & (gr <= .5) & (peg > 0) & (peg < 1) & (de < 1)
    out["林奇"] = (-peg).where(okl)
    return out


def bottom(close: pd.DataFrame) -> pd.DataFrame:
    """底部条件（逐日）：离 52 周高点跌 ≥20%，且收盘站上 20 日线。"""
    hi = close.rolling(252, min_periods=120).max()
    return (close / hi - 1 <= -0.20) & (close > close.rolling(20).mean())


def pick(score_row: pd.Series, n: int = 20, allowed=None) -> list[str]:
    s = score_row.dropna()
    if allowed is not None:
        s = s[s.index.isin(allowed)]
    return list(s.sort_values(ascending=False).index[:n])

