"""幸运模型（Simons Bullish-Bearish Index）：把大盘指标都翻成同一套 7 档评级，再合成总评。

学自 W3Data 的 Bullish Bearish Index / Market MegaTrend（见 shared/W3Data学习笔记.md），数据全部用我们自己的。
属于 SQRC 管理中心（SMC）的观察工具：不进 SQM、不改票数；每一档之后的收益 / 回撤由 backtest_levels 统计。

7 档按“该指标在过去 3 年里的历史分位”划分（方向统一为：越高越看多）：
  <5% 极度看空 · 5–15% 中度看空 · 15–35% 轻度看空 · 35–65% 中性 · 65–85% 轻度看多 · 85–95% 中度看多 · >95% 极度看多
分位只用当天及以前的数据（滚动窗口），不含未来信息。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LEVELS = ["极度看空", "中度看空", "轻度看空", "中性", "轻度看多", "中度看多", "极度看多"]  # 分数 −3 … +3
EDGES = [0.05, 0.15, 0.35, 0.65, 0.85, 0.95]
WINDOW = 756       # 约 3 年
MIN_OBS = 120      # 历史不足 120 个观测不评级


def rolling_pct(x: pd.Series, window: int = WINDOW, min_obs: int = MIN_OBS) -> pd.Series:
    """当天值在过去 window 个观测里的分位（0–1），只用当天及以前的数据。"""
    x = x.dropna()
    return x.rolling(window, min_periods=min_obs).apply(lambda w: (w[:-1] < w[-1]).mean() + 0.5 * (w[:-1] == w[-1]).mean(), raw=True)


def to_score(pct: pd.Series) -> pd.Series:
    """分位 → −3…+3 档分数。"""
    return pd.Series(np.digitize(pct.values, EDGES) - 3, index=pct.index).where(pct.notna())


def label(score) -> str:
    return "—" if pd.isna(score) else LEVELS[int(score) + 3]


# ---------------- 数据 ----------------
def _csv(path: str, date_col: str | None = None) -> pd.DataFrame:
    f = ROOT / path
    if not f.exists():
        return pd.DataFrame()
    d = pd.read_csv(f)
    col = date_col or d.columns[0]
    d[col] = pd.to_datetime(d[col])
    return d.set_index(col).sort_index()


def spy() -> pd.DataFrame:
    return _csv("data/kline/SPY.csv")


_OSC = None


def breadth_oscillator() -> pd.Series:
    """McClellan 振荡器（比率调整 19/39 EMA 差，×1000），只算一次。"""
    global _OSC
    if _OSC is None:
        _OSC = _breadth_osc()
    return _OSC


def breadth_summation() -> pd.Series:
    """McClellan 累积指数 = 振荡器累加。"""
    osc = breadth_oscillator()
    return osc.fillna(0).cumsum().where(osc.notna())


def _breadth_osc() -> pd.Series:
    """用 data/kline 里的个股（现有名单，非时点成分 → 💭）。"""
    from quant_lab.reversal import mcclellan_breadth

    etf = {"SPY", "QQQ", "IWM", "DIA", "VOO", "TQQQ", "SQQQ", "SOXL", "SOXX", "SMH", "ARKK", "GLD", "TLT", "IBIT"}
    closes = {}
    for f in (ROOT / "data" / "kline").glob("*.csv"):
        t = f.stem
        if t in etf or t.startswith("X") and len(t) <= 4 and t.startswith("XL"):
            continue
        d = pd.read_csv(f, index_col=0, parse_dates=True, usecols=[0, 4])
        closes[t] = d.iloc[:, 0]
    close = pd.DataFrame(closes).sort_index()
    members = close.notna()
    mb = mcclellan_breadth(close, members, min_coverage=0.5)
    return mb["oscillator"] * 1000


def gauges() -> pd.DataFrame:
    """10 个仪表盘的原始值（已统一方向：越高越看多）。缺数据的列为空。"""
    s = spy()
    out = {}
    c, h, l, v = s["Close"], s["High"], s["Low"], s["Volume"]
    # 1 McClellan 累积指数（广度趋势）
    try:
        out["McClellan累积"] = breadth_summation()
    except Exception:  # noqa: BLE001
        out["McClellan累积"] = pd.Series(dtype=float)
    # 2 DIX 暗池指数（高 = 暗池在买）
    dix = _csv("data/dix/history.csv")
    out["DIX暗池"] = dix["ratio"].rolling(5, min_periods=3).mean() if "ratio" in dix else pd.Series(dtype=float)
    # 3 SPY 能量潮 OBV：OBV 相对 50 日均线的偏离 ÷ 50 日均量
    obv = (np.sign(c.diff()).fillna(0) * v).cumsum()
    out["OBV能量潮"] = (obv - obv.ewm(span=50, adjust=False).mean()) / v.rolling(50).mean()
    # 4 SPY 蔡金资金流 CMF（20 日）
    mfm = ((c - l) - (h - c)) / (h - l).replace(0, np.nan)
    out["CMF资金流"] = (mfm * v).rolling(20).sum() / v.rolling(20).sum()
    # 5 资管机构仓位（CFTC 标普期货 COT 资管净占比；按公布日可用，代替 W3Data 的 Lipper 基金流向）
    cot = _csv("data/macro/cot_es.csv")
    if not cot.empty and "资管净占比" in cot:
        avail = pd.to_datetime(cot["可用日"].fillna(cot.get("可用日_推算")), errors="coerce")
        x = pd.Series(cot["资管净占比"].values, index=avail.values).dropna()
        x = x[x.index.notna()].sort_index()
        out["资管仓位"] = x[~x.index.duplicated(keep="last")].reindex(c.index, method="ffill")
    # 6 10 年美债：收益率 20 日下降 = 看多（与 W3Data 同向）
    dr = _csv("data/macro/dollar_rates.csv")
    if not dr.empty:
        out["10年美债"] = -dr["10年美债"].diff(20)
        # 8 美元指数：20 日走弱 = 看多股票
        out["美元指数"] = -dr["美元指数"].pct_change(20)
    # 7 VIX 期限结构（VIX3M ÷ VIX，正价差越大越平静 → 看多；代替数据里没有的 10Y−2Y 利差）
    vf = _csv("data/macro/vol_family.csv")
    if not vf.empty and {"VIX", "VIX3M"} <= set(vf.columns):
        out["VIX期限结构"] = vf["VIX3M"] / vf["VIX"]
    # 9 净流动性（美联储资产 − TGA − 逆回购）4 周变化
    nl = _csv("data/macro/net_liquidity.csv")
    if not nl.empty and "4周变化" in nl:
        out["净流动性"] = nl["4周变化"].reindex(c.index, method="ffill")
    # 10 大盘恐惧贪婪（MegaFG 式；用户 2026-12-06 “添加进入模型”）：巴菲特“别人恐惧我贪婪”→ 反向，越恐惧越看多
    fgm = _csv("data/fear_greed/history_market.csv")
    if not fgm.empty and "score" in fgm:
        out["大盘恐惧贪婪"] = -fgm["score"]
    # 宏观数据可能晚 1–2 天发布：最多向前沿用 3 个交易日（只用过去的值）
    g = pd.DataFrame({k: v.reindex(v.index.union(c.index)).ffill(limit=3).reindex(c.index) if len(v) else pd.Series(np.nan, index=c.index)
                      for k, v in out.items()})
    return g.loc[:, [k for k in g.columns]]


def score_table(g: pd.DataFrame) -> pd.DataFrame:
    """每个仪表盘的档位分数（−3…+3）和总评（有效仪表盘的平均，四舍五入成档）。"""
    sc = pd.DataFrame({k: to_score(rolling_pct(g[k])).reindex(g.index) for k in g.columns})
    n = sc.notna().sum(axis=1)
    avg = sc.mean(axis=1).where(n >= 3)
    sc["总评分"] = avg
    sc["总评"] = avg.round().clip(-3, 3)
    sc["有效数"] = n
    return sc


def backtest_levels(score: pd.Series, s: pd.DataFrame, horizons=(20, 60)) -> pd.DataFrame:
    """每一档之后：t+1 开盘买、t+H 收盘卖的 SPY 收益（不重叠：每 H 天取一次）、胜率、期间最大回撤。"""
    o, c, low = s["Open"], s["Close"], s["Low"]
    rows = []
    for H in horizons:
        ret = c.shift(-H) / o.shift(-1) - 1
        dd = pd.Series([(low.iloc[i + 1:i + 1 + H].min() / o.iloc[i + 1] - 1) if i + H < len(c) else np.nan
                        for i in range(len(c))], index=c.index)
        df = pd.DataFrame({"档": score, "收益": ret, "回撤": dd}).dropna()
        df = df.iloc[::H]  # 不重叠
        base = df["收益"].mean()
        for lv, g in df.groupby("档"):
            rows.append({"周期": f"{H}日", "档位": label(lv), "样本": len(g), "平均收益": g["收益"].mean(),
                         "胜率": (g["收益"] > 0).mean(), "平均最大回撤": g["回撤"].mean(), "全部平均": base})
    return pd.DataFrame(rows)
