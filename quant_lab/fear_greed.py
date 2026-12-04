"""巴菲特式恐惧贪婪指数（自研，v2）：0 = 极度恐惧，100 = 极度贪婪。

思路（“别人贪婪时我恐惧，别人恐惧时我贪婪”）：衡量的是**市场参与者的情绪有多极端**，不是预测。
每个分项都和这只股票**自己过去 3 年**比（滚动分位，只用当天及以前的数据），再加权平均：
  价格位置  1 距 52 周高低点的位置          权重 1.0
            2 相对 200 日线的偏离            权重 1.0
  动能      3 RSI(14)                        权重 1.0
            4 过去 20 日涨跌                 权重 1.0
  资金      5 20 日上涨日成交占比            权重 1.0
            6 成交量放大程度（5 日/60 日）× 方向 权重 0.5
  波动      7 近 20 日波动（反向：越高越恐惧） 权重 1.0
  期权（有数据时）8 Put/Call 成交比（反向）      权重 1.0
                  9 偏度：下跌保险溢价（反向）  权重 1.0
分档：≤10 极度恐惧、≤25 恐惧、<75 中性、≥75 贪婪、≥90 极度贪婪。
同时给出“驱动分项”（最极端的三项），让人一眼看懂为什么贪婪 / 恐惧。不构成投资建议。"""
from __future__ import annotations

import numpy as np
import pandas as pd

WIN = 756  # 3 年
MINP = 252


def _rank(s: pd.Series) -> pd.Series:
    return s.rolling(WIN, min_periods=MINP).apply(lambda x: (x[:-1] < x[-1]).mean() + 0.5 * (x[:-1] == x[-1]).mean(), raw=True)


def components(d: pd.DataFrame, opt: pd.DataFrame | None = None) -> pd.DataFrame:
    """d：Close、Volume（日线）；opt：可选，含 PC成交、偏度（按日期）。返回各分项的 0–1 分位（越高越贪婪）。"""
    c, v = d["Close"], d["Volume"]
    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    hi, lo = c.rolling(252, min_periods=120).max(), c.rolling(252, min_periods=120).min()
    raw = {
        "52周位置": (c - lo) / (hi - lo).replace(0, np.nan),
        "相对200日线": c / c.rolling(200, min_periods=150).mean() - 1,
        "RSI": rsi,
        "20日涨跌": c.pct_change(20),
        "上涨日成交占比": v.where(delta > 0, 0).rolling(20).sum() / v.rolling(20).sum(),
        "放量方向": (v.rolling(5).mean() / v.rolling(60).mean()) * np.sign(c.pct_change(5)),
        "波动(反向)": -np.log(c).diff().rolling(20).std(),
    }
    if opt is not None and len(opt):
        o = opt.reindex(c.index)
        if "PC成交" in o:
            raw["PutCall(反向)"] = -o["PC成交"].rolling(5, min_periods=3).mean()
        if "偏度" in o:
            raw["下跌保险(反向)"] = -o["偏度"].rolling(5, min_periods=3).mean()
    return pd.DataFrame({k: _rank(s) for k, s in raw.items()})


WEIGHT = {"放量方向": 0.5}


def score(comp: pd.DataFrame) -> pd.Series:
    w = pd.Series({c: WEIGHT.get(c, 1.0) for c in comp.columns})
    ok = comp.notna()
    s = (comp.fillna(0) * w).sum(axis=1) / (ok * w).sum(axis=1).replace(0, np.nan)
    need = ok[[c for c in comp.columns if c in ("52周位置", "RSI", "20日涨跌", "相对200日线")]].all(axis=1)
    return (s * 100).where(need)


def label(x: float) -> str:
    if not np.isfinite(x):
        return "数据不足"
    return "极度恐惧" if x <= 10 else "恐惧" if x <= 25 else "极度贪婪" if x >= 90 else "贪婪" if x >= 75 else "中性"


def drivers(comp_row: pd.Series, n: int = 3) -> str:
    r = comp_row.dropna()
    far = (r - 0.5).abs().sort_values(ascending=False).index[:n]
    return "、".join(f"{k} {'高' if r[k] > 0.5 else '低'}（{r[k]:.0%}）" for k in far)
