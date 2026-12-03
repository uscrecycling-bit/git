"""新闻情绪特征（读 data/news_sent/*.csv.gz，由 scripts/news_sentiment_backfill.py 生成）。

在每个调仓日 d，只用生效日 ≤ d 的新闻：
  新闻情绪5     近 5 天按条数加权的平均情绪
  新闻情绪20    近 20 天按条数加权的平均情绪
  情绪变化      新闻情绪5 − 前 60 天平均情绪
  新闻热度      log(近 20 天条数 + 1) − log(前 120 天日均 × 20 + 1)（异常关注度）
没有新闻的股票记为缺失（LightGBM 能处理；线性模型填 0）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load(dest: Path = ROOT / "data" / "news_sent") -> pd.DataFrame:
    parts = [pd.read_csv(p, parse_dates=["date"]) for p in sorted(dest.glob("*.csv.gz"))]
    if not parts:
        return pd.DataFrame()
    d = pd.concat(parts, ignore_index=True)
    d["symbol"] = d["symbol"].str.replace(".", "-", regex=False)
    return d.groupby(["date", "symbol"], as_index=False).agg(n=("n", "sum"), sent=("sent", "mean"))


def panels(news: pd.DataFrame, dates: pd.DatetimeIndex, cols) -> dict[str, pd.DataFrame]:
    if news.empty:
        return {}
    news = news[news["symbol"].isin(set(cols))]
    cal = pd.date_range(news["date"].min(), max(news["date"].max(), dates.max()), freq="D")
    n = news.pivot_table(index="date", columns="symbol", values="n", aggfunc="sum").reindex(index=cal, columns=cols).fillna(0.0)
    s = news.pivot_table(index="date", columns="symbol", values="sent", aggfunc="mean").reindex(index=cal, columns=cols)
    ns = (s * n).fillna(0.0)

    def wavg(k, shift=0):
        num, den = ns.shift(shift).rolling(k, min_periods=1).sum(), n.shift(shift).rolling(k, min_periods=1).sum()
        return num / den.where(den > 0)

    s5, s20, base = wavg(5), wavg(20), wavg(60, shift=5)
    c20 = n.rolling(20, min_periods=1).sum()
    c120 = n.shift(20).rolling(120, min_periods=20).mean() * 20
    out = {"新闻情绪5": s5, "新闻情绪20": s20, "情绪变化": s5 - base, "新闻热度": np.log1p(c20) - np.log1p(c120)}
    first = news["date"].min()
    res = {}
    for k, v in out.items():
        p = v.reindex(dates, method="ffill")
        p.loc[p.index < first + pd.Timedelta(days=60)] = np.nan  # 数据开头的预热期不用
        res[k] = p
    return res
