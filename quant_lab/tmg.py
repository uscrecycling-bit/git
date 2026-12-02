"""TMG 模型（主题 Theme + 护城河 Moat + 成长 Growth），参考 Megapro 官网的 TMG 投资法。

Megapro 只给了概念，没有给公式。这里是我自己定义的一个可检验版本：

- 主题 T：由你手动给每只股票打标签（AI、机器人、清洁能源……），选中的主题得 1 分，否则 0。
  主题判断属于主观看法，没法从财报算出来，所以交给你决定，并且要在回测里单独检验它。
- 护城河 M：竞争优势在财报里的体现
    * 毛利率高（有定价权）
    * 毛利率稳定（优势持久）
    * 净资产收益率 ROE 高（赚钱效率高）
- 成长 G：
    * 近 3 年营收年化增速
    * 最近 1 年营收增速

所有财务数据都按"申报日"对齐：某天只能用在那之前已经公布的年报。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .factors import zscore


def fundamental_metrics(annual: pd.DataFrame) -> pd.DataFrame:
    """由年度财报算出每个财年的护城河和成长指标。输入来自 sec_edgar.annual_fundamentals。"""
    a = annual.sort_values("fiscal_end").copy()
    a["gross_margin"] = a["gross_profit"] / a["revenue"]
    a["gm_stability"] = -a["gross_margin"].rolling(3, min_periods=3).std()  # 波动越小越好
    a["gm_level"] = a["gross_margin"].rolling(3, min_periods=1).mean()
    avg_equity = (a["equity"] + a["equity"].shift(1)) / 2
    a["roe"] = a["net_income"] / avg_equity.where(avg_equity > 0)  # 净资产为负时 ROE 没有意义
    a["rev_growth_1y"] = a["revenue"] / a["revenue"].shift(1) - 1
    a["rev_cagr_3y"] = (a["revenue"] / a["revenue"].shift(3)) ** (1 / 3) - 1
    cols = ["fiscal_end", "filed", "gm_level", "gm_stability", "roe", "rev_growth_1y", "rev_cagr_3y"]
    return a[cols]


def point_in_time(metrics: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """把按财年的指标展开到每个交易日：每天只用申报日早于当天的最新一期。"""
    m = metrics.sort_values("filed").drop(columns="fiscal_end")
    m = m.groupby("filed").last()  # 同一天申报多期时取最新
    m.index = m.index + pd.Timedelta(days=1)  # 申报日当天盘后才公开，第二天才能用
    return m.reindex(m.index.union(dates)).ffill().reindex(dates)


def tmg_scores(
    metrics_by_ticker: dict[str, pd.DataFrame],
    dates: pd.DatetimeIndex,
    themes: dict[str, list[str]] | None = None,
    chosen_themes: list[str] | None = None,
    weights: dict[str, float] | None = None,
) -> dict[str, pd.DataFrame]:
    """返回 {"T": 宽表, "M": 宽表, "G": 宽表, "TMG": 宽表}，行 = 日期，列 = 股票。

    themes：{股票: [它所属的主题]}；chosen_themes：你看好的主题。
    weights：T/M/G 的权重，默认各 1。
    """
    weights = weights or {"T": 1.0, "M": 1.0, "G": 1.0}
    pit = {tk: point_in_time(m, dates) for tk, m in metrics_by_ticker.items()}

    def wide(col):
        return pd.DataFrame({tk: p[col] for tk, p in pit.items()}, index=dates)

    # 先把每个子指标横截面标准化，再取平均，避免量纲不同的指标互相压制
    moat = pd.concat([zscore(wide(c)) for c in ("gm_level", "gm_stability", "roe")]).groupby(level=0).mean()
    growth = pd.concat([zscore(wide(c)) for c in ("rev_cagr_3y", "rev_growth_1y")]).groupby(level=0).mean()
    moat, growth = moat.reindex(dates), growth.reindex(dates)

    tickers = list(metrics_by_ticker)
    chosen = set(chosen_themes or [])
    t_flag = pd.Series({tk: float(bool(set((themes or {}).get(tk, [])) & chosen)) for tk in tickers})
    theme = pd.DataFrame(np.tile(t_flag.values, (len(dates), 1)), index=dates, columns=tickers)

    parts = {"T": theme, "M": zscore(moat), "G": zscore(growth)}
    # 主题只在"有主题差异"时才计入（全选或全不选时它是常数，没有信息）
    if t_flag.nunique() > 1:
        parts["T"] = zscore(theme)
    else:
        weights = {**weights, "T": 0.0}

    total = sum(parts[k].fillna(0) * w for k, w in weights.items())
    count = sum(parts[k].notna().astype(float) * abs(w) for k, w in weights.items())
    parts["TMG"] = total / count.replace(0, np.nan)
    return parts


def six_a_score(tmg: pd.DataFrame, technical: pd.DataFrame, w_tmg: float = 0.5) -> pd.DataFrame:
    """把 TMG（基本面类）和技术面总分再合成一次，得到"6A 总分"的简化版。"""
    a, b = zscore(tmg), zscore(technical)
    both = a.notna() & b.notna()
    out = (w_tmg * a.fillna(0) + (1 - w_tmg) * b.fillna(0)).where(both)
    return out.fillna(a).fillna(b)
