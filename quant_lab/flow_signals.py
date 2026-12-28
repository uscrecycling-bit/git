"""主力资金流入 / 流出信号。

美股没有官方"主力资金"数据，这里用两类代理：

A. 日线规则（有几十年历史，可以回测）
  - 吸筹日   涨幅 ≥0.2%，成交量 > 50 日均量 × 1.2，且收盘在当天振幅上半部
  - 派发日   跌幅 ≥0.2%，成交量高于前一天（O'Neil 的定义），统计近 25 天个数
  - CMF 转正 / 转负   20 日 Chaikin 资金流从负转正（流入信号）或从正转负（流出信号）
  - OBV 底背离 / 顶背离   价格创 20 日新低但 OBV 没有创新低（底背离：有人在接），反之顶背离
  - 放量突破 / 放量跌破   收盘突破 / 跌破 50 日最高 / 最低，且成交量 ≥ 50 日均量 × 1.5

B. 盘中大单估算（只有近 60 天 5 分钟数据，不能长期回测）
  - 连续大单流入 / 流出    连续 3 天大单净流入为正 / 负
  - 5 日大单净额转正 / 转负
  - 价跌资金入（吸筹背离）/ 价涨资金出（派发背离）   5 日涨跌和 5 日大单净额方向相反
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant_lab.opex_calendar import (
    flow_windows_dual,
    is_monthly_opex,
    monthly_opex_dates,
    rolling_flow_dual,
)


def daily_flow_features(d: pd.DataFrame) -> pd.DataFrame:
    """d：单只股票日线（Open/High/Low/Close/Volume）。返回每天的信号（布尔）和数值。"""
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
    ret = c.pct_change()
    v50 = v.rolling(50, min_periods=40).mean()
    rng = (h - l).replace(0, np.nan)
    pos = (c - l) / rng  # 收盘在振幅中的位置 0~1
    mfm = ((c - l) - (h - c)) / rng
    cmf = (mfm.fillna(0) * v).rolling(20).sum() / v.rolling(20).sum()
    obv = (np.sign(ret).fillna(0) * v).cumsum()

    f = pd.DataFrame(index=d.index)
    f["吸筹日"] = (ret >= 0.002) & (v > 1.2 * v50) & (pos >= 0.5)
    f["派发日"] = (ret <= -0.002) & (v > v.shift(1))
    f["派发日数25"] = f["派发日"].rolling(25).sum()
    f["吸筹日数25"] = f["吸筹日"].rolling(25).sum()
    f["CMF20"] = cmf
    f["CMF转正"] = (cmf > 0) & (cmf.shift(1) <= 0)
    f["CMF转负"] = (cmf < 0) & (cmf.shift(1) >= 0)
    low20 = c <= c.rolling(20).min()
    high20 = c >= c.rolling(20).max()
    f["OBV底背离"] = low20 & (obv > obv.rolling(20).min() * 1.0 + 1e-9) & (obv > obv.shift(10))
    f["OBV顶背离"] = high20 & (obv < obv.rolling(20).max() - 1e-9) & (obv < obv.shift(10))
    big = v >= 1.5 * v50
    f["放量突破"] = (c > c.shift(1).rolling(50).max()) & big
    f["放量跌破"] = (c < c.shift(1).rolling(50).min()) & big
    # 净吸筹强度：近 25 天吸筹日 − 派发日
    f["净吸筹25"] = f["吸筹日数25"] - f["派发日数25"]
    return f


EVENT_SIGNALS = ["吸筹日", "派发日", "CMF转正", "CMF转负", "OBV底背离", "OBV顶背离", "放量突破", "放量跌破"]


def intraday_signals(flow: pd.DataFrame, close: pd.Series) -> pd.DataFrame:
    """flow：volume_report.intraday_big_flow 的结果（按日）。"""
    t = flow.copy()
    c = close.reindex(t.index)
    pos = (t["大单净流入"] > 0).astype(int)
    t["连续流入天数"] = pos.groupby((pos != pos.shift()).cumsum()).cumsum() * pos
    neg = (t["大单净流入"] < 0).astype(int)
    t["连续流出天数"] = neg.groupby((neg != neg.shift()).cumsum()).cumsum() * neg
    t["5日大单净额"] = t["大单净流入"].rolling(5).sum()
    t["5日大单占比"] = t["5日大单净额"] / t["全天成交额"].rolling(5).sum()
    t["5日涨跌"] = c / c.shift(5) - 1
    t["5日净额转正"] = (t["5日大单净额"] > 0) & (t["5日大单净额"].shift(1) <= 0)
    t["5日净额转负"] = (t["5日大单净额"] < 0) & (t["5日大单净额"].shift(1) >= 0)
    t["价跌资金入"] = (t["5日涨跌"] < -0.02) & (t["5日大单占比"] > 0.02)
    t["价涨资金出"] = (t["5日涨跌"] > 0.02) & (t["5日大单占比"] < -0.02)
    return t


def panel_event_returns(closes: pd.DataFrame, signals: dict[str, pd.DataFrame], horizons=(5, 21, 63)) -> pd.DataFrame:
    """横截面检验：信号出现后，个股相对当天全市场等权平均的超额收益。
    closes：日期 × 股票 复权收盘；signals：信号名 → 日期 × 股票 布尔表。
    信号日收盘后才知道，所以从下一天收盘开始算（避免偷看）。"""
    rows = []
    for h in horizons:
        fwd = closes.shift(-1 - h) / closes.shift(-1) - 1
        ex = fwd.sub(fwd.mean(axis=1), axis=0)
        base = ex.stack().dropna()
        for name, sig in signals.items():
            s = sig.reindex_like(closes).fillna(False).astype(bool)
            vals = ex.where(s).stack().dropna()
            if len(vals) < 30:
                continue
            # 按月聚合求 t 值，减少同一天多只股票相关带来的高估
            m = vals.groupby(vals.index.get_level_values(0).to_period("M")).mean()
            t = m.mean() / (m.std(ddof=1) / np.sqrt(len(m))) if len(m) > 2 and m.std() > 0 else np.nan
            rows.append({"信号": name, "持有期": f"{h}日", "次数": len(vals), "平均超额": vals.mean(),
                         "跑赢概率": (vals > 0).mean(), "月度t值": t, "全部平均超额": base.mean()})
    return pd.DataFrame(rows)


def flow_opex_dual_signals(flow: pd.DataFrame, *, sessions=None) -> pd.DataFrame:
    """Observation-only dual-basis (`全部` vs `去掉到期日`) 1/5/20/60-day large-order flow signals.

    Never mutates input `flow` DataFrame; missing history stays NaN.
    """
    dual = rolling_flow_dual(flow, windows=(1, 5, 20, 60), sessions=sessions)
    if dual.empty:
        return dual
    for suffix in ("全部", "去到期日"):
        r5 = dual[f"大单5日占成交_{suffix}"]
        dual[f"5日大单转正_{suffix}"] = (r5 > 0) & (r5.shift(1) <= 0)
        dual[f"5日大单转负_{suffix}"] = (r5 < 0) & (r5.shift(1) >= 0)
        dual[f"大单5日强流入_{suffix}"] = r5 > 0.005
        dual[f"大单5日强流出_{suffix}"] = r5 < -0.005
    return dual
