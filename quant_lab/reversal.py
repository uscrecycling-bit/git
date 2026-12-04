"""大盘反转（见底）检验：把常见的"见底信号"写成可计算的规则，并用历史数据检验。

包含：
- follow_through_day   O'Neil 的"跟进日"：低点后第 4 天起，指数涨 ≥1.25% 且放量
- low_retest           低点之后有没有跌破低点（二次探底）
- breadth_snapshot     成分股广度：站上 20/50/200 日均线的比例、52 周新高/新低、涨跌家数
- up_volume_days       "90% 日"：上涨股成交量占总成交量 ≥90%（Lowry 的说法）
- zweig_thrust         Zweig 广度冲刺：上涨家数占比的 10 日 EMA 在 10 天内从 <0.40 升到 >0.615
- analog_study         历史类比：从高点跌 ≥X%、再从低点反弹 ≥Y% 之后，未来 1/3/6 个月表现

这些都是公开的经典规则，不是我们发明的；能不能用要看下面 analog_study 的检验结果。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def recent_low(close: pd.Series, lookback: int = 60) -> tuple[pd.Timestamp, float]:
    w = close.iloc[-lookback:]
    d = w.idxmin()
    return d, float(w.loc[d])


def follow_through_day(close: pd.Series, volume: pd.Series, low_date, min_gain: float = 0.0125,
                       first_day: int = 4) -> pd.Timestamp | None:
    """低点那天记为第 1 天；从第 first_day 天起，第一个涨幅 ≥ min_gain 且成交量高于前一天的日子。
    期间如果收盘跌破低点，就重新计数（返回 None 表示没有跟进日）。"""
    after = close.loc[low_date:]
    vol = volume.loc[low_date:]
    low = after.iloc[0]
    ret = after.pct_change()
    for i in range(1, len(after)):
        if after.iloc[i] < low:
            return None  # 跌破低点，尝试失败
        day_no = i + 1
        if day_no >= first_day and ret.iloc[i] >= min_gain and vol.iloc[i] > vol.iloc[i - 1]:
            return after.index[i]
    return None


def low_retest(close: pd.Series, low_date) -> dict:
    after = close.loc[low_date:]
    low = after.iloc[0]
    return {
        "跌破低点": bool((after.iloc[1:] < low).any()),
        "低点后最低": float(after.iloc[1:].min()) if len(after) > 1 else float("nan"),
        "距低点": float(after.iloc[-1] / low - 1),
    }


def breadth_series(close: pd.DataFrame, volume: pd.DataFrame | None = None) -> pd.DataFrame:
    """成分股宽表 → 每天的广度指标。"""
    ret = close.pct_change()
    valid = close.notna()
    adv = (ret > 0).sum(axis=1)
    dec = (ret < 0).sum(axis=1)
    out = pd.DataFrame({"上涨家数": adv, "下跌家数": dec})
    out["上涨占比"] = adv / (adv + dec).replace(0, np.nan)
    out["涨跌线"] = (adv - dec).cumsum()
    for n in (20, 50, 200):
        ma = close.rolling(n, min_periods=n).mean()
        has = ma.notna() & valid
        out[f"站上{n}日线%"] = ((close > ma) & has).sum(axis=1) / has.sum(axis=1).replace(0, np.nan) * 100
    hi = close.rolling(252, min_periods=200).max()
    lo = close.rolling(252, min_periods=200).min()
    out["52周新高"] = (close >= hi).sum(axis=1)
    out["52周新低"] = (close <= lo).sum(axis=1)
    if volume is not None:
        dv = volume.reindex_like(close)
        upv = dv.where(ret > 0).sum(axis=1)
        dnv = dv.where(ret < 0).sum(axis=1)
        out["上涨成交占比"] = upv / (upv + dnv).replace(0, np.nan)
    return out


def mcclellan_breadth(close: pd.DataFrame, members: pd.DataFrame, min_coverage: float = 0.90) -> pd.DataFrame:
    """从时点成分计算比率调整的广度及 19/39 EMA 差，覆盖率分母包含没有行情的成员。"""
    if not 0 < min_coverage <= 1:
        raise ValueError("覆盖率阈值必须大于 0 且不超过 1")
    prices = close.reindex(index=members.index, columns=members.columns)
    prices = prices.where(np.isfinite(prices) & prices.gt(0))
    changes = prices.diff().where(members)
    total = members.sum(axis=1)
    observed = changes.notna().sum(axis=1)
    coverage = observed / total.where(total > 0)
    advances = changes.gt(0).sum(axis=1)
    declines = changes.lt(0).sum(axis=1)
    moved = advances + declines
    ratio = ((advances - declines) / moved.where(moved > 0)).where(coverage.ge(min_coverage))
    fast = ratio.ewm(span=19, min_periods=19, adjust=False, ignore_na=True).mean()
    slow = ratio.ewm(span=39, min_periods=39, adjust=False, ignore_na=True).mean()
    return pd.DataFrame({"coverage": coverage, "breadth": ratio, "oscillator": (fast - slow).where(ratio.notna())})


def up_volume_days(breadth: pd.DataFrame, since, thresh: float = 0.9) -> pd.DataFrame:
    b = breadth.loc[since:]
    if "上涨成交占比" not in b:
        return b.iloc[0:0]
    up = b[b["上涨成交占比"] >= thresh][["上涨成交占比"]].assign(方向="上涨 90% 日")
    dn = b[b["上涨成交占比"] <= 1 - thresh][["上涨成交占比"]].assign(方向="下跌 90% 日")
    return pd.concat([up, dn]).sort_index()


def zweig_thrust(breadth: pd.DataFrame, lo: float = 0.40, hi: float = 0.615, window: int = 10) -> pd.Series:
    """返回触发 Zweig 广度冲刺的日期（布尔序列）。"""
    ema = breadth["上涨占比"].ewm(span=10, adjust=False).mean()
    was_low = (ema < lo).rolling(window, min_periods=1).max().astype(bool)
    fired = (ema > hi) & was_low.shift(1, fill_value=False)
    return fired & ~fired.shift(1, fill_value=False)


def analog_study(close: pd.Series, drawdown: float = 0.10, rebound: float = 0.07,
                 low_window: int = 15, horizons=(21, 63, 126), gap: int = 63) -> tuple[pd.DataFrame, pd.DataFrame]:
    """找历史上类似今天的时点：
    最近 low_window 天内出现过一个低点，该低点比 252 天最高收盘低 ≥ drawdown，
    且今天已从这个低点反弹 ≥ rebound。每段行情只取第一次触发（间隔 ≥ gap 天）。
    返回（事件列表含未来收益, 汇总表：事件 vs 全部日子）。"""
    hi252 = close.rolling(252, min_periods=126).max()
    low_n = close.rolling(low_window, min_periods=low_window).min()
    # 低点当天的回撤：用低点所在日的 252 日高点近似为 low_window 窗口内最大的 hi252
    hi_n = hi252.rolling(low_window, min_periods=1).max()
    dd_at_low = low_n / hi_n - 1
    reb = close / low_n - 1
    cond = (dd_at_low <= -drawdown) & (reb >= rebound)
    fwd = {h: close.shift(-h) / close - 1 for h in horizons}
    events, last = [], None
    for d in close.index[cond.fillna(False).values]:
        if last is not None and close.index.get_loc(d) - close.index.get_loc(last) < gap:
            continue
        last = d
        row = {"日期": d, "回撤": float(dd_at_low.loc[d]), "反弹": float(reb.loc[d])}
        for h in horizons:
            row[f"{h}日后"] = float(fwd[h].loc[d]) if pd.notna(fwd[h].loc[d]) else np.nan
        events.append(row)
    ev = pd.DataFrame(events)
    rows = []
    for h in horizons:
        base = fwd[h].dropna()
        e = ev[f"{h}日后"].dropna() if len(ev) else pd.Series(dtype=float)
        rows.append({
            "持有期": f"{h}日",
            "事件次数": len(e),
            "事件平均": e.mean() if len(e) else np.nan,
            "事件中位数": e.median() if len(e) else np.nan,
            "事件上涨概率": (e > 0).mean() if len(e) else np.nan,
            "事件最差": e.min() if len(e) else np.nan,
            "全部日子平均": base.mean(),
            "全部上涨概率": (base > 0).mean(),
        })
    return ev, pd.DataFrame(rows)
