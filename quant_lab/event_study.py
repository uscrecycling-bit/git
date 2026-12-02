"""事件研究（对应 6A 里的 EA）。

问题：某类事件（财报、议息会议、月相……）发生前后，股价有没有"异常"表现？

原"月相"项目的做法只是把满月前后的平均涨跌画成图。这样做有三个漏洞：
1. 没有基准：股市长期向上漂移，随便挑一组日期，之后平均也是涨的。
2. 没有显著性检验：平均值可能只是噪音。
3. 只保留恰好落在交易日的事件，周末的事件被直接丢掉。

这里的做法：
- 收益减去整段样本的平均日收益，得到"超额收益"；
- 算累计超额收益（CAR）和 t 统计量；
- 再用同样数量的随机日期做"安慰剂"对比，看事件结果是否比随机更极端；
- 事件落在非交易日时，对齐到下一个交易日。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SYNODIC_MONTH = 29.530588853                     # 朔望月长度（天）
REFERENCE_NEW_MOON = pd.Timestamp("2000-01-06 18:14")  # 一次已知的新月（UTC）


def moon_events(start, end, phase: str = "full") -> pd.DatetimeIndex:
    """近似计算新月/满月日期（误差在 1 天以内，用于学习足够）。"""
    offset = 0.0 if phase == "new" else SYNODIC_MONTH / 2
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    k0 = int(np.floor((start - REFERENCE_NEW_MOON).days / SYNODIC_MONTH)) - 1
    out = []
    k = k0
    while True:
        t = REFERENCE_NEW_MOON + pd.Timedelta(days=k * SYNODIC_MONTH + offset)
        if t > end:
            break
        if t >= start:
            out.append(t.normalize())
        k += 1
    return pd.DatetimeIndex(out)


def align_to_trading_days(events, index: pd.DatetimeIndex) -> np.ndarray:
    """把事件日期对齐到当天或之后的第一个交易日，返回位置下标。"""
    pos = index.searchsorted(pd.DatetimeIndex(events))
    return np.unique(pos[pos < len(index)])


def event_study(close: pd.Series, events, window: int = 10) -> pd.DataFrame:
    """返回事件前后每一天的平均超额收益、累计超额收益（CAR）和 t 统计量。

    第 0 天 = 事件当天（或之后第一个交易日）。CAR 从第 -window 天开始累计。
    """
    ret = close.pct_change().dropna()
    idx = align_to_trading_days(events, ret.index)
    idx = idx[(idx - window >= 0) & (idx + window < len(ret))]
    if len(idx) == 0:
        raise ValueError("没有完整窗口的事件，请扩大数据范围或缩小 window")
    offsets = np.arange(-window, window + 1)
    # "正常收益"只用非事件窗口的日子估计，否则事件本身的效应会混进基准里
    in_window = np.zeros(len(ret), dtype=bool)
    for i in idx:
        in_window[i - window : i + window + 1] = True
    # 但如果事件窗口覆盖了大部分日子（比如每月一次的事件配 ±10 天窗口），
    # 剩下的日子太少且有偏（少于 3 成），这时改用全样本平均
    outside = ~in_window
    normal = ret[outside].mean() if outside.mean() >= 0.3 else ret.mean()
    abn = ret - normal  # 超额收益 = 实际收益 - 正常收益
    mat = np.stack([abn.values[i + offsets] for i in idx])  # 事件数 × 窗口长度
    car = mat.cumsum(axis=1)
    n = len(idx)
    return pd.DataFrame(
        {
            "平均超额收益": mat.mean(axis=0),
            "CAR": car.mean(axis=0),
            "CAR_t值": car.mean(axis=0) / (car.std(axis=0, ddof=1) / np.sqrt(n)),
            "事件数": n,
        },
        index=pd.Index(offsets, name="相对天数"),
    )


def placebo_test(close: pd.Series, events, window: int = 10, n_trials: int = 500, seed: int = 0) -> dict:
    """安慰剂检验：随机抽同样数量的日期，算它们的最终 CAR，
    看真实事件的 CAR 在随机分布里有多极端（双侧 p 值）。"""
    real = event_study(close, events, window)
    real_car = real["CAR"].iloc[-1]
    n_events = int(real["事件数"].iloc[0])
    dates = close.index[window + 1 : len(close) - window - 1]
    rng = np.random.default_rng(seed)
    sims = []
    for _ in range(n_trials):
        pick = rng.choice(dates, size=n_events, replace=False)
        sims.append(event_study(close, pick, window)["CAR"].iloc[-1])
    sims = np.array(sims)
    p = (np.abs(sims - sims.mean()) >= abs(real_car - sims.mean())).mean()
    return {"事件CAR": real_car, "随机CAR均值": sims.mean(), "随机CAR标准差": sims.std(), "p值": p}
