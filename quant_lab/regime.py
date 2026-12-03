"""市场环境识别：给每个交易日贴标签，供多模型系统按环境挑模型。

维度（都只用当天及以前的数据）：
  趋势   SPY 收盘 vs 200 日均线
  波动   VIX <16 平静 / 16–25 正常 / >25 恐慌
  期限   VIX/VIX3M >1 = 倒挂（恐慌中）；倒挂结束后 20 个交易日内 = 恐慌退潮
  广度   领涨股数量比 20 天前多 = 扩张
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def label(spy: pd.Series, vix: pd.Series, vix3m: pd.Series | None = None, leaders: pd.Series | None = None) -> pd.DataFrame:
    idx = spy.index
    vix = vix.reindex(idx).ffill()
    out = pd.DataFrame(index=idx)
    out["趋势"] = np.where(spy > spy.rolling(200, min_periods=150).mean(), "上升", "下降")
    out["波动"] = pd.cut(vix, [0, 16, 25, 1e9], labels=["平静", "正常", "恐慌"]).astype(str)
    if vix3m is not None:
        ratio = vix / vix3m.reindex(idx).ffill()
        inv = ratio > 1
        ended = inv.shift(1, fill_value=False) & ~inv
        recent_end = ended.astype(int).rolling(20, min_periods=1).max().astype(bool) & ~inv
        out["期限"] = np.where(inv, "倒挂", np.where(recent_end, "恐慌退潮", "正常"))
    if leaders is not None:
        ld = leaders.reindex(idx)
        out["广度"] = np.where(ld > ld.shift(20), "扩张", "收缩")
    out["环境"] = out["趋势"] + "·" + out["波动"]
    return out
