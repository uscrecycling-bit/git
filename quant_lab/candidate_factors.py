"""TA / MA / SA 候选因子（只用免费数据）。约定：先按"本意"定义方向，是否有效、方向对不对，交给检验。

TA（技术）
  距50日线      收盘 / 50 日均线 − 1
  均线多头      50 日均线 / 200 日均线 − 1
  RSI14         相对强弱
  布林%B        在 20 日布林带中的位置
  趋势一致性    近 63 天收盘在 50 日均线上方的天数比例
  动量6-1       近 6 个月（去掉最近 1 个月）涨幅
  反转5日       −近 5 日涨幅（短期反转）
  整数关口位置  在整数价位格子里的位置，0 = 刚站上整数、接近 1 = 快到下一个整数
MA（资金）
  OBV顶背离63   近 63 天“价格创 20 日新高但 OBV 没创新高”的天数（本意看空，所以取负）
  上涨成交占比20 近 20 天上涨日成交量 / 总成交量
  换手变化      log(20 日均量 / 120 日均量)
  量价相关63    日收益与成交量变化的 63 日相关系数
SA（情绪，免费部分）
  场外卖空占比60  FINRA 场外卖空量 / 总量，60 日平均（DIX 思路：高 = 客户在买）
  卖空占比变化    5 日平均 − 60 日平均
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def ta_factors(close: pd.DataFrame) -> dict[str, pd.DataFrame]:
    ma50 = close.rolling(50, min_periods=40).mean()
    ma200 = close.rolling(200, min_periods=150).mean()
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    m20, s20 = close.rolling(20).mean(), close.rolling(20).std()
    unit = pd.DataFrame(np.where(close > 100, 10.0, np.where(close > 30, 5.0, 1.0)), index=close.index, columns=close.columns)
    return {
        "距50日线": close / ma50 - 1,
        "均线多头": ma50 / ma200 - 1,
        "RSI14": 100 - 100 / (1 + up / dn.replace(0, np.nan)),
        "布林%B": (close - (m20 - 2 * s20)) / (4 * s20).replace(0, np.nan),
        "趋势一致性": (close > ma50).astype(float).where(ma50.notna()).rolling(63, min_periods=40).mean(),
        "动量6-1": close.shift(21) / close.shift(126) - 1,
        "反转5日": -(close / close.shift(5) - 1),
        "整数关口位置": (close % unit) / unit,
    }


def ma_factors(close: pd.DataFrame, volume: pd.DataFrame) -> dict[str, pd.DataFrame]:
    vol = volume.reindex_like(close).astype(float)
    ret = close.pct_change(fill_method=None)
    obv = (np.sign(ret).fillna(0) * vol.fillna(0)).cumsum()
    hi20 = close >= close.rolling(20, min_periods=15).max()
    div = (hi20 & (obv < obv.rolling(20, min_periods=15).max())).astype(float)
    upv = vol.where(ret > 0, 0.0).rolling(20, min_periods=15).sum()
    dvol = np.log(vol.replace(0, np.nan)).diff()
    return {
        "OBV顶背离63": -div.rolling(63, min_periods=40).sum(),
        "上涨成交占比20": upv / vol.rolling(20, min_periods=15).sum().replace(0, np.nan),
        "换手变化": np.log(vol.rolling(20, min_periods=15).mean() / vol.rolling(120, min_periods=80).mean()),
        "量价相关63": ret.rolling(63, min_periods=40).corr(dvol),
    }


def sa_factors(short_ratio: pd.DataFrame, index: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    r = short_ratio.reindex(index)
    return {
        "场外卖空占比60": r.rolling(60, min_periods=40).mean(),
        "卖空占比变化": r.rolling(5, min_periods=4).mean() - r.rolling(60, min_periods=40).mean(),
    }


TA_NAMES = ["动量12-1", "52周高点", "距50日线", "均线多头", "RSI14", "布林%B", "趋势一致性", "动量6-1", "反转5日", "整数关口位置"]
MA_NAMES = ["净流入21日", "CMF20", "MFI14", "成交额异常", "非流动性", "OBV顶背离63", "上涨成交占比20", "换手变化", "量价相关63"]
SA_NAMES = ["场外卖空占比60", "卖空占比变化"]
