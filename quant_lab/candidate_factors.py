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
TA 第二批（学术文献里反复出现、只用日线就能算）
  残差动量      剔除 SPY 后的个股自身收益，12-1 月累计 / 残差波动（Blitz 等）
  动量质量      −信息离散度：同样涨幅，靠很多小涨日累积的更好（Da 等，frog-in-the-pan）
  趋势R²126     半年对数价格对时间的拟合度 R²，乘以趋势方向
  MAX21         −近 21 天最大单日涨幅（Bali 等：彩票型股票后续偏弱）
  特质波动63    −近 63 天残差波动
  隔夜动量252   近一年隔夜收益之和（开盘 / 前收）
  日内动量252   近一年日内收益之和（收盘 / 开盘）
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


def ta_factors2(close: pd.DataFrame, open_px: pd.DataFrame, spy: pd.Series) -> dict[str, pd.DataFrame]:
    ret = close.pct_change(fill_method=None)
    m = spy.reindex(close.index).pct_change(fill_method=None)
    var = m.rolling(252, min_periods=200).var()
    beta = ret.rolling(252, min_periods=200).cov(m).div(var, axis=0)
    resid = ret - beta.mul(m, axis=0)
    rs = resid.shift(21).rolling(231, min_periods=180)
    mom = close.shift(21) / close.shift(252) - 1
    pos = (ret > 0).astype(float).where(ret.notna()).shift(21).rolling(231, min_periods=180).mean()
    neg = (ret < 0).astype(float).where(ret.notna()).shift(21).rolling(231, min_periods=180).mean()
    lp = np.log(close)
    t = pd.Series(np.arange(len(close), dtype=float), index=close.index)
    corr = lp.rolling(126, min_periods=100).corr(t)
    op = open_px.reindex_like(close)
    on = np.log(op / close.shift(1))
    intra = np.log(close / op)
    return {
        "残差动量": rs.sum() / rs.std().replace(0, np.nan),
        "动量质量": -(np.sign(mom) * (neg - pos)),
        "趋势R²126": np.sign(corr) * corr ** 2,
        "MAX21": -ret.rolling(21, min_periods=15).max(),
        "特质波动63": -resid.rolling(63, min_periods=40).std(),
        "隔夜动量252": on.rolling(252, min_periods=200).sum(),
        "日内动量252": intra.rolling(252, min_periods=200).sum(),
    }


TA2_NAMES = ["残差动量", "动量质量", "趋势R²126", "MAX21", "特质波动63", "隔夜动量252", "日内动量252"]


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


TA_NAMES = ["动量12-1", "52周高点", "距50日线", "均线多头", "RSI14", "布林%B", "趋势一致性", "动量6-1", "反转5日", "整数关口位置"] + TA2_NAMES
MA_NAMES = ["净流入21日", "CMF20", "MFI14", "成交额异常", "非流动性", "OBV顶背离63", "上涨成交占比20", "换手变化", "量价相关63"]
SA_NAMES = ["场外卖空占比60", "卖空占比变化"]
