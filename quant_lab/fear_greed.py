"""Fear and greed v3 observations, with v2 preserved for comparison."""
from __future__ import annotations

import numpy as np
import pandas as pd

WIN = 756  # 3 年
MINP = 252


def _rank(s: pd.Series) -> pd.Series:
    return s.rolling(WIN, min_periods=MINP).apply(lambda x: (x[:-1] < x[-1]).mean() + 0.5 * (x[:-1] == x[-1]).mean(), raw=True)


def raw_stock_components(d: pd.DataFrame, opt=None) -> pd.DataFrame:
    """d：Close、Volume（日线）；opt：可选，含 PC成交、偏度（按日期）。返回各分项原值（越高越贪婪）。"""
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
    return pd.DataFrame(raw)


def components_v2(d, opt=None):
    return raw_stock_components(d, opt).apply(_rank)


def normalized(raw):
    prior = raw.shift(1).rolling(WIN, min_periods=MINP)
    mean, spread = prior.mean(), prior.std(ddof=0)
    z = (raw - mean) / spread.replace(0, np.nan)
    z = z.mask(spread.eq(0) & raw.eq(mean), 0)
    return z.clip(-2.5, 2.5) / 5 + .5


def components(d, opt=None, benchmark=None):
    raw = raw_stock_components(d, opt)
    if benchmark is not None:
        raw["20日风险偏好"] = d["Close"].pct_change(20, fill_method=None) - benchmark.reindex(d.index).pct_change(20, fill_method=None)
    return normalized(raw)


def score(comp):
    core = ("52周位置", "相对200日线", "RSI", "20日涨跌")
    return (comp.mean(axis=1) * 100).where(comp.loc[:, core].notna().all(axis=1))


def raw_market_components(close, volume, members, vix, put_call):
    spy = close["SPY"]
    stocks = close.reindex(columns=members.columns)
    vol = volume.reindex_like(stocks)
    ret = stocks.pct_change(fill_method=None)
    high = stocks.shift().rolling(252, min_periods=200).max()
    low = stocks.shift().rolling(252, min_periods=200).min()
    eligible = members & stocks.notna() & high.notna() & low.notna()
    count = eligible.sum(axis=1)
    strength = ((stocks.gt(high) & eligible).sum(axis=1) - (stocks.lt(low) & eligible).sum(axis=1)) / count.where(count >= 300)
    usable = members & ret.notna() & vol.gt(0)
    adv = vol.where(usable & ret.gt(0), 0).sum(axis=1)
    dec = vol.where(usable & ret.lt(0), 0).sum(axis=1)
    balanced = ((adv - dec) / (adv + dec).replace(0, np.nan)).where(usable.sum(axis=1) >= 300)
    osc = balanced.ewm(span=19, min_periods=19).mean() - balanced.ewm(span=39, min_periods=39).mean()
    summation = osc.fillna(0).cumsum().where(balanced.notna())
    vix = vix.reindex(spy.index)
    raw = pd.DataFrame({
        "市场动量": spy / spy.rolling(125).mean() - 1,
        "新高新低": strength,
        "上涨/下跌成交量广度": summation,
        "期权 Put/Call": -put_call.reindex(spy.index).rolling(5, min_periods=3).mean(),
        "市场波动": -(vix / vix.rolling(50, min_periods=40).mean() - 1),
        "避险需求": (spy / close["IEF"]).pct_change(20, fill_method=None),
        "高收益债需求": (close["HYG"] / close["LQD"]).pct_change(20, fill_method=None),
    })
    return raw


def market_components(close, volume, members, vix, put_call):
    return normalized(raw_market_components(close, volume, members, vix, put_call))


def market_score(comp):
    return (comp.mean(axis=1) * 100).where(comp.notna().sum(axis=1) >= 5)


WEIGHT = {"放量方向": 0.5}


def score_v2(comp: pd.DataFrame) -> pd.Series:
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
