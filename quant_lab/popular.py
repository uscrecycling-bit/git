"""自建"热度榜"：仿照 W3Data / Megapro 的 Most Popular Stocks，全部用免费数据。

列                 我们的来源
社交热度排名         ApeWisdom（统计 Reddit 等社区的提及次数，免费公开 API）
涨跌幅 / 年内涨幅    雅虎财经日线
暗池资金流（代理）   FINRA 每日卖空成交量（场外 / 暗池等报告设施）。
                    思路来自 SqueezeMetrics 的 DIX：场外成交里的"卖空"多数是做市商卖给买方客户，
                    所以卖空占比高 ≈ 客户在买。我们看它相对自己 20 日均值的偏离：高于均值记"偏多"。
                    金额 = 当天场外卖空量 × 收盘价（只是买盘规模的粗略代理）。
恐惧贪婪（个股）     0–100，五项的平均分位：RSI14、距 52 周高点、相对 125 日均线、20 日涨幅、上涨日成交占比
期权隐含波动率       雅虎期权链，7 天以上最近到期日的平值 IV（过滤明显错误的数据）

这些都是"描述"，有没有预测力要攒数据后检验（见 examples/ 里的检验方法）。
"""
from __future__ import annotations

import io
import json
import urllib.request

import numpy as np
import pandas as pd

UA = {"User-Agent": "Mozilla/5.0 (research; quant-lab)"}


def _get(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


# ---------- 社交热度 ----------
def apewisdom(pages: int = 2, filt: str = "all-stocks") -> pd.DataFrame:
    rows = []
    for p in range(1, pages + 1):
        data = json.loads(_get(f"https://apewisdom.io/api/v1.0/filter/{filt}/page/{p}"))
        rows += data.get("results", [])
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for c in ("rank", "mentions", "upvotes", "rank_24h_ago", "mentions_24h_ago"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["ticker"] = df["ticker"].str.upper()
    return df


# ---------- FINRA 场外卖空（暗池代理） ----------
def finra_day(day: pd.Timestamp) -> pd.DataFrame | None:
    url = f"https://cdn.finra.org/equity/regsho/daily/CNMSshvol{day:%Y%m%d}.txt"
    try:
        txt = _get(url).decode()
    except Exception:  # noqa: BLE001
        return None
    df = pd.read_csv(io.StringIO(txt), sep="|")
    df = df[pd.to_numeric(df["ShortVolume"], errors="coerce").notna()]
    df["Date"] = day
    return df[["Date", "Symbol", "ShortVolume", "TotalVolume"]].astype({"ShortVolume": float, "TotalVolume": float})


def finra_history(days: int = 25, end: pd.Timestamp | None = None) -> pd.DataFrame:
    day = (end or pd.Timestamp.today()).normalize()
    out, tried = [], 0
    while len(out) < days and tried < days * 2 + 5:
        if day.weekday() < 5:
            d = finra_day(day)
            if d is not None:
                out.append(d)
        day -= pd.Timedelta(days=1)
        tried += 1
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def darkpool_signal(fh: pd.DataFrame, closes: pd.Series | None = None) -> pd.DataFrame:
    """每只股票：最新卖空占比、20 日均值、偏离（z）、方向、金额。"""
    if fh.empty:
        return pd.DataFrame()
    fh = fh.copy()
    fh["ratio"] = fh["ShortVolume"] / fh["TotalVolume"].replace(0, np.nan)
    rows = []
    for sym, g in fh.sort_values("Date").groupby("Symbol"):
        if len(g) < 5:
            continue
        last = g.iloc[-1]
        hist = g["ratio"].iloc[:-1]
        z = (last["ratio"] - hist.mean()) / hist.std() if hist.std() > 0 else 0.0
        rows.append({"ticker": sym, "暗池日期": last["Date"].date(), "场外卖空占比": last["ratio"],
                     "20日均值": hist.mean(), "偏离z": z, "场外卖空量": last["ShortVolume"]})
    out = pd.DataFrame(rows).set_index("ticker")
    out["暗池方向"] = np.where(out["偏离z"] > 0.5, "偏多", np.where(out["偏离z"] < -0.5, "偏空", "中性"))
    if closes is not None:
        out["暗池买盘$"] = out["场外卖空量"] * closes.reindex(out.index)
    return out


def darkpool_short_average(short: pd.Series, *, window: str = "365D", min_obs: int = 250) -> tuple[pd.Series, pd.Series]:
    """Trailing 365-calendar-day mean and W3-style label; require 250 observations."""
    x = pd.to_numeric(short, errors="coerce").dropna().sort_index()
    if not isinstance(x.index, pd.DatetimeIndex):
        raise TypeError("short-volume series must use a DatetimeIndex")
    x = x.loc[~x.index.duplicated(keep="last")]
    avg = x.rolling(window, min_periods=min_obs).mean()
    state = pd.Series("数据不足", index=x.index, dtype="object")
    ready = avg.notna()
    state.loc[ready & x.gt(avg)] = "Bullish"
    state.loc[ready & x.lt(avg)] = "Bearish"
    state.loc[ready & x.eq(avg)] = "Neutral"
    return avg, state


def darkpool_short_observations(short: pd.Series, *, window: str = "365D") -> pd.Series:
    """Count valid observations contributing to the trailing calendar-window mean."""
    x = pd.to_numeric(short, errors="coerce").dropna().sort_index()
    if not isinstance(x.index, pd.DatetimeIndex):
        raise TypeError("short-volume series must use a DatetimeIndex")
    x = x.loc[~x.index.duplicated(keep="last")]
    return x.rolling(window, min_periods=1).count()


# ---------- 个股恐惧贪婪 ----------
def fear_greed(d: pd.DataFrame) -> float:
    """d：单只股票日线。五项各自在过去一年里的分位，取平均 ×100。"""
    c, v = d["Close"], d["Volume"]
    if len(c) < 260:
        return np.nan
    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    hi = c / c.rolling(252).max()
    ma = c / c.rolling(125).mean()
    r20 = c.pct_change(20)
    upv = (v.where(delta > 0, 0)).rolling(20).sum() / v.rolling(20).sum()
    parts = []
    for s in (rsi, hi, ma, r20, upv):
        w = s.iloc[-252:].dropna()
        if len(w) > 50:
            parts.append((w < w.iloc[-1]).mean())
    return float(np.mean(parts) * 100) if parts else np.nan


def fg_label(x: float) -> str:
    if not np.isfinite(x):
        return "—"
    return "极度恐惧" if x < 20 else "恐惧" if x < 40 else "中性" if x < 60 else "贪婪" if x < 80 else "极度贪婪"


# ---------- 期权 IV ----------
def atm_iv(ticker: str, spot: float) -> float:
    import yfinance as yf

    tk = yf.Ticker(ticker)
    today = pd.Timestamp.today().normalize()
    for e in tk.options[:6]:
        if (pd.Timestamp(e) - today).days < 7:
            continue
        ch = tk.option_chain(e)
        o = pd.concat([ch.calls, ch.puts])
        o = o[(o["strike"] > 0.8 * spot) & (o["strike"] < 1.2 * spot) & (o["openInterest"].fillna(0) > 0)
              & (o["impliedVolatility"] > 0.10) & (o["bid"].fillna(0) > 0)]
        if o.empty:
            return np.nan
        near = o.loc[(o["strike"] - spot).abs().nsmallest(4).index, "impliedVolatility"]
        iv = float(near.median())
        return iv if 0.10 < iv < 3 else np.nan
    return np.nan
