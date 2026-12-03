"""ThetaData（v3 Theta Terminal 本地 REST，默认 http://127.0.0.1:25503/v3）客户端 + 期权日终特征。

Terminal 需要单独启动（Java 21+）：工作流里用 GitHub Secrets 的 THETADATA_USER / THETADATA_PASS 写 creds.txt 后运行
  java -jar ThetaTerminalv3.jar
免费档：期权日终（EOD）数据，2023-06 起，每分钟 30 次请求。原始期权数据只供个人使用，不写进仓库，只存算好的特征。
"""
from __future__ import annotations

import io
import os
import time
from math import erf, exp, log, pi, sqrt

import numpy as np
import pandas as pd

BASE = os.getenv("THETA_URL", "http://127.0.0.1:25503/v3")
MIN_INTERVAL = float(os.getenv("THETA_MIN_INTERVAL", "2.1"))  # 免费档 30 次/分钟
_LAST = [0.0]


def _parse(text: str) -> pd.DataFrame:
    t = text.strip()
    if not t:
        return pd.DataFrame()
    if t[0] in "[{":
        import json

        js = json.loads(t)
        if isinstance(js, dict):
            js = js.get("response", js.get("data", js))
        if isinstance(js, dict):  # 列式 {列: [...]}
            return pd.DataFrame(js)
        return pd.DataFrame(js)
    return pd.read_csv(io.StringIO(t))


def get(path: str, **params) -> pd.DataFrame:
    import requests

    for attempt in range(6):
        wait = _LAST[0] + MIN_INTERVAL - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _LAST[0] = time.monotonic()
        r = requests.get(f"{BASE}/{path.lstrip('/')}", params=params, timeout=120)
        if r.status_code in (429, 503):
            time.sleep(min(60, 5 * 2 ** attempt))
            continue
        if r.status_code == 472 or r.status_code == 404:  # 无数据
            return pd.DataFrame()
        r.raise_for_status()
        return _parse(r.text)
    return pd.DataFrame()


def option_eod_chain(symbol: str, day: pd.Timestamp) -> pd.DataFrame:
    """某天所有合约的日终报价（expiration=*）。标准化列：expiration, strike, right(C/P), bid, ask, close, volume。"""
    d = pd.Timestamp(day).strftime("%Y%m%d")
    df = get("option/history/eod", symbol=symbol, expiration="*", start_date=d, end_date=d, format="csv")
    if df.empty:
        return df
    df.columns = [c.lower() for c in df.columns]
    df["right"] = df["right"].astype(str).str.upper().str[0]
    df["expiration"] = pd.to_datetime(df["expiration"].astype(str))
    for c in ("strike", "bid", "ask", "close", "volume"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if df["strike"].median() > 10000:  # 旧格式以千分之一美元计
        df["strike"] = df["strike"] / 1000
    return df


def option_oi_chain(symbol: str, day: pd.Timestamp) -> pd.DataFrame:
    d = pd.Timestamp(day).strftime("%Y%m%d")
    df = get("option/history/open_interest", symbol=symbol, expiration="*", start_date=d, end_date=d, format="csv")
    if df.empty:
        return df
    df.columns = [c.lower() for c in df.columns]
    df["right"] = df["right"].astype(str).str.upper().str[0]
    df["expiration"] = pd.to_datetime(df["expiration"].astype(str))
    df["strike"] = pd.to_numeric(df["strike"], errors="coerce")
    if df["strike"].median() > 10000:
        df["strike"] = df["strike"] / 1000
    oi_col = next(c for c in df.columns if "open_interest" in c or c == "oi")
    return df.rename(columns={oi_col: "oi"})[["expiration", "strike", "right", "oi"]]


# ---------------- Black-Scholes 隐含波动率 ----------------

def _ncdf(x):
    return 0.5 * (1 + erf(x / sqrt(2)))


def bs_price(S, K, T, r, sig, right):
    if T <= 0 or sig <= 0:
        return max(0.0, (S - K) if right == "C" else (K - S))
    d1 = (log(S / K) + (r + 0.5 * sig * sig) * T) / (sig * sqrt(T))
    d2 = d1 - sig * sqrt(T)
    if right == "C":
        return S * _ncdf(d1) - K * exp(-r * T) * _ncdf(d2)
    return K * exp(-r * T) * _ncdf(-d2) - S * _ncdf(-d1)


def implied_vol(price, S, K, T, r, right, lo=0.01, hi=5.0):
    intrinsic = max(0.0, (S - K) if right == "C" else (K - S))
    if not np.isfinite(price) or price <= intrinsic + 1e-6 or T <= 0:
        return np.nan
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if bs_price(S, K, T, r, mid, right) > price:
            hi = mid
        else:
            lo = mid
        if hi - lo < 1e-5:
            break
    v = 0.5 * (lo + hi)
    return v if 0.011 < v < 4.99 else np.nan


def bs_gamma(S, K, T, r, sig):
    if T <= 0 or sig <= 0 or not np.isfinite(sig):
        return 0.0
    d1 = (log(S / K) + (r + 0.5 * sig * sig) * T) / (sig * sqrt(T))
    return exp(-0.5 * d1 * d1) / sqrt(2 * pi) / (S * sig * sqrt(T))


def chain_features(chain: pd.DataFrame, oi: pd.DataFrame, spot: float, day: pd.Timestamp, r: float = 0.04) -> dict:
    """一天一只股票的期权特征：
    IV价差      ATM 看涨 IV − ATM 看跌 IV（Cremers-Weinbaum；正 = 看涨更贵，偏多）
    偏斜        价外 10% 看跌 IV − ATM 看涨 IV（Xing-Zhang-Zhao；高 = 恐慌保护贵，偏空）
    ATM_IV      30 天左右到期的 ATM 平均 IV
    PC_OI       看跌 / 看涨 未平仓量
    PC_量       看跌 / 看涨 成交量
    GEX         做市商 gamma 敞口（假设客户买看涨、卖看跌的常见口径），以每涨 1% 的美元计，除以市值无关，只看符号和相对大小
    """
    if chain.empty or not np.isfinite(spot) or spot <= 0:
        return {}
    c = chain.copy()
    c["T"] = (c["expiration"] - pd.Timestamp(day)).dt.days / 365.0
    c = c[(c["T"] > 5 / 365) & (c["T"] < 0.5)]
    mid = (c["bid"] + c["ask"]) / 2
    c["px"] = mid.where((c["bid"] > 0) & (c["ask"] >= c["bid"]), c.get("close"))
    c["m"] = c["strike"] / spot
    # 选最接近 30 天的到期日
    exps = c.groupby("expiration")["T"].first()
    if exps.empty:
        return {}
    e30 = (exps - 30 / 365).abs().idxmin()
    x = c[c["expiration"] == e30].copy()
    x["iv"] = [implied_vol(p, spot, k, t, r, rt) for p, k, t, rt in zip(x["px"], x["strike"], x["T"], x["right"])]
    calls, puts = x[x["right"] == "C"].dropna(subset=["iv"]), x[x["right"] == "P"].dropna(subset=["iv"])
    out = {}
    if len(calls) and len(puts):
        ac = calls.iloc[(calls["m"] - 1).abs().argsort()[:2]]["iv"].mean()
        ap = puts.iloc[(puts["m"] - 1).abs().argsort()[:2]]["iv"].mean()
        otm = puts.iloc[(puts["m"] - 0.9).abs().argsort()[:2]]
        out.update({"IV价差": ac - ap, "ATM_IV": (ac + ap) / 2,
                    "偏斜": otm["iv"].mean() - ac if (otm["m"] - 0.9).abs().min() < 0.05 else np.nan})
    vol = c.groupby("right")["volume"].sum() if "volume" in c else pd.Series(dtype=float)
    if vol.get("C", 0) > 0:
        out["PC_量"] = vol.get("P", 0) / vol["C"]
    if oi is not None and len(oi):
        o = oi.merge(c[["expiration", "strike", "right", "T", "px"]], on=["expiration", "strike", "right"], how="inner")
        tot = o.groupby("right")["oi"].sum()
        if tot.get("C", 0) > 0:
            out["PC_OI"] = tot.get("P", 0) / tot["C"]
        o = o[(o["strike"] / spot).between(0.7, 1.3)]
        if len(o):
            iv = [implied_vol(p, spot, k, t, r, rt) for p, k, t, rt in zip(o["px"], o["strike"], o["T"], o["right"])]
            g = np.array([bs_gamma(spot, k, t, r, s) for k, t, s in zip(o["strike"], o["T"], iv)])
            sign = np.where(o["right"] == "C", 1.0, -1.0)
            out["GEX"] = float(np.nansum(sign * g * o["oi"].to_numpy() * 100 * spot * spot * 0.01))
    return out
