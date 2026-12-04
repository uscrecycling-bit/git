"""Alpaca 免费档期权历史（2024-02 起，延迟 15 分钟的 OPRA 日线）→ 每只标的的每日派生指标。

只保存派生指标（成交量 P/C、平值隐含波动率、偏度），不保存原始合约行情（授权数据不进公开仓库）。
口径：
  合约范围  到期前 45 天内、行权价在标的价格 0.75–1.25 倍之间（远虚值合约不取，P/C 只代表近价合约）
  ATM_IV    到期 20–45 天里最接近 30 天的到期日，取最接近现价的看涨、看跌各一只，用收盘价反推 IV 后平均
  偏度      同一到期日 约 90% 行权价看跌 IV − 约 110% 行权价看涨 IV
  标的价格  Alpaca 不复权日线（行权价是未复权的；拆股后的合约 OCC 会调整代码，这里按当天价格匹配）
不构成投资建议。"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from quant_lab import alpaca_data as ad

DATA = "https://data.alpaca.markets/v1beta1/options/bars"
OPT_START = pd.Timestamp("2024-02-01")
RATE = 0.04


def contracts(underlying: str, exp_gte, exp_lte) -> pd.DataFrame:
    """含已到期合约（status=inactive）。"""
    import requests

    rows = []
    for status in ("active", "inactive"):
        for base in ("https://api.alpaca.markets", "https://paper-api.alpaca.markets"):
            params = {"underlying_symbols": underlying, "status": status, "limit": 10000,
                      "expiration_date_gte": str(pd.Timestamp(exp_gte).date()),
                      "expiration_date_lte": str(pd.Timestamp(exp_lte).date())}
            ok = False
            while True:
                r = requests.get(f"{base}/v2/options/contracts", params=params, headers=ad._headers(), timeout=60)
                if r.status_code != 200:
                    break
                ok = True
                js = r.json()
                rows += js.get("option_contracts") or []
                tok = js.get("next_page_token")
                if not tok:
                    break
                params["page_token"] = tok
            if ok:
                break
    if not rows:
        return pd.DataFrame(columns=["symbol", "type", "strike", "expiration"])
    d = pd.DataFrame(rows)
    d = d.rename(columns={"strike_price": "strike", "expiration_date": "expiration"})
    d["strike"] = d["strike"].astype(float)
    d["expiration"] = pd.to_datetime(d["expiration"])
    d["oi"] = pd.to_numeric(d.get("open_interest"), errors="coerce")
    d["oi_date"] = d.get("open_interest_date")
    return d[["symbol", "type", "strike", "expiration", "oi", "oi_date"]].drop_duplicates("symbol")


def option_bars(symbols: list[str], start, end) -> pd.DataFrame:
    out = []
    for i in range(0, len(symbols), 100):
        params = {"symbols": ",".join(symbols[i:i + 100]), "timeframe": "1Day", "limit": 10000,
                  "start": ad._iso(start), "end": ad._iso(end if end is not None else ad._default_end())}
        for page in ad._paged(DATA, params, "bars"):
            for sym, bars in (page or {}).items():
                for b in bars:
                    out.append({"symbol": sym, "date": pd.Timestamp(b["t"]).tz_convert(ad.NY).normalize().tz_localize(None),
                                "close": b["c"], "volume": b["v"], "vwap": b.get("vw")})
    return pd.DataFrame(out)


def _ncdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bs_price(S, K, T, sigma, call, r=RATE):
    if T <= 0 or sigma <= 0:
        return max(0.0, (S - K) if call else (K - S))
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if call:
        return S * _ncdf(d1) - K * math.exp(-r * T) * _ncdf(d2)
    return K * math.exp(-r * T) * _ncdf(-d2) - S * _ncdf(-d1)


def implied_vol(price, S, K, T, call, r=RATE):
    """二分法反推隐含波动率；价格低于内在价值或不合理时返回 NaN。"""
    if not (price > 0 and S > 0 and K > 0 and T > 0):
        return np.nan
    lo, hi = 1e-4, 5.0
    if price < bs_price(S, K, T, lo, call, r) - 1e-6 or price > bs_price(S, K, T, hi, call, r):
        return np.nan
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if bs_price(S, K, T, mid, call, r) > price:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def daily_features(chain: pd.DataFrame, bars: pd.DataFrame, spot: pd.Series) -> pd.DataFrame:
    """chain：合约表；bars：合约日线；spot：标的不复权收盘价。返回每天一行的派生指标。"""
    if bars.empty:
        return pd.DataFrame()
    b = bars.merge(chain, on="symbol", how="inner")
    b["S"] = b["date"].map(spot)
    b = b.dropna(subset=["S"])
    b["dte"] = (b["expiration"] - b["date"]).dt.days
    b = b[(b["dte"] >= 1) & (b["strike"].between(0.75 * b["S"], 1.25 * b["S"]))]
    rows = []
    for day, g in b.groupby("date"):
        cv, pv = g.loc[g["type"] == "call", "volume"].sum(), g.loc[g["type"] == "put", "volume"].sum()
        row = {"日期": day, "看涨成交": int(cv), "看跌成交": int(pv), "PC成交": pv / cv if cv > 0 else np.nan,
               "ATM_IV": np.nan, "偏度": np.nan, "IV到期天数": np.nan, "合约数": len(g)}
        exps = g.loc[g["dte"].between(20, 45), ["expiration", "dte"]].drop_duplicates()
        if len(exps):
            e = exps.iloc[(exps["dte"] - 30).abs().argsort().iloc[0]]
            h = g[(g["expiration"] == e["expiration"]) & (g["volume"] > 0)]
            S, T = float(h["S"].iloc[0]) if len(h) else np.nan, e["dte"] / 365
            ivs = []
            for typ in ("call", "put"):
                x = h[h["type"] == typ]
                if len(x):
                    k = x.iloc[(x["strike"] - S).abs().argsort().iloc[0]]
                    ivs.append(implied_vol(k["close"], S, k["strike"], T, typ == "call"))
            ivs = [v for v in ivs if np.isfinite(v)]
            if ivs:
                row["ATM_IV"], row["IV到期天数"] = float(np.mean(ivs)), int(e["dte"])
            p = h[h["type"] == "put"]
            c = h[h["type"] == "call"]
            if len(p) and len(c):
                kp = p.iloc[(p["strike"] - 0.9 * S).abs().argsort().iloc[0]]
                kc = c.iloc[(c["strike"] - 1.1 * S).abs().argsort().iloc[0]]
                if abs(kp["strike"] / S - 0.9) < 0.04 and abs(kc["strike"] / S - 1.1) < 0.04:
                    ivp = implied_vol(kp["close"], S, kp["strike"], T, False)
                    ivc = implied_vol(kc["close"], S, kc["strike"], T, True)
                    if np.isfinite(ivp) and np.isfinite(ivc):
                        row["偏度"] = ivp - ivc
        rows.append(row)
    return pd.DataFrame(rows).set_index("日期").sort_index()


def history(underlying: str, start=OPT_START, end=None, log=print) -> pd.DataFrame:
    """按到期月份分批：取当月到期的合约 → 只取近价行权价 → 取到期前 45 天的日线 → 汇总。"""
    end = pd.Timestamp(end or pd.Timestamp.today()).normalize()
    # 免费档不能查最近 15 分钟：统一用 alpaca_data 的默认安全截止时间
    raw = ad.bars([underlying], pd.Timestamp(start) - pd.Timedelta(days=10), None, adjustment="raw")
    spot = raw[underlying]["Close"] if underlying in raw else pd.Series(dtype=float)
    spot.index = pd.DatetimeIndex(spot.index).tz_localize(None).normalize() if getattr(spot.index, "tz", None) else pd.DatetimeIndex(spot.index).normalize()
    if spot.empty:
        return pd.DataFrame()
    parts = []
    for m0 in pd.date_range(pd.Timestamp(start).to_period("M").start_time, end + pd.Timedelta(days=46), freq="MS"):
        m1 = m0 + pd.offsets.MonthEnd(0)
        ch = contracts(underlying, m0, m1)
        if ch.empty:
            continue
        win = spot.loc[m0 - pd.Timedelta(days=46): m1]
        if win.empty:
            continue
        ch = ch[ch["strike"].between(0.75 * win.min(), 1.25 * win.max())]
        b = option_bars(ch["symbol"].tolist(), max(m0 - pd.Timedelta(days=46), pd.Timestamp(start)),
                        None if m1 >= end else m1 + pd.Timedelta(days=1))
        log(f"  {underlying} {m0:%Y-%m}：合约 {len(ch)}，日线 {len(b)}")
        if len(b):
            parts.append(b.merge(ch, on="symbol"))
    if not parts:
        return pd.DataFrame()
    allb = pd.concat(parts, ignore_index=True)
    chain = allb[["symbol", "type", "strike", "expiration"]].drop_duplicates("symbol")
    return daily_features(chain, allb[["symbol", "date", "close", "volume", "vwap"]], spot)


def flag_unusual(day_bars: pd.DataFrame, chain: pd.DataFrame, spot: float, min_vol: int = 1000,
                 min_ratio: float = 3.0, min_notional: float = 500_000) -> pd.DataFrame:
    """异常期权：当天成交量 ≥ min_vol、≥ min_ratio 倍前一日未平仓量（新开仓的迹象）、成交金额 ≥ min_notional。
    日线看不出买方还是卖方，方向只按合约类型和虚实值描述。"""
    b = day_bars.merge(chain, on="symbol", how="inner")
    if b.empty:
        return b
    b["金额"] = b["volume"] * b["vwap"].fillna(b["close"]) * 100
    b["量/仓"] = b["volume"] / b["oi"].where(b["oi"] > 0)
    b["虚实"] = (b["strike"] / spot - 1).where(b["type"] == "call", 1 - b["strike"] / spot)
    b["到期天数"] = (b["expiration"] - b["date"]).dt.days
    # 剩余 ≤3 天的合约（含 0DTE）天然“量远大于仓”，是日内交易而不是建仓，排除
    hit = b[(b["到期天数"] > 3) & (b["volume"] >= min_vol) & ((b["量/仓"] >= min_ratio) | b["oi"].fillna(0).eq(0))
            & (b["金额"] >= min_notional)]
    return hit.sort_values("金额", ascending=False)


def unusual(underlying: str, max_days: int = 60):
    """最近一个交易日的异常期权 + 未平仓汇总（用于积累 OI 历史）。"""
    raw = ad.bars([underlying], pd.Timestamp.today() - pd.Timedelta(days=10), None, adjustment="raw")
    if underlying not in raw or raw[underlying].empty:
        return None, None
    sp = raw[underlying]["Close"]
    last_day = pd.Timestamp(sp.index[-1]).tz_localize(None).normalize() if sp.index.tz is not None else pd.Timestamp(sp.index[-1]).normalize()
    spot = float(sp.iloc[-1])
    ch = contracts(underlying, last_day, last_day + pd.Timedelta(days=max_days))
    if ch.empty:
        return None, None
    oi = {"日期": last_day, "代码": underlying, "现价": spot,
          "看涨未平仓": float(ch.loc[ch["type"] == "call", "oi"].sum()), "看跌未平仓": float(ch.loc[ch["type"] == "put", "oi"].sum())}
    oi["PC未平仓"] = oi["看跌未平仓"] / oi["看涨未平仓"] if oi["看涨未平仓"] > 0 else np.nan
    near = ch[ch["strike"].between(0.7 * spot, 1.3 * spot)]
    bars = option_bars(near["symbol"].tolist(), last_day, None)
    if bars.empty:
        return pd.DataFrame(), oi
    bars = bars[bars["date"] == bars["date"].max()]
    oi["看涨成交"] = float(bars.merge(near, on="symbol").query("type == 'call'")["volume"].sum())
    oi["看跌成交"] = float(bars.merge(near, on="symbol").query("type == 'put'")["volume"].sum())
    big = underlying in ("SPY", "QQQ", "IWM", "DIA")  # 指数 ETF 成交巨大，门槛提高到 500 万美元
    hit = flag_unusual(bars, near, spot, min_notional=5_000_000 if big else 500_000)
    if len(hit):
        hit.insert(0, "代码", underlying)
    return hit, oi
