"""Alpaca 期权历史（2024-02 起，默认行情按账户权限）→ 每只标的的每日派生指标。

只保存派生指标（成交量 P/C、平值隐含波动率、偏度），不保存原始合约行情（授权数据不进公开仓库）。
口径：
  合约范围  到期前 45 天内、行权价在标的价格 0.75–1.25 倍之间（远虚值合约不取，P/C 只代表近价合约）
  ATM_IV    到期 20–45 天里最接近 30 天的到期日，取最接近现价的看涨、看跌各一只，用收盘价反推 IV 后平均
  偏度      同一到期日 约 90% 行权价看跌 IV − 约 110% 行权价看涨 IV
  标的价格  Alpaca 不复权日线（行权价是未复权的；按当天价格匹配，排除 Alpaca 日线接口不支持的调整合约代码）
不构成投资建议。"""
from __future__ import annotations

import math
import re
import time
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Lock, local

import requests

import numpy as np
import pandas as pd

from quant_lab import alpaca_data as ad, sip_sessions

DATA = "https://data.alpaca.markets/v1beta1/options/bars"
OPT_START = pd.Timestamp("2024-02-01")
RATE = 0.04
OPTION_BAR_SYMBOL = re.compile(r"[A-Z]{1,5}[0-9]{6,7}[CP][0-9]{8}")


BAR_COLUMNS = ["symbol", "date", "close", "volume", "vwap"]
CHAIN_COLUMNS = ["symbol", "type", "strike", "expiration", "oi", "oi_date"]


class _ThrottledSession:
    """One persistent HTTP connection per worker under a shared request budget."""

    def __init__(self):
        self._lock, self._local = Lock(), local()
        self._next = 0.0

    def get(self, *args, **kwargs):
        if not hasattr(self._local, "session"):
            self._local.session = requests.Session()
        with self._lock:
            time.sleep(max(0, self._next - time.monotonic()))
            self._next = time.monotonic() + ad.MIN_INTERVAL
        return self._local.session.get(*args, **kwargs)


_SESSION = _ThrottledSession()


def _error_message(exc):
    status = sip_sessions.fetch_error(exc)
    try:
        message = str(exc.response.json().get("message", ""))
    except (AttributeError, ValueError):
        message = ""
    # Retain the useful API response but never echo URLs, credentials or the entire symbol list.
    message = re.sub(r"https?://\S+", "[URL]", message)
    for value in (ad._headers().values() if ad.has_keys() else ()):
        if value:
            message = message.replace(value, "[REDACTED]")
    return status + (f" [{message[:180]}]" if message else "")


class UnderlyingSymbolRejected(RuntimeError):
    """Provider explicitly rejected the single underlying symbol; not a zero-data result."""


def _underlying_bars(underlying, start, end):
    # Match the repository's daily_panel naming convention for ordinary class shares
    # (BRK-B -> BRK.B); don't guess preferred-share, warrant, or other suffix mappings.
    symbol = underlying.replace("-", ".") if re.fullmatch(r"[A-Z]+-[A-Z]", underlying) else underlying
    try:
        return symbol, ad.bars([symbol], start, end, adjustment="raw")
    except requests.HTTPError as exc:
        status = getattr(exc.response, "status_code", None)
        try:
            payload = exc.response.json()
            message = str(payload.get("message", "")) if isinstance(payload, dict) else ""
        except (AttributeError, ValueError):
            message = ""
        # Only an explicit symbol validation message on this single-symbol stock-bars
        # call qualifies. Never classify arbitrary 400, authorization, 429 or 5xx as unsupported.
        invalid_symbol = re.search(
            r"\b(?:invalid|unknown|unsupported)\s+(?:(?:stock|asset|underlying)\s+)?symbols?\b|"
            r"\bsymbols?\b[^\n]{0,80}\b(?:is invalid|not found|not supported)\b",
            message, re.IGNORECASE,
        )
        if status == 400 and invalid_symbol:
            raise UnderlyingSymbolRejected(f"标的日线 {_error_message(exc)}") from None
        raise RuntimeError(f"标的日线 {_error_message(exc)}") from None


def _contract_pages(underlying, exp_gte, exp_lte, status):
    params = {"underlying_symbols": underlying, "status": status, "limit": 10000,
              "expiration_date_gte": str(pd.Timestamp(exp_gte).date()),
              "expiration_date_lte": str(pd.Timestamp(exp_lte).date())}
    for base in ("https://paper-api.alpaca.markets", "https://api.alpaca.markets"):
        try:
            return list(ad._paged(base + "/v2/options/contracts", params, "option_contracts", _SESSION))
        except requests.HTTPError as exc:
            if base.endswith("paper-api.alpaca.markets") and exc.response.status_code in (401, 403):
                continue
            raise RuntimeError(f"期权合约 {status} {_error_message(exc)}") from None


def contracts(underlying: str, exp_gte, exp_lte) -> pd.DataFrame:
    """Query both active and inactive contracts and follow all pagination tokens."""
    rows = [row for status in ("active", "inactive")
            for page in _contract_pages(underlying, exp_gte, exp_lte, status) for row in page]
    if not rows:  # 带类型的空表：新上市股票（GEV 等）早期月份没有合约，空表和有数据的月份拼接后到期日不能变成 object
        return pd.DataFrame({"symbol": pd.Series(dtype=object), "type": pd.Series(dtype=object),
                             "strike": pd.Series(dtype=float), "expiration": pd.Series(dtype="datetime64[ns]"),
                             "oi": pd.Series(dtype=float), "oi_date": pd.Series(dtype=object)})[CHAIN_COLUMNS]
    d = pd.DataFrame(rows).rename(columns={"strike_price": "strike", "expiration_date": "expiration"})
    d["strike"] = pd.to_numeric(d["strike"], errors="coerce")
    d["expiration"] = pd.to_datetime(d["expiration"], errors="coerce")
    d["oi"] = pd.to_numeric(d.get("open_interest"), errors="coerce")
    d["oi_date"] = d.get("open_interest_date")
    return d[CHAIN_COLUMNS].dropna(subset=["strike", "expiration"]).drop_duplicates("symbol")


def _option_batch(symbols, start, end):
    params = {"symbols": ",".join(symbols), "timeframe": "1Day", "limit": 10000,
              "start": ad._iso(start), "end": ad._iso(end)}
    out = []
    try:
        for page in ad._paged(DATA, params, "bars", _SESSION):
            for sym, bars in (page or {}).items():
                for bar in bars:
                    day = pd.Timestamp(bar["t"]).tz_convert(ad.NY).normalize().tz_localize(None)
                    out.append({"symbol": sym, "date": day, "close": bar["c"],
                                "volume": bar["v"], "vwap": bar.get("vw")})
    except requests.HTTPError as exc:
        message = _error_message(exc)
        status = exc.response.status_code
        # Reduce an oversized request. Nothing is published if a smaller request still fails.
        if len(symbols) > 1 and (status == 414 or status == 400 and
                                 any(word in message.lower() for word in ("too many symbols", "maximum of", "uri too long"))):
            mid = len(symbols) // 2
            return _option_batch(symbols[:mid], start, end) + _option_batch(symbols[mid:], start, end)
        raise RuntimeError(f"期权日线 {ad._iso(start)} – {ad._iso(end)}，{len(symbols)} 合约，{message}") from None
    return out


def option_bars(symbols: list[str], start, end) -> pd.DataFrame:
    safe = pd.Timestamp(ad._default_end())
    lower = max(pd.Timestamp(ad._iso(start)), pd.Timestamp(ad._iso(OPT_START)))
    upper = min(pd.Timestamp(ad._iso(end)), safe) if end is not None else safe
    # The contract catalog also returns adjusted roots rejected by the market data endpoint.
    symbols = list(dict.fromkeys(s for s in symbols if OPTION_BAR_SYMBOL.fullmatch(s)))
    if not symbols or upper < lower:
        return pd.DataFrame(columns=BAR_COLUMNS)
    batches = [symbols[i:i + 50] for i in range(0, len(symbols), 50)]
    if len(batches) == 1:
        data = _option_batch(batches[0], lower, upper)
    else:
        with ThreadPoolExecutor(max_workers=int(os.getenv("APCA_WORKERS", "2"))) as pool:  # 付费档自动加线程（scripts/alpaca_plan.py）
            data = [row for batch in pool.map(lambda x: _option_batch(x, lower, upper), batches) for row in batch]
    return pd.DataFrame(data, columns=BAR_COLUMNS).drop_duplicates(["symbol", "date"])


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


def daily_features(chain: pd.DataFrame, bars: pd.DataFrame, spot: pd.Series, dte=(1, 45), band=(0.75, 1.25)) -> pd.DataFrame:
    """chain：合约表；bars：合约日线；spot：标的不复权收盘价。返回每天一行的派生指标。
    dte / band：成交量统计的到期天数和行权价范围；band=None 为全部行权价（“全量”口径，接近 W3Data 的全链成交）。"""
    if bars.empty:
        return pd.DataFrame()
    b = bars.merge(chain, on="symbol", how="inner")
    b["expiration"] = pd.to_datetime(b["expiration"], errors="coerce")  # 防止 object 类型的到期日（GEV TypeError）
    b["date"] = pd.to_datetime(b["date"], errors="coerce")
    b["strike"] = pd.to_numeric(b["strike"], errors="coerce")
    b["S"] = b["date"].map(spot)
    b = b.dropna(subset=["S"])
    b["dte"] = (b["expiration"] - b["date"]).dt.days
    keep = b["dte"].between(*dte)
    if band is not None:
        keep &= b["strike"].between(band[0] * b["S"], band[1] * b["S"])
    b = b[keep]
    if b.empty:
        return pd.DataFrame()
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


def history(underlying: str, start=OPT_START, end=None, log=print, dte=(1, 45), band=(0.75, 1.25)) -> pd.DataFrame:
    """Use disjoint trade months and cache adjacent expiration-month contract catalogs."""
    now = pd.Timestamp.now(tz=ad.NY)
    start = max(pd.Timestamp(start).normalize(), OPT_START)
    end = min(pd.Timestamp(end or now.date()).normalize(), pd.Timestamp(now.date()))
    if start > end:
        return pd.DataFrame()
    schedule = sip_sessions.session_schedule(start, end)
    # Some listed options trade 15 minutes beyond the stock close.
    ready = sip_sessions.completed_sessions(schedule, pd.Timestamp(ad._default_end()) - pd.Timedelta(minutes=15))
    if not ready:
        return pd.DataFrame()
    end = max(ready)
    end_quote = min(pd.Timestamp(ad._iso(end + pd.Timedelta(days=1, seconds=-1))), pd.Timestamp(ad._default_end()))
    api_symbol, raw = _underlying_bars(underlying, start, end_quote)
    if api_symbol not in raw or raw[api_symbol].empty:
        return pd.DataFrame()
    spot = raw[api_symbol]["Close"].copy()
    spot.index = spot.index.tz_convert(ad.NY).tz_localize(None).normalize()
    spot = spot.reindex(sorted(ready)).dropna()

    catalogs, parts = {}, []
    for month in pd.date_range(start.to_period("M").start_time, end, freq="MS"):
        trading = spot.loc[max(month, start): min(month + pd.offsets.MonthEnd(0), end)]
        if trading.empty:
            continue
        first, last = trading.index[[0, -1]]
        catalog_months = pd.date_range(month, last + pd.Timedelta(days=dte[1]), freq="MS")
        for exp_month in catalog_months:
            if exp_month not in catalogs:
                catalogs[exp_month] = contracts(api_symbol, exp_month, exp_month + pd.offsets.MonthEnd(0))
        ch = pd.concat([catalogs[m] for m in catalog_months], ignore_index=True).drop_duplicates("symbol")
        keep = ch["expiration"].between(first + pd.Timedelta(days=dte[0]), last + pd.Timedelta(days=dte[1]))
        if band is not None:
            keep &= ch["strike"].between(band[0] * trading.min(), band[1] * trading.max())
        ch = ch[keep]
        usable = ch["symbol"].str.fullmatch(OPTION_BAR_SYMBOL, na=False)
        excluded = int((~usable).sum())
        ch = ch.loc[usable]
        bars = option_bars(ch["symbol"].tolist(), first, last + pd.Timedelta(days=1, seconds=-1))
        features = daily_features(ch, bars, trading, dte, band)
        log(f"  {underlying} {month:%Y-%m}：候选合约 {len(ch)}，排除非兼容代码 {excluded}，日线 {len(bars)}，"
            f"派生 {len(features)}/{len(trading)} 个标的交易日")
        if not features.empty:
            parts.append(features)
    return pd.concat(parts).sort_index() if parts else pd.DataFrame()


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
