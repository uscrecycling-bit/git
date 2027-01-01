"""Alpaca 市场数据接入（全市场合并行情 SIP，2016 年起）。

钥匙只从环境变量读取（GitHub Secrets 注入），不写进代码：
  APCA_API_KEY_ID / APCA_API_SECRET_KEY
免费档：历史 SIP 只挡最近 15 分钟，所以默认把 end 设成 16 分钟前；
Algo Trader Plus（$99）：设 APCA_REALTIME=1 取消这个限制。
没有钥匙时 has_keys() 为 False，调用方应退回雅虎。

原始逐笔数据只供个人研究使用，不要提交到公开仓库。
"""
from __future__ import annotations

import os
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

BASE = "https://data.alpaca.markets/v2/stocks"
NY = "America/New_York"
OFF_EXCHANGE = "D"  # FINRA ADF / TRF：场外成交（含暗池）
# 不代表正常成交价的条件码（盘前盘后、平均价、衍生定价、修正等），算资金流时剔除；零股（I）保留
SKIP_CONDITIONS = {"T", "U", "W", "4", "7", "9", "B", "C", "G", "H", "M", "N", "P", "Q", "R", "V", "Z"}


def has_keys() -> bool:
    return bool(os.getenv("APCA_API_KEY_ID") and os.getenv("APCA_API_SECRET_KEY"))


def _headers() -> dict:
    return {"APCA-API-KEY-ID": os.environ["APCA_API_KEY_ID"], "APCA-API-SECRET-KEY": os.environ["APCA_API_SECRET_KEY"]}


def _iso(t, *, micros: bool = False) -> str:
    ts = pd.Timestamp(t)
    if ts.tzinfo is None:
        ts = ts.tz_localize(NY)
    fmt = "%Y-%m-%dT%H:%M:%S.%fZ" if micros else "%Y-%m-%dT%H:%M:%SZ"
    return ts.tz_convert("UTC").strftime(fmt)


def _default_end():
    if os.getenv("APCA_REALTIME") == "1":
        return datetime.now(timezone.utc)
    return datetime.now(timezone.utc) - timedelta(minutes=16)


_LAST = [0.0]
MIN_INTERVAL = float(os.getenv("APCA_MIN_INTERVAL", "0.34"))  # 免费档默认 ≤180 次/分钟，留余量


def _request_kind() -> str:
    try:
        from quant_lab.alpaca_rate_budget import current_kind
        kind = current_kind()
        if kind:
            return kind
    except Exception:
        pass
    return os.environ.get("APCA_REQUEST_KIND", "live").strip() or "live"


def _get(url: str, params: dict, session=None) -> dict | list[dict]:
    import requests

    from quant_lab.alpaca_rate_budget import acquire, note_http_status

    s = session or requests
    conn_fail = 0
    r = None
    for attempt in range(8):
        acquire(_request_kind())
        if session is None:
            wait = _LAST[0] + MIN_INTERVAL - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            _LAST[0] = time.monotonic()
        try:
            r = s.get(url, params=params, headers=_headers(), timeout=60)
        except requests.exceptions.ConnectionError:
            # 只读 GET：连接被掐或短暂断网时退避重试，避免一轮失败留下永久缺口
            conn_fail += 1
            if conn_fail > 3:
                closer = getattr(s, "close", None)
                if callable(closer) and s is not requests:
                    try:
                        closer()
                    except Exception:
                        pass
                raise
            time.sleep(min(4.0, 0.25 * (2 ** (conn_fail - 1))))
            continue
        if r.status_code == 429:
            note_http_status(429, "HTTP 429")
            time.sleep(min(60, 5 * 2 ** attempt))
            continue
        if r.status_code in {401, 403, 409, 422}:
            body = ""
            try:
                body = r.text[:300]
            except Exception:
                body = ""
            try:
                from quant_lab.alpaca_tier import note_http
                note_http(r.status_code, body)
            except Exception:
                pass
            if r.status_code == 409:
                note_http_status(409, "HTTP 409")
        if r.status_code >= 500:  # 服务器临时错误：退避重试
            time.sleep(min(60, 5 * 2 ** attempt))
            continue
        r.raise_for_status()
        return r.json()
    if r is None:
        raise requests.exceptions.ConnectionError("Alpaca GET failed without a response")
    r.raise_for_status()
    return {}


_CAL_CACHE: dict[tuple[str, str], tuple[float, list]] = {}
_CAL_TTL_S = 6 * 3600


def market_calendar(start: str, end: str) -> list[dict]:
    """Trading dates and regular open/close times, including shortened sessions."""
    from requests import HTTPError

    key = (str(start), str(end))
    hit = _CAL_CACHE.get(key)
    if hit and time.time() - hit[0] < _CAL_TTL_S:
        return hit[1]
    params = {"start": start, "end": end}
    try:
        rows = _get("https://paper-api.alpaca.markets/v2/calendar", params)
    except HTTPError as exc:
        if exc.response is None or exc.response.status_code not in (401, 403):
            raise
        rows = _get("https://api.alpaca.markets/v2/calendar", params)
    _CAL_CACHE[key] = (time.time(), rows)
    return rows


def _paged(url: str, params: dict, key: str, session=None):
    params = {k: v for k, v in params.items() if v is not None}
    while True:
        js = _get(url, params, session)
        yield js.get(key) or ([] if key != "bars" else {})
        tok = js.get("next_page_token")
        if not tok:
            break
        params["page_token"] = tok


def bars(symbols, start, end=None, timeframe: str = "1Day", adjustment: str = "all", session=None) -> dict[str, pd.DataFrame]:
    """K 线。timeframe: 1Min/5Min/15Min/1Hour/1Day。返回 {代码: DataFrame[Open,High,Low,Close,Volume,VWAP,Trades]}，纽约时间索引。"""
    if isinstance(symbols, str):
        symbols = [symbols]
    out: dict[str, list] = {s: [] for s in symbols}
    for i in range(0, len(symbols), 100):
        chunk = symbols[i:i + 100]
        feed = "sip"
        use_end = end or _default_end()
        try:
            from quant_lab.alpaca_tier import is_free, sip_history_end, stock_feed
            if is_free():
                feed = stock_feed()
                if feed == "sip":
                    use_end = sip_history_end(use_end)
        except Exception:
            pass
        params = {"symbols": ",".join(chunk), "timeframe": timeframe, "start": _iso(start), "end": _iso(use_end),
                  "limit": 10000, "adjustment": adjustment, "feed": feed}
        for page in _paged(f"{BASE}/bars", params, "bars", session):
            for sym, rows in page.items():
                out.setdefault(sym, []).extend(rows)
    res = {}
    for sym, rows in out.items():
        if not rows:
            continue
        d = pd.DataFrame(rows).rename(columns={"t": "time", "o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume", "vw": "VWAP", "n": "Trades"})
        d.index = pd.to_datetime(d.pop("time"), utc=True).dt.tz_convert(NY)
        res[sym] = d[["Open", "High", "Low", "Close", "Volume", "VWAP", "Trades"]].astype(float)
    return res


def daily(symbol: str, start: str) -> pd.DataFrame:
    d = bars(symbol, start, timeframe="1Day").get(symbol, pd.DataFrame())
    if not d.empty:
        d.index = d.index.tz_localize(None).normalize()
    return d


def hourly(symbol: str, days: int = 60) -> pd.DataFrame:
    """常规交易时段的 60 分钟线（与雅虎 interval=60m 的口径一致：9:30 起算）。"""
    start = pd.Timestamp.now(tz=NY) - pd.Timedelta(days=days)
    m = bars(symbol, start, timeframe="1Min").get(symbol, pd.DataFrame())
    if m.empty:
        return m
    m = m.between_time("09:30", "15:59")
    pv = (m["VWAP"].fillna(m["Close"]) * m["Volume"])
    g = m.groupby(m.index.date)
    parts = []
    for _, day in g:
        o = day.index[0].normalize() + pd.Timedelta(hours=9, minutes=30)
        r = day.resample("60min", origin=o)
        h = pd.DataFrame({"Open": r["Open"].first(), "High": r["High"].max(), "Low": r["Low"].min(),
                          "Close": r["Close"].last(), "Volume": r["Volume"].sum()})
        h["VWAP"] = pv.loc[day.index].resample("60min", origin=o).sum() / h["Volume"].replace(0, np.nan)
        parts.append(h.dropna(subset=["Close"]))
    return pd.concat(parts) if parts else pd.DataFrame()


def trades(symbol: str, start, end=None, session=None) -> pd.DataFrame:
    """逐笔成交：time, price, size, exchange, conditions。"""
    params = {"start": _iso(start), "end": _iso(end or _default_end()), "limit": 10000, "feed": "sip"}
    rows = []
    for page in _paged(f"{BASE}/{symbol}/trades", params, "trades", session):
        rows.extend(page)
    if not rows:
        return pd.DataFrame(columns=["price", "size", "exchange", "conditions"])
    d = pd.DataFrame(rows).rename(columns={"p": "price", "s": "size", "x": "exchange", "c": "conditions"})
    # 整秒成交没有小数位（…:00Z），与带小数的混在一起时必须按 ISO8601 逐个解析，否则整只股票整天报 ValueError
    d.index = pd.to_datetime(d.pop("t"), utc=True, format="ISO8601").dt.tz_convert(NY)
    d["conditions"] = d.get("conditions", pd.Series([[]] * len(d), index=d.index)).apply(lambda c: c or [])
    return d[["price", "size", "exchange", "conditions"]]


def classify(tr: pd.DataFrame, *, bounds=None) -> pd.DataFrame:
    """按常规交易时段保留成交额，并只对可分类成交使用 tick rule。

    特殊条件码仍计入成交额，但方向记为 0；收盘时点成交（收盘竞价）也
    单独标记且不作方向推断。这样成交额可与官方成交额核对，资金方向不
    会把无法可靠分类的成交硬塞进买卖方向。
    """
    t = tr.copy()
    if len(t):
        if bounds is None:
            t = t.between_time("09:30", "16:00")
        else:
            t = t.loc[(t.index >= bounds[0]) & (t.index <= bounds[1])]
    bad = t["conditions"].apply(lambda c: bool(SKIP_CONDITIONS.intersection(c)))
    closing = pd.Series(False, index=t.index)
    if bounds is not None:
        closing = pd.Series(t.index == pd.Timestamp(bounds[1]), index=t.index)
    eligible = t.loc[~bad & ~closing]
    dp = eligible["price"].diff()
    sign = np.sign(dp).replace(0, np.nan).ffill().fillna(0).astype(int)
    t["side"] = 0
    # 同一时间戳常有多笔成交，按时间标签赋值会报 duplicate labels；改为按位置写入
    t.loc[(~bad & ~closing).to_numpy(), "side"] = sign.to_numpy()
    t["direction_eligible"] = ~bad & ~closing
    t["closing_auction"] = closing
    t["dollars"] = t["price"] * t["size"]
    t["off_exchange"] = t["exchange"].eq(OFF_EXCHANGE)
    return t


def excluded_condition_turnover(t: pd.DataFrame) -> dict[str, float]:
    """成交额按被方向过滤的条件码拆分；同笔多条件会分别计入对应码。"""
    totals = {}
    for code in sorted(SKIP_CONDITIONS):
        mask = t["conditions"].apply(lambda values: code in values)
        totals[code] = float(t.loc[mask, "price"].mul(t.loc[mask, "size"]).sum())
    return totals


def flow_summary(t: pd.DataFrame, big_dollars: float = 200_000, block_shares: int = 10_000) -> dict:
    """单日主力资金摘要。大单 = 单笔金额 ≥ big_dollars；大宗 = 单笔 ≥ block_shares 股。
    场外成交方向不可靠（价格常是中间价），所以场外大宗只统计金额和成交均价，不计入净流入。"""
    if t.empty:
        return {}
    eligible = t[t["direction_eligible"]] if "direction_eligible" in t else t
    on = eligible[~eligible["off_exchange"]]
    big = on[on["dollars"] >= big_dollars]
    off = t[t["off_exchange"]]
    blocks = off[off["size"] >= block_shares]
    tot = t["dollars"].sum()
    return {
        "成交额": tot,
        "收盘竞价额": float(t.loc[t.get("closing_auction", False), "dollars"].sum()) if "closing_auction" in t else 0.0,
        "主动净流入": float((on["side"] * on["dollars"]).sum()),
        "大单净流入": float((big["side"] * big["dollars"]).sum()),
        "大单笔数": int(len(big)),
        "场外占比": float(off["dollars"].sum() / tot) if tot else np.nan,
        "场外大宗额": float(blocks["dollars"].sum()),
        "场外大宗均价": float((blocks["price"] * blocks["size"]).sum() / blocks["size"].sum()) if len(blocks) else np.nan,
        "VWAP": float((t["price"] * t["size"]).sum() / t["size"].sum()),
    }


def big_print_levels(t: pd.DataFrame, min_dollars: float = 1_000_000, top: int = 8) -> pd.DataFrame:
    """大额成交（含场外大宗）集中的价位，用于画在技术图上。"""
    b = t[t["dollars"] >= min_dollars]
    if b.empty:
        return pd.DataFrame(columns=["price", "dollars", "count", "off_share"])
    step = max(0.01, round(float(b["price"].median()) * 0.001, 2))
    lvl = (b["price"] / step).round() * step
    g = b.groupby(lvl).agg(dollars=("dollars", "sum"), count=("size", "size"), off=("off_exchange", "mean"))
    g = g.sort_values("dollars", ascending=False).head(top)
    return g.rename(columns={"off": "off_share"}).rename_axis("price").reset_index()


NEWS_URL = "https://data.alpaca.markets/v1beta1/news"


def news(start, end, symbols: list[str] | None = None, session=None):
    """Benzinga 新闻（经 Alpaca，2015 起）。逐页产出 [{id, created_at, headline, summary, symbols, ...}]。
    新闻原文受许可限制：只在内存里用，不要写进仓库。"""
    params = {"start": _iso(start), "end": _iso(end), "limit": 50, "sort": "asc", "include_content": "false"}
    if symbols:
        params["symbols"] = ",".join(symbols)
    yield from _paged(NEWS_URL, params, "news", session)


ALPACA_START = pd.Timestamp("2016-01-04")  # Alpaca SIP 日线最早可用日


def daily_panel(tickers: list[str], start: str, end=None) -> dict[str, pd.DataFrame]:
    """批量日线宽表（列名沿用雅虎格式 BRK-B）。
    Close/Open/High/Low  复权价（拆股+分红，adjustment=all）
    RawClose             只做拆股调整的价格（算股息率、价格过滤、成交额用）
    Volume               拆股调整后的成交量
    Dividends            每股分红：由"全复权 / 拆股复权"比例在除息日的跳变反推
    """
    to_alp = {t: t.replace("-", ".") for t in tickers}
    back = {v: k for k, v in to_alp.items()}
    s = max(pd.Timestamp(start), ALPACA_START)

    def wide(adj):
        b = bars(list(to_alp.values()), s, end, timeframe="1Day", adjustment=adj)
        out = {}
        for k in ("Open", "High", "Low", "Close", "Volume"):
            cols = {back.get(sym, sym): d[k] for sym, d in b.items()}
            w = pd.DataFrame(cols)
            w.index = pd.DatetimeIndex(w.index).tz_localize(None).normalize()
            out[k] = w.sort_index()
        return out

    a, sp = wide("all"), wide("split")
    sp = {k: v.reindex_like(a["Close"]) for k, v in sp.items()}
    f = a["Close"] / sp["Close"]                      # 分红调整因子，除息日前一天变小
    jump = (1 - f.shift(1) / f).clip(lower=0)         # 除息日：D / P_{t-1}
    div = (jump * sp["Close"].shift(1)).where(jump > 1e-4, 0.0).fillna(0.0)
    return {"Open": a["Open"], "High": a["High"], "Low": a["Low"], "Close": a["Close"],
            "RawClose": sp["Close"], "Volume": sp["Volume"], "Dividends": div}


def assets(min_price_hint: bool = True, status: str = "active") -> pd.DataFrame:
    """美股普通股清单（Alpaca 交易 API 的 assets，先试实盘地址再试模拟盘）。
    status="active"：现在仍在交易的 → 单用它做股票池有幸存者偏差。
    status="inactive"：已退市 / 停牌的（不要求 tradable、不限交易所），用来补退市股、减少幸存者偏差。"""
    import requests

    for base in ("https://api.alpaca.markets", "https://paper-api.alpaca.markets"):
        r = requests.get(f"{base}/v2/assets", params={"status": status, "asset_class": "us_equity"},
                         headers=_headers(), timeout=60)
        if r.status_code == 200:
            d = pd.DataFrame(r.json())
            break
    else:
        raise RuntimeError(f"取不到 assets：{r.status_code} {r.text[:120]}")
    if status == "active":
        d = d[d["tradable"] & d["exchange"].isin(["NYSE", "NASDAQ", "AMEX", "ARCA", "BATS"])]
    else:
        d = d[d["exchange"].isin(["NYSE", "NASDAQ", "AMEX", "ARCA", "BATS"])]
    name = d["name"].fillna("").str.upper()
    etf_like = name.str.contains(r"\bETF\b|\bETN\b|\bFUND\b|\bTRUST\b|PROSHARES|ISHARES|DIREXION|SPDR|INVESCO QQQ|WARRANT|\bUNITS?\b|RIGHTS?\b|PREFERRED|DEPOSITARY SHARES REPRESENTING", regex=True)
    sym_ok = ~d["symbol"].str.contains(r"[^A-Z.]", regex=True)
    return d[~etf_like & sym_ok][["symbol", "name", "exchange"]].reset_index(drop=True)

