"""SQRC看盘价格图：只读 K 线，不改录制、方向分类或 /data 字段。

缺数据就留空，不补造 OHLC。演示模式用固定种子假 K 线，方便 --demo 看图。
"""
from __future__ import annotations

import csv
import hashlib
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")

INTERVALS = {
    "1m": {"tf": "1Min", "days": 5, "limit": 780, "step": 60},
    "5m": {"tf": "5Min", "days": 10, "limit": 780, "step": 300},
    "15m": {"tf": "15Min", "days": 20, "limit": 780, "step": 900},
    "1h": {"tf": "1Hour", "days": 90, "limit": 780, "step": 3600},
    "1D": {"tf": "1Day", "days": 420, "limit": 420, "step": 86400},
}
SMA_WINDOWS = (20, 50, 200)
CRYPTO_SYMBOLS = {"BTC": "BTC/USD", "ETH": "ETH/USD", "BTCUSD": "BTC/USD", "ETHUSD": "ETH/USD",
                  "BTCUSDT": "BTC/USD", "ETHUSDT": "ETH/USD"}
CHART_ASSETS = {
    "/chart/lightweight-charts.standalone.production.js": (
        "application/javascript; charset=utf-8",
        Path("scripts") / "vendor" / "lightweight-charts.standalone.production.js",
    ),
    "/chart/lightweight-charts.LICENSE": (
        "text/plain; charset=utf-8",
        Path("scripts") / "vendor" / "lightweight-charts.LICENSE",
    ),
    "/chart/live_window_chart.js": (
        "application/javascript; charset=utf-8",
        Path("scripts") / "live_window_chart.js",
    ),
    "/chart/live_window_chart.css": (
        "text/css; charset=utf-8",
        Path("scripts") / "live_window_chart.css",
    ),
}

_cache_lock = threading.Lock()
_cache: dict[tuple, tuple[float, dict]] = {}
CACHE_TTL = 20.0
LAST_TTL = 2.0


def normalize_interval(raw) -> str:
    t = str(raw or "5m").strip()
    alias = {"1min": "1m", "5min": "5m", "15min": "15m", "60m": "1h", "1hour": "1h", "1d": "1D", "d": "1D", "day": "1D"}
    t = alias.get(t.lower(), t)
    return t if t in INTERVALS else ""


def sma_points(bars: list[dict], window: int) -> list[dict]:
    out, closes = [], []
    for bar in bars:
        closes.append(float(bar["close"]))
        if len(closes) >= window:
            out.append({"time": bar["time"], "value": round(sum(closes[-window:]) / window, 4)})
    return out


def attach_smas(payload: dict) -> dict:
    bars = payload.get("bars") or []
    payload["sma"] = {f"sma{n}": sma_points(bars, n) for n in SMA_WINDOWS}
    return payload


def _bar(time_key, o, h, l, c, v) -> dict | None:
    try:
        o, h, l, c = float(o), float(h), float(l), float(c)
        v = float(v or 0)
    except (TypeError, ValueError):
        return None
    if min(o, h, l, c) <= 0 or h < max(o, c) or l > min(o, c) or h < l:
        return None
    return {"time": time_key, "open": round(o, 4), "high": round(h, 4), "low": round(l, 4),
            "close": round(c, 4), "volume": round(v, 2)}


def read_local_daily(root: Path, ticker: str, limit: int = 420) -> list[dict]:
    t = str(ticker or "").strip().upper()
    if not t:
        return []
    path = Path(root) / "data" / "kline" / f"{t}.csv"
    if not path.is_file():
        path = Path(root) / "data" / "kline_long" / f"{t}.csv"
    if not path.is_file():
        return []
    rows = []
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            rd = csv.DictReader(f)
            fields = {str(c or "").strip().lower(): c for c in (rd.fieldnames or [])}
            dcol = fields.get("日期") or fields.get("date")
            ocol, hcol = fields.get("open"), fields.get("high")
            lcol, ccol = fields.get("low"), fields.get("close") or fields.get("收盘") or fields.get("收盘价")
            vcol = fields.get("volume")
            if not (dcol and ocol and hcol and lcol and ccol):
                return []
            for rec in rd:
                day = str(rec.get(dcol) or "")[:10]
                if len(day) != 10:
                    continue
                bar = _bar(day, rec.get(ocol), rec.get(hcol), rec.get(lcol), rec.get(ccol), rec.get(vcol) if vcol else 0)
                if bar:
                    rows.append(bar)
    except Exception:  # noqa: BLE001
        return []
    rows.sort(key=lambda b: b["time"])
    return rows[-limit:]


def _scale_bars(bars: list[dict], mult: float) -> list[dict]:
    if not bars or abs(mult - 1.0) < 1e-12:
        return bars
    out = []
    for b in bars:
        out.append({
            "time": b["time"],
            "open": round(b["open"] * mult, 4),
            "high": round(b["high"] * mult, 4),
            "low": round(b["low"] * mult, 4),
            "close": round(b["close"] * mult, 4),
            "volume": b["volume"],
        })
    return out


def demo_bars(symbol: str, interval: str, spot: float, n: int | None = None) -> list[dict]:
    spec = INTERVALS[interval]
    n = int(n or min(spec["limit"], 240 if interval != "1D" else 260))
    seed = int(hashlib.sha256(f"{symbol}:{interval}".encode()).hexdigest()[:8], 16)
    px = float(spot or 100.0)
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    bars = []
    for i in range(n, 0, -1):
        seed = (1103515245 * seed + 12345) & 0x7FFFFFFF
        drift = ((seed % 2001) - 1000) / 100000.0
        o = px
        c = max(0.5, px * (1.0 + drift))
        wick = abs(c - o) + px * (0.0008 + (seed % 17) / 20000.0)
        h, l = max(o, c) + wick * 0.45, min(o, c) - wick * 0.45
        vol = 8000 + (seed % 50000)
        if interval == "1D":
            day = (now - timedelta(days=i)).date().isoformat()
            tkey = day
        else:
            ts = now - timedelta(seconds=spec["step"] * i)
            tkey = int(ts.timestamp())
        bar = _bar(tkey, o, h, l, c, vol)
        if bar:
            bars.append(bar)
        px = c
    if bars:
        last = bars[-1]
        scale = float(spot or last["close"]) / last["close"]
        bars = _scale_bars(bars, scale)
    return bars


def _frame_bars(df, interval: str) -> list[dict]:
    if df is None or getattr(df, "empty", True):
        return []
    out = []
    for idx, row in df.iterrows():
        try:
            if interval == "1D":
                tkey = str(getattr(idx, "date", lambda: idx)()).split(" ")[0][:10]
                if hasattr(idx, "tz_convert"):
                    tkey = str(idx.tz_convert("America/New_York").date())
                elif hasattr(idx, "date"):
                    tkey = str(idx.date())
            else:
                ts = idx.to_pydatetime() if hasattr(idx, "to_pydatetime") else idx
                if getattr(ts, "tzinfo", None) is None:
                    ts = ts.replace(tzinfo=timezone.utc)
                tkey = int(ts.timestamp())
        except Exception:  # noqa: BLE001
            continue
        bar = _bar(tkey, row.get("Open"), row.get("High"), row.get("Low"), row.get("Close"), row.get("Volume"))
        if bar:
            out.append(bar)
    out.sort(key=lambda b: b["time"])
    return out


def crypto_pair(symbol: str) -> str:
    return CRYPTO_SYMBOLS.get(str(symbol or "").strip().upper(), "")


def fetch_alpaca_crypto_bars(symbol: str, interval: str) -> list[dict]:
    """Alpaca crypto bars. Public market data; missing rows stay empty."""
    import requests

    pair = crypto_pair(symbol)
    if not pair:
        return []
    spec = INTERVALS[interval]
    start = datetime.now(timezone.utc) - timedelta(days=spec["days"])
    rows, token = [], None
    while True:
        params = {"symbols": pair, "timeframe": spec["tf"], "start": start.strftime("%Y-%m-%dT%H:%M:%SZ"), "limit": 10000}
        if token:
            params["page_token"] = token
        r = requests.get("https://data.alpaca.markets/v1beta3/crypto/us/bars", params=params, timeout=30)
        r.raise_for_status()
        js = r.json()
        rows.extend((js.get("bars") or {}).get(pair) or [])
        token = js.get("next_page_token")
        if not token:
            break
    if not rows:
        return []
    import pandas as pd
    d = pd.DataFrame(rows).rename(columns={"t": "time", "o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"})
    d.index = pd.to_datetime(d.pop("time"), utc=True)
    return _frame_bars(d[["Open", "High", "Low", "Close", "Volume"]].astype(float), interval)[-spec["limit"]:]


def fetch_alpaca_bars(symbol: str, interval: str) -> list[dict]:
    from quant_lab import alpaca_data as ad

    if not ad.has_keys():
        return []
    spec = INTERVALS[interval]
    start = datetime.now(timezone.utc) - timedelta(days=spec["days"])
    got = ad.bars(symbol, start, timeframe=spec["tf"], adjustment="raw")
    return _frame_bars(got.get(symbol), interval)[-spec["limit"]:]


def proxy_of(symbol: str) -> tuple[str, float]:
    try:
        from quant_lab.live_monitor import INDEX_PROXY
        if symbol in INDEX_PROXY:
            proxy, rough = INDEX_PROXY[symbol]
            return proxy, float(rough)
    except Exception:  # noqa: BLE001
        pass
    return symbol, 1.0


def _cache_get(key, ttl):
    now = time.time()
    with _cache_lock:
        hit = _cache.get(key)
        if hit and now - hit[0] < ttl:
            return dict(hit[1])
    return None


def _cache_put(key, payload):
    with _cache_lock:
        if len(_cache) > 128:
            _cache.clear()
        _cache[key] = (time.time(), dict(payload))


def bars_payload(root: Path, symbol: str, interval: str, *, demo: bool = False,
                 spot: float | None = None, ratio: float | None = None,
                 day: str = "", last_only: bool = False) -> dict:
    interval = normalize_interval(interval)
    symbol = str(symbol or "").strip().upper()
    if not interval:
        return {"error": "bad interval", "bars": []}
    if not symbol or not all(ch.isalnum() or ch in ".-" for ch in symbol) or len(symbol) > 10:
        return {"error": "bad symbol", "bars": []}
    key = (str(root), symbol, interval, bool(demo), day or "", bool(last_only), round(float(spot or 0), 4), round(float(ratio or 0), 4))
    cached = _cache_get(key, LAST_TTL if last_only else CACHE_TTL)
    if cached:
        return cached

    proxy, rough = proxy_of(symbol)
    mult = float(ratio) if ratio else (rough if proxy != symbol else 1.0)
    source, bars, note = "", [], ""

    crypto = bool(crypto_pair(symbol))
    if demo:
        demo_spot = float(spot or (65000.0 if symbol.startswith("BTC") else 3500.0 if symbol.startswith("ETH") else 100.0))
        bars = demo_bars(symbol, interval, demo_spot * (mult if proxy != symbol and not spot else 1.0))
        source = "demo"
    elif crypto:
        try:
            bars = fetch_alpaca_crypto_bars(symbol, interval)
            if bars:
                source = "alpaca_crypto"
        except Exception:  # noqa: BLE001
            bars = []
    else:
        try:
            bars = fetch_alpaca_bars(proxy, interval)
            if bars:
                source = "alpaca"
                if proxy != symbol:
                    bars = _scale_bars(bars, mult)
                    note = f"{symbol} 用 {proxy} × {mult:g} 换算"
        except Exception:  # noqa: BLE001
            bars = []
        if not bars and interval == "1D":
            local = read_local_daily(root, proxy)
            if local:
                bars = _scale_bars(local, mult if proxy != symbol else 1.0)
                source = "kline"
                if proxy != symbol:
                    note = f"{symbol} 用 {proxy} × {mult:g} 换算"
        if day and interval == "1D" and bars:
            bars = [b for b in bars if str(b["time"]) <= day]
        if day and interval != "1D" and bars:
            bars = [b for b in bars if _bar_day(b, interval) <= day]

    payload = {
        "symbol": symbol, "interval": interval, "bars": bars, "source": source or None,
        "note": note, "day": day or None, "proxy": proxy if proxy != symbol else None,
        "empty": not bars,
    }
    if not bars:
        payload["error"] = payload.get("error") or "no bars"
    attach_smas(payload)
    if last_only and payload["bars"]:
        payload["bars"] = payload["bars"][-3:]
        payload["sma"] = {k: (v[-3:] if v else []) for k, v in (payload.get("sma") or {}).items()}
    _cache_put(key, payload)
    return payload


def _bar_day(bar: dict, interval: str) -> str:
    t = bar.get("time")
    if interval == "1D":
        return str(t)[:10]
    try:
        return datetime.fromtimestamp(int(t), timezone.utc).astimezone(NY).strftime("%Y-%m-%d")
    except Exception:  # noqa: BLE001
        return ""


def asset_bytes(root: Path, url_path: str) -> tuple[str, bytes] | None:
    spec = CHART_ASSETS.get(url_path)
    if not spec:
        return None
    kind, rel = spec
    path = Path(root) / rel
    if not path.is_file():
        return None
    return kind, path.read_bytes()


def page_version_bytes(root: Path) -> bytes:
    h = hashlib.sha256()
    for rel in (
        Path("scripts") / "live_window.html",
        Path("scripts") / "live_window_chart.js",
        Path("scripts") / "live_window_chart.css",
        Path("scripts") / "vendor" / "lightweight-charts.standalone.production.js",
    ):
        path = Path(root) / rel
        try:
            h.update(path.read_bytes())
        except OSError:
            h.update(b"")
    return h.hexdigest()[:12].encode()
