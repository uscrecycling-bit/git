"""大盘面板（仿幸运老师 Market Dashboard，12 格）：价格、涨跌、趋势、EWT、20/60/200DMA、排列、52 周距高/距低、YTD。

python scripts/market_dashboard.py → data/market_dashboard.csv、shared/大盘面板.md

数据来源（每格写明）：
  SPY QQQ IWM DIA ……… 仓库日线 data/kline（Alpaca，复权）
  MEME ETF ……………… Alpaca 日线
  比特币 ………………… Alpaca 加密货币日线 BTC/USD
  VIX ……………………… data/macro/vol_family.csv（只有收盘价）
  10 年美债 ……………… data/macro/dollar_rates.csv（FRED，只有收盘价；涨跌写 bp）
  日经 225、KOSPI、布伦特原油、MOVE …… 雅虎（仅作参考，按数据规则不进回测）
拿不到的格子留空，写“缺数据”，不补造。趋势规则与 scripts/trend_cards.py 相同。不构成投资建议。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant_lab import elliott as ew  # noqa: E402

# (显示名, 代码, 来源)
ASSETS = [
    ("SPY", "SPY", "kline"), ("QQQ", "QQQ", "kline"), ("IWM", "IWM", "kline"), ("DIA", "DIA", "kline"),
    ("NIKKEI 225", "^N225", "yahoo"), ("KOSPI", "^KS11", "yahoo"),
    ("VIX", "VIX", "vix"), ("MOVE INDEX", "^MOVE", "yahoo"), ("10Y TREASURY", "10Y", "ust10"),
    ("BRENT CRUDE", "BZ=F", "yahoo"), ("MEME ETF", "MEME", "alpaca"), ("BITCOIN", "BTC/USD", "crypto"),
]
SOURCE_NAME = {"kline": "Alpaca", "alpaca": "Alpaca", "crypto": "Alpaca", "vix": "CBOE", "ust10": "FRED", "yahoo": "雅虎（参考）"}
START = (pd.Timestamp.today() - pd.Timedelta(days=800)).strftime("%Y-%m-%d")


def _clean(d: pd.DataFrame) -> pd.DataFrame:
    d = d[~d.index.duplicated(keep="last")].sort_index()
    if "Close" not in d:
        return pd.DataFrame()
    for c in ("Open", "High", "Low"):
        if c not in d:
            d[c] = d["Close"]
    return d[["Open", "High", "Low", "Close"]].astype(float).dropna(subset=["Close"])


def from_kline(code: str) -> pd.DataFrame:
    p = ROOT / "data" / "kline" / f"{code}.csv"
    return _clean(pd.read_csv(p, index_col=0, parse_dates=True)) if p.exists() else pd.DataFrame()


def from_macro(file: str, col: str) -> pd.DataFrame:
    p = ROOT / "data" / "macro" / file
    if not p.exists():
        return pd.DataFrame()
    d = pd.read_csv(p, index_col=0, parse_dates=True)
    if col not in d:
        return pd.DataFrame()
    return _clean(pd.DataFrame({"Close": pd.to_numeric(d[col], errors="coerce")}))


def from_alpaca(code: str) -> pd.DataFrame:
    from quant_lab import alpaca_data as ad
    if not ad.has_keys():
        return pd.DataFrame()
    return _clean(ad.daily(code, START))


def from_crypto(code: str) -> pd.DataFrame:
    import requests
    from quant_lab import alpaca_data as ad
    headers = ad._headers() if ad.has_keys() else {}
    rows, token = [], None
    while True:
        params = {"symbols": code, "timeframe": "1Day", "start": START, "limit": 10000}
        if token:
            params["page_token"] = token
        r = requests.get("https://data.alpaca.markets/v1beta3/crypto/us/bars", params=params, headers=headers, timeout=30)
        r.raise_for_status()
        j = r.json()
        rows += j.get("bars", {}).get(code, [])
        token = j.get("next_page_token")
        if not token:
            break
    if not rows:
        return pd.DataFrame()
    d = pd.DataFrame(rows).rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close"})
    d.index = pd.to_datetime(d.pop("t"), utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    return _clean(d)


def from_yahoo(code: str) -> pd.DataFrame:
    import yfinance as yf
    d = yf.download(code, start=START, auto_adjust=False, progress=False)
    if d is None or d.empty:
        return pd.DataFrame()
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    d.index = pd.to_datetime(d.index).tz_localize(None)
    return _clean(d)


def load(code: str, src: str) -> pd.DataFrame:
    if src == "kline":
        return from_kline(code)
    if src == "vix":
        return from_macro("vol_family.csv", "VIX")
    if src == "ust10":
        return from_macro("dollar_rates.csv", "10年美债")
    if src == "alpaca":
        return from_alpaca(code)
    if src == "crypto":
        return from_crypto(code)
    return from_yahoo(code)


def ewt(d: pd.DataFrame) -> tuple[str, str]:
    x = d.iloc[-600:]
    if len(x) < 120:
        return "", ""
    try:
        piv = ew.zigzag(x, 3.0)
        a = ew.atr(x).to_numpy()
        now = ew.count_at(piv, len(x) - 1, x["High"].to_numpy(), x["Low"].to_numpy(), c=x["Close"].to_numpy(), a=a)
    except Exception:  # noqa: BLE001  只有收盘价或数据太短时数浪会失败，留空
        return "", ""
    if not now.get("label"):
        return "", ""
    return now["label"], "weak" if now["weak"] else ("provisional" if now.get("early") or now["provisional"] else "confirmed")


def card(name: str, code: str, src: str, d: pd.DataFrame) -> dict:
    row = {"名称": name, "代码": code, "来源": SOURCE_NAME[src]}
    if d.empty or len(d) < 21:
        return {**row, "状态": "缺数据"}
    c = d["Close"]
    last, prev = float(c.iloc[-1]), float(c.iloc[-2])
    ma = {n: (float(c.rolling(n).mean().iloc[-1]) if len(c) >= n else np.nan) for n in (20, 60, 200)}
    base = ma[200] if pd.notna(ma[200]) else ma[60]
    trend = "" if pd.isna(base) else ("Bullish Trend" if last > base else "Bearish Trend")
    stack = ""
    if all(pd.notna(ma[n]) for n in (20, 60, 200)):
        stack = "BullStack" if ma[20] > ma[60] > ma[200] else ("BearStack" if ma[20] < ma[60] < ma[200] else "")
    y = d[d.index.year == d.index[-1].year]
    prior = d[d.index.year < d.index[-1].year]
    ytd_base = float(prior["Close"].iloc[-1]) if len(prior) else float(y["Close"].iloc[0])
    w = d.tail(252)
    label, status = ewt(d)
    chg = (last - prev) * 100 if src == "ust10" else (last / prev - 1) * 100   # 美债收益率：bp
    return {**row, "状态": "正常", "日期": d.index[-1].date().isoformat(), "收盘": round(last, 2),
            "涨跌": round(chg, 2), "涨跌单位": "bp" if src == "ust10" else "%",
            "趋势": trend, "排列": stack, "EWT": label, "EWT状态": status,
            "DMA20": round(ma[20], 2), "DMA60": round(ma[60], 2) if pd.notna(ma[60]) else np.nan,
            "DMA200": round(ma[200], 2) if pd.notna(ma[200]) else np.nan,
            "距52周高%": round((last / float(w["High"].max()) - 1) * 100, 1),
            "距52周低%": round((last / float(w["Low"].min()) - 1) * 100, 1),
            "YTD%": round((last / ytd_base - 1) * 100, 1)}


def main() -> int:
    rows = []
    for name, code, src in ASSETS:
        try:
            d = load(code, src)
        except Exception as e:  # noqa: BLE001  单格失败不影响其他格子；错误只写类型，不写网址或钥匙
            print(f"{name} 读取失败：{type(e).__name__}")
            d = pd.DataFrame()
        rows.append(card(name, code, src, d))
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "data" / "market_dashboard.csv", index=False)
    ok = df[df["状态"] == "正常"]
    bull = int((ok["趋势"] == "Bullish Trend").sum())
    bear = int((ok["趋势"] == "Bearish Trend").sum())
    md = [f"# 大盘面板（{ok['日期'].max() if len(ok) else '—'}）", "",
          f"{len(df)} 格：{bull} Bullish、{bear} Bearish、{len(df) - len(ok)} 缺数据。趋势 = 收盘相对 200 日线；EWT 为规则化波浪（💭 观察）。", "",
          "| 资产 | 收盘 | 涨跌 | 趋势 | EWT | 20/60/200DMA | 距52周高 / 低 | YTD | 来源 |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        if r["状态"] != "正常":
            md.append(f"| {r['名称']} | 缺数据 | | | | | | | {r['来源']} |")
            continue
        dma = " / ".join("—" if pd.isna(r[f"DMA{n}"]) else f"{r[f'DMA{n}']:g}" for n in (20, 60, 200))
        md.append(f"| {r['名称']} | {r['收盘']:g} | {r['涨跌']:+.2f}{r['涨跌单位']} | {r['趋势']} {r['排列']} | {r['EWT']} {r['EWT状态']} | "
                  f"{dma} | {r['距52周高%']:+.1f}% / {r['距52周低%']:+.1f}% | {r['YTD%']:+.1f}% | {r['来源']} {r['日期']} |")
    md += ["", "雅虎数据只作参考，不进回测。不构成投资建议。", ""]
    (ROOT / "shared" / "大盘面板.md").write_text("\n".join(md), encoding="utf-8")
    print(f"大盘面板：{len(ok)}/{len(df)} 格有数据")
    return 0


if __name__ == "__main__":
    sys.exit(main())
