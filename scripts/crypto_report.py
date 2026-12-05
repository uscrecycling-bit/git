"""BTC / ETH 日 K（Alpaca 加密货币行情，免费无需授权）+ 技术指标 + 加密恐惧贪婪（alternative.me 公开接口）。
输出 data/crypto/<代码>.csv（最近 400 天）与 shared/加密货币.md。只作观察，不构成投资建议。"""
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/crypto"


def bars(sym, days=800):
    start = (pd.Timestamp.utcnow() - pd.Timedelta(days=days)).strftime("%Y-%m-%dT00:00:00Z")
    rows, token = [], None
    while True:
        p = {"symbols": sym, "timeframe": "1Day", "start": start, "limit": 10000}
        if token:
            p["page_token"] = token
        r = requests.get("https://data.alpaca.markets/v1beta3/crypto/us/bars", params=p, timeout=30)
        r.raise_for_status()
        j = r.json()
        rows += j.get("bars", {}).get(sym, [])
        token = j.get("next_page_token")
        if not token:
            break
    d = pd.DataFrame(rows)
    d.index = pd.to_datetime(d["t"]).dt.tz_convert(None).dt.normalize()
    return d.rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"})[
        ["Open", "High", "Low", "Close", "Volume"]]


def indicators(d):
    c = d["Close"]
    for n in (20, 50, 200):
        d[f"MA{n}"] = c.rolling(n).mean()
    x = c.diff()
    d["RSI"] = 100 - 100 / (1 + x.clip(lower=0).ewm(alpha=1 / 14).mean() / (-x.clip(upper=0)).ewm(alpha=1 / 14).mean())
    d["V20"] = d["Volume"].rolling(20).mean()
    return d


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["# 加密货币（BTC / ETH）", "", "只作观察，不计票，不构成投资建议。日线按 UTC 切日。", ""]
    try:
        fg = requests.get("https://api.alternative.me/fng/?limit=31", timeout=20).json()["data"]
        lines += [f"**加密恐惧贪婪（alternative.me）**：今天 {fg[0]['value']}（{fg[0]['value_classification']}），"
                  f"7 天前 {fg[7]['value']}，30 天前 {fg[30]['value']}", ""]
    except Exception as e:  # noqa: BLE001
        lines += [f"加密恐惧贪婪获取失败：{type(e).__name__}", ""]
    for sym in ("BTC/USD", "ETH/USD"):
        d = indicators(bars(sym))
        tk = sym.split("/")[0]
        d.tail(400).round(2).to_csv(OUT / f"{tk}.csv", index_label="日期")
        r, c = d.iloc[-1], d["Close"]
        y = d.tail(365)
        lines += [f"## {tk}（{d.index[-1].date()}）", "",
                  f"- 收盘 {r['Close']:,.0f}；1 日 {c.pct_change().iloc[-1]:+.1%}，7 日 {c.iloc[-1] / c.iloc[-8] - 1:+.1%}，"
                  f"30 日 {c.iloc[-1] / c.iloc[-31] - 1:+.1%}",
                  f"- 均线 20/50/200：{r['MA20']:,.0f} / {r['MA50']:,.0f} / {r['MA200']:,.0f}；RSI {r['RSI']:.0f}；"
                  f"量 / 20 日均量 {r['Volume'] / r['V20']:.2f}",
                  f"- 一年高 {y['High'].max():,.0f}（{y['High'].idxmax().date()}），一年低 {y['Low'].min():,.0f}（{y['Low'].idxmin().date()}）",
                  f"- 近 60 天高 / 低：{d['High'].tail(60).max():,.0f} / {d['Low'].tail(60).min():,.0f}", "",
                  "| 日期 | 开 | 高 | 低 | 收 | 量 |", "|---|---|---|---|---|---|"]
        lines += [f"| {i.date()} | {a.Open:,.0f} | {a.High:,.0f} | {a.Low:,.0f} | {a.Close:,.0f} | {a.Volume:,.0f} |"
                  for i, a in d.tail(20).iterrows()]
        lines.append("")
    (ROOT / "shared/加密货币.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
