"""自建热度榜（仿 W3Data Most Popular Stocks）。

用法：python scripts/popular_stocks.py [前 N 名，默认 25]
输出：reports/popular/YYYY-MM-DD.csv（每天一份，攒起来以后做检验）和 reports/popular/最新.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import popular as pp  # noqa: E402


def main(top: int = 25):
    import yfinance as yf

    soc = pp.apewisdom(pages=2)
    if soc.empty:
        print("取不到社交热度数据")
        return
    # 只保留能在雅虎取到日线的美股代码
    soc = soc.sort_values("rank").drop_duplicates("ticker").head(top * 2)
    tks = soc["ticker"].tolist()
    px = yf.download(tks, period="2y", auto_adjust=True, progress=False, group_by="ticker")
    rows = []
    closes = {}
    for _, s in soc.iterrows():
        tk = s["ticker"]
        try:
            d = px[tk].dropna()
        except Exception:  # noqa: BLE001
            continue
        if len(d) < 30:
            continue
        c = d["Close"]
        closes[tk] = float(c.iloc[-1])
        ytd = c[c.index.year == c.index[-1].year]
        prev_year_end = c[c.index.year < c.index[-1].year]
        base = prev_year_end.iloc[-1] if len(prev_year_end) else ytd.iloc[0]
        rows.append({
            "热度排名": int(s["rank"]), "代码": tk, "名称": s.get("name", ""),
            "提及次数": s.get("mentions"), "24h前提及": s.get("mentions_24h_ago"),
            "24h前排名": s.get("rank_24h_ago"),
            "收盘": closes[tk], "涨跌幅": c.iloc[-1] / c.iloc[-2] - 1, "年内涨幅": c.iloc[-1] / base - 1,
            "数据日期": c.index[-1].date(), "恐惧贪婪": pp.fear_greed(d),
        })
        if len(rows) >= top:
            break
    t = pd.DataFrame(rows).set_index("代码")
    t["情绪"] = t["恐惧贪婪"].map(pp.fg_label)
    t["热度变化"] = t["24h前排名"] - t["热度排名"]

    fh = pp.finra_history(days=21)
    dp = pp.darkpool_signal(fh[fh["Symbol"].isin(t.index)] if not fh.empty else fh, pd.Series(closes))
    t = t.join(dp[["暗池日期", "场外卖空占比", "偏离z", "暗池方向", "暗池买盘$"]] if len(dp) else pd.DataFrame(index=t.index))

    ivs = {}
    for tk in t.index:
        try:
            ivs[tk] = pp.atm_iv(tk, closes[tk])
        except Exception:  # noqa: BLE001
            ivs[tk] = np.nan
    t["期权IV"] = pd.Series(ivs)

    out = ROOT / "reports" / "popular"
    out.mkdir(parents=True, exist_ok=True)
    day = pd.Timestamp.today().strftime("%Y-%m-%d")
    t.to_csv(out / f"{day}.csv", encoding="utf-8-sig")

    def f(x, fmt):
        return "—" if pd.isna(x) else fmt.format(x)

    lines = [f"# 热度榜 · 生成于 {day}", "",
             "社交热度来自 ApeWisdom；暗池为 FINRA 场外卖空占比相对 20 日均值（DIX 思路）；恐惧贪婪 0–100 为自算。仅供研究。", "",
             "| # | 代码 | 收盘 | 涨跌 | 年内 | 提及(24h前) | 暗池 | 暗池买盘 | 恐惧贪婪 | IV |",
             "|---:|---|---:|---:|---:|---|---|---:|---|---:|"]
    for tk, r in t.sort_values("热度排名").iterrows():
        lines.append(
            f"| {int(r['热度排名'])} | {tk} | {r['收盘']:.2f} | {r['涨跌幅']:+.1%} | {r['年内涨幅']:+.0%} | "
            f"{f(r['提及次数'], '{:.0f}')}({f(r['24h前提及'], '{:.0f}')}) | "
            f"{r.get('暗池方向', '—') if pd.notna(r.get('暗池方向')) else '—'} {f(r.get('偏离z'), '{:+.1f}')} | "
            f"{f(r.get('暗池买盘$') / 1e6 if pd.notna(r.get('暗池买盘$')) else np.nan, '{:.0f}M')} | "
            f"{f(r['恐惧贪婪'], '{:.0f}')} {r['情绪']} | {f(r['期权IV'] * 100 if pd.notna(r['期权IV']) else np.nan, '{:.0f}')} |")
    text = "\n".join(lines) + "\n"
    (out / "最新.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 25)
