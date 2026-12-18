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


SECTOR = {"XLK": "TECHNOLOGY", "XLF": "FINANCIAL", "XLV": "HEALTHCARE", "XLY": "CONSUMER CYCLICAL", "XLP": "CONSUMER DEFENSIVE",
          "XLE": "ENERGY", "XLI": "INDUSTRIALS", "XLB": "BASIC MATERIALS", "XLU": "UTILITIES", "XLRE": "REAL ESTATE",
          "XLC": "COMMUNICATION SERVICES"}


def build_latest() -> Path | None:
    """网页第 2 项用的宽表（用户 2026-12-06：“页面是横着连在一起”“最后面来源也写着”），列同 W3Data：
    Rank、Symbol、Price、PriceChg%、DarkPool Moneyflow（FINRA 场外卖空股数，百万股）、Fear Greed Index、OptionIV、YTD%、ListDate（第一次上榜日）、Datetime、Info（名称 + 行业）。"""
    out = ROOT / "reports" / "popular"
    days = sorted(out.glob("20??-??-??.csv"))
    if not days:
        return None
    first: dict[str, str] = {}
    for f in days:
        for tk in pd.read_csv(f, encoding="utf-8-sig", usecols=["代码"])["代码"]:
            first.setdefault(tk, f.stem)
    t = pd.read_csv(days[-1], encoding="utf-8-sig").sort_values("热度排名")
    sm = ROOT / "data" / "sector_map.csv"
    sec = pd.read_csv(sm).set_index("代码")["行业ETF"].map(SECTOR).to_dict() if sm.is_file() else {}
    flow = {"偏多": "Bullish", "偏空": "Bearish", "中性": "Neutral"}
    import html  # noqa: PLC0415
    w = pd.DataFrame({
        "Rank": t["热度排名"].astype(int), "Symbol": t["代码"], "Price": t["收盘"].round(2), "PriceDate": t["数据日期"],
        "PriceChg%": (t["涨跌幅"] * 100).round(2),
        "DarkPoolFlow": t["暗池W3"].fillna("数据不足") if "暗池W3" in t else pd.Series("数据不足", index=t.index),
        "DarkPoolM": (t["暗池股数"] / 1e6).round(2) if "暗池股数" in t else np.nan,
        "DarkPoolDate": t["暗池日期"] if "暗池日期" in t else pd.Series("", index=t.index),
        "DarkPoolDays": t["暗池均值天数"] if "暗池均值天数" in t else pd.Series(0, index=t.index),
        "FearGreed": t["恐惧贪婪"].round(1), "OptionIV": (t["期权IV"] * 100).round(2), "YTD%": (t["年内涨幅"] * 100).round(2),
        "ListDate": t["代码"].map(first), "Datetime": days[-1].stem,
        "Info": [html.unescape(str(n)) + (f"; {sec[c]}" if c in sec else "") for n, c in zip(t["名称"].fillna(""), t["代码"])],
    })
    # 暗池仓位（data/darkpool_position/latest.csv，全市场每天由行情数据中心算出）
    dl = ROOT / "data" / "darkpool_position" / "latest.csv"
    if dl.is_file():
        dp = pd.read_csv(dl).set_index("ticker")
        pos_usd = w["Symbol"].map(dp["暗池仓位$"]) if "暗池仓位$" in dp else pd.Series(np.nan, index=w.index)
        w["DPPosition$M"] = (pos_usd.fillna(w["Symbol"].map(dp["暗池仓位"]) * w["Price"]) / 1e6).round(1)
        w["NetShortM"] = (w["Symbol"].map(dp["净卖空"]) / 1e6).round(2)
    p = out / "latest.csv"
    w.to_csv(p, index=False)
    return p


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

    # W3 规则：当前 FINRA 场外卖空股数高于过去 365 日均值 = 牛；低于 = 熊。
    # 必须至少有 250 个交易日观测，不足时不退回 20 日均值，明确输出“数据不足”。
    t["暗池股数"] = t["暗池买盘$"] / t["收盘"] if "暗池买盘$" in t else np.nan
    labels, means, mean_days = {}, {}, {}
    for tk in t.index:
        f = ROOT / "data" / "finra_short" / f"{tk}.csv"
        if f.is_file():
            hist_df = pd.read_csv(f, parse_dates=["date"])
            history = pd.Series(pd.to_numeric(hist_df["short"], errors="coerce").values,
                                index=pd.DatetimeIndex(hist_df["date"]))
        else:
            history = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
        current_date = t["暗池日期"].get(tk) if "暗池日期" in t else None
        current_volume = t["暗池股数"].get(tk)
        if current_date is not None and pd.notna(current_date) and pd.notna(current_volume):
            history.loc[pd.Timestamp(current_date).normalize()] = float(current_volume)
        average, state = pp.darkpool_short_average(history)
        observations = pp.darkpool_short_observations(history)
        labels[tk] = state.iloc[-1] if len(state) else "数据不足"
        means[tk] = average.iloc[-1] if len(average) else np.nan
        mean_days[tk] = int(observations.iloc[-1]) if len(observations) else 0
    t["暗池均值股数"] = pd.Series(means)
    t["暗池均值天数"] = pd.Series(mean_days)
    t["暗池W3"] = pd.Series(labels)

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
    build_latest()
    print(text)


if __name__ == "__main__":
    if sys.argv[1:] == ["latest"]:
        print(build_latest())
        sys.exit(0)
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 25)
