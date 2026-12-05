"""补充数据（2026-12-05 用户：接通）：做空比例、Cboe 全市场 Put/Call、融资余额、美元指数与 10 年美债，外加每日新闻摘要。

用法：python scripts/extra_data.py [short|pc|margin|fred|news|all] [--push]
全部官方 / 免费来源；按公布日可用；抓取失败保留旧数据并报错，不补造。只存派生数字，不存新闻全文。
输出：data/short_interest/latest.csv、data/macro/cboe_pc.csv、data/macro/margin.csv、data/macro/dollar_rates.csv、shared/补充数据.md、shared/新闻摘要.md
不构成投资建议。
"""
from __future__ import annotations

import io
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
MACRO, SI = ROOT / "data/macro", ROOT / "data/short_interest"
UA = {"User-Agent": os.getenv("SEC_USER_AGENT") or "quant-research uscrecycling-bit/git"}
LOG: list[str] = []


def merge_save(new: pd.DataFrame, path: Path, key: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(path) if path.is_file() else pd.DataFrame()
    out = pd.concat([old, new], ignore_index=True).drop_duplicates(key, keep="last").sort_values(key)
    out.to_csv(path, index=False)
    return out


# ---------- 1. 做空比例（FINRA 合并空头持仓，公开接口） ----------
def short_interest():
    import flow_backfill as fb
    names = [t.replace("-", ".") for t in fb.default_tickers() if t not in fb.ETFS + fb.TIER2_ETF]
    url = "https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest"
    rows = []
    for i in range(0, len(names), 50):
        body = {"limit": 5000, "fields": ["settlementDate", "symbolCode", "currentShortPositionQuantity",
                                          "averageDailyVolumeQuantity", "daysToCoverQuantity", "previousShortPositionQuantity"],
                "domainFilters": [{"fieldName": "symbolCode", "values": names[i:i + 50]}],
                "dateRangeFilters": [{"fieldName": "settlementDate",
                                      "startDate": (pd.Timestamp.today() - pd.Timedelta(days=120)).strftime("%Y-%m-%d"),
                                      "endDate": pd.Timestamp.today().strftime("%Y-%m-%d")}]}
        r = requests.post(url, json=body, headers={**UA, "Accept": "application/json"}, timeout=60)
        r.raise_for_status()
        rows += r.json() if r.text.strip() else []
    d = pd.DataFrame(rows)
    if d.empty:
        raise RuntimeError("FINRA 没有返回数据")
    d["settlementDate"] = pd.to_datetime(d["settlementDate"])
    # FINRA 在结算日后约 8 个工作日公布：按推算公布日使用，避免用未来数据
    d["公布日_推算"] = d["settlementDate"] + pd.offsets.BDay(8)
    d = d.sort_values("settlementDate").rename(columns={"symbolCode": "代码", "settlementDate": "结算日",
                                                         "currentShortPositionQuantity": "空头股数",
                                                         "previousShortPositionQuantity": "上期空头股数",
                                                         "averageDailyVolumeQuantity": "日均成交", "daysToCoverQuantity": "回补天数"})
    d["代码"] = d["代码"].str.replace(".", "-", regex=False)
    d["空头变化"] = d["空头股数"] / d["上期空头股数"].replace(0, np.nan) - 1
    SI.mkdir(parents=True, exist_ok=True)
    d.to_csv(SI / "history.csv", index=False)
    usable = d[d["公布日_推算"] <= pd.Timestamp.today()]
    last = usable.groupby("代码").tail(1)
    last[["代码", "结算日", "公布日_推算", "空头股数", "空头变化", "日均成交", "回补天数"]].to_csv(SI / "latest.csv", index=False)
    top = last.sort_values("回补天数", ascending=False).head(10)
    return ["**做空比例（FINRA，按推算公布日）**：回补天数最高 — " +
            "、".join(f"{r['代码']} {r['回补天数']:.1f} 天（空头 {r['空头变化']:+.0%}）" for _, r in top.iterrows())]


# ---------- 2. Cboe 全市场 Put/Call（每日市场统计） ----------
def cboe_pc(days: int = 10):
    """Cboe 每日市场统计页面（公开 HTML 表格，?dt=日期）。"""
    names = {"总P/C": "TOTAL PUT/CALL RATIO", "股票P/C": "EQUITY PUT/CALL RATIO",
             "指数P/C": "INDEX PUT/CALL RATIO", "SPX P/C": "SPX + SPXW + SPXO PUT/CALL RATIO"}
    hdr = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"}
    rows = []
    for day in pd.bdate_range(end=pd.Timestamp.today().normalize() - pd.Timedelta(days=1), periods=days):
        r = requests.get("https://www.cboe.com/us/options/market_statistics/daily/", params={"dt": f"{day:%Y-%m-%d}"},
                         headers=hdr, timeout=30)
        if r.status_code != 200:
            continue
        text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", r.text))
        rec = {"日期": f"{day:%Y-%m-%d}"}
        for k, label in names.items():
            m = re.search(re.escape(label) + r"\s+([0-9]*\.[0-9]+)", text)
            if m:
                rec[k] = float(m.group(1))
        if "总P/C" in rec:
            rows.append(rec)
    if not rows:
        raise RuntimeError("Cboe 没有返回数据")
    out = merge_save(pd.DataFrame(rows), MACRO / "cboe_pc.csv", "日期")
    x = out["股票P/C"].dropna() if "股票P/C" in out else out["总P/C"].dropna()
    pct = (x < x.iloc[-1]).mean() if len(x) > 20 else np.nan
    return [f"**Cboe Put/Call（{out['日期'].iloc[-1]}）**：总 {out['总P/C'].iloc[-1]:.2f}"
            + (f"，股票 {out['股票P/C'].iloc[-1]:.2f}" if "股票P/C" in out else "")
            + (f"（历史分位 {pct:.0%}；高 = 恐慌，低 = 贪婪）" if np.isfinite(pct) else "（累积中）")]


# ---------- 3. 融资余额（FINRA 月度 margin statistics） ----------
def margin():
    page = requests.get("https://www.finra.org/rules-guidance/key-topics/margin-accounts/margin-statistics",
                        headers=UA, timeout=60).text
    links = re.findall(r'href="([^"]+\.xlsx?)"', page)
    if not links:
        raise RuntimeError("FINRA 页面没有找到 Excel 链接")
    link = links[0] if links[0].startswith("http") else "https://www.finra.org" + links[0]
    raw = pd.read_excel(io.BytesIO(requests.get(link, headers=UA, timeout=60).content), header=None)
    hdr = next(i for i in range(min(20, len(raw))) if raw.iloc[i].astype(str).str.contains("Debit", case=False).any())
    df = raw.iloc[hdr + 1:].copy()
    df.columns = raw.iloc[hdr].astype(str)
    dcol = df.columns[0]
    debit = next(c for c in df.columns if "debit" in c.lower())
    out = pd.DataFrame({"月份": pd.to_datetime(df[dcol], errors="coerce"), "融资余额百万": pd.to_numeric(df[debit], errors="coerce")}).dropna()
    out = out.sort_values("月份")
    out["公布日_推算"] = out["月份"] + pd.offsets.MonthEnd(1) + pd.Timedelta(days=21)  # 次月第三周公布
    out["同比"] = out["融资余额百万"].pct_change(12)
    MACRO.mkdir(parents=True, exist_ok=True)
    out.to_csv(MACRO / "margin.csv", index=False)
    u = out[out["公布日_推算"] <= pd.Timestamp.today()].iloc[-1]
    pct = (out["同比"].dropna() < u["同比"]).mean()
    return [f"**融资余额（FINRA，{u['月份']:%Y-%m}）**：{u['融资余额百万'] / 1e6:.2f} 万亿美元，同比 {u['同比']:+.0%}（同比历史分位 {pct:.0%}；高 = 散户杠杆重）"]


# ---------- 4. 美元指数、10 年美债（FRED） ----------
def fred():
    from quant_lab.data import load_fred
    start = (pd.Timestamp.today() - pd.Timedelta(days=800)).strftime("%Y-%m-%d")
    d = pd.DataFrame({"美元指数": load_fred("DTWEXBGS", start), "10年美债": load_fred("DGS10", start)}).ffill().dropna()
    d.index.name = "日期"
    MACRO.mkdir(parents=True, exist_ok=True)
    d.round(4).to_csv(MACRO / "dollar_rates.csv")
    r = d.iloc[-1]
    ch = d.iloc[-1] - d.iloc[-21] if len(d) > 21 else d.iloc[-1] * np.nan
    return [f"**美元与利率（FRED，{d.index[-1]:%Y-%m-%d}）**：美元指数 {r['美元指数']:.1f}（20 天 {ch['美元指数']:+.1f}），"
            f"10 年美债 {r['10年美债']:.2f}%（20 天 {ch['10年美债']:+.2f}）"]


# ---------- 4a2. 净流动性（德鲁肯米勒：流动性决定大盘） ----------
def liquidity():
    """净流动性 = 美联储资产负债表（WALCL，百万→十亿）− 财政部账户 TGA（WTREGEN，十亿）− 逆回购（RRPONTSYD，十亿）。
    周度；WALCL 周三数据周四发布，只用于展示和观察，回测要按发布日（Codex 任务 27）。"""
    from quant_lab.data import load_fred
    start = (pd.Timestamp.today() - pd.Timedelta(days=900)).strftime("%Y-%m-%d")
    d = pd.DataFrame({"美联储资产": load_fred("WALCL", start) / 1000, "TGA": load_fred("WTREGEN", start),
                      "逆回购": load_fred("RRPONTSYD", start)}).ffill().dropna()
    d = d[d.index.dayofweek == 2] if (d.index.dayofweek == 2).sum() > 20 else d.resample("W-WED").last().dropna()
    d["净流动性"] = d["美联储资产"] - d["TGA"] - d["逆回购"]
    d["4周变化"] = d["净流动性"].diff(4)
    d["13周变化"] = d["净流动性"].diff(13)
    d.index.name = "日期"
    MACRO.mkdir(parents=True, exist_ok=True)
    d.round(1).to_csv(MACRO / "net_liquidity.csv")
    r = d.iloc[-1]
    trend = "上升" if r["4周变化"] > 0 and r["13周变化"] > 0 else "下降" if r["4周变化"] < 0 and r["13周变化"] < 0 else "震荡"
    lines = []
    try:  # 泰珀看信用：高收益债利差（BAMLH0A0HYM2，%）暴涨 = 恐慌，见顶回落 = 恐慌消退
        hy = load_fred("BAMLH0A0HYM2", start).dropna()
        hy.index.name = "日期"
        hy.rename("高收益利差").round(3).to_csv(MACRO / "credit_spread.csv")
        lines.append(f"**高收益债利差（FRED，{hy.index[-1]:%Y-%m-%d}）**：{hy.iloc[-1]:.2f}%（20 天 {hy.iloc[-1] - hy.iloc[-21]:+.2f}，"
                     f"1 年分位 {(hy.tail(252) <= hy.iloc[-1]).mean():.0%}）")
    except Exception as e:  # noqa: BLE001
        LOG.append(f"信用利差失败：{type(e).__name__}")
    return lines + [f"**净流动性（FRED，{d.index[-1]:%Y-%m-%d}）**：{r['净流动性']:,.0f} 十亿美元，4 周 {r['4周变化']:+,.0f}、13 周 {r['13周变化']:+,.0f} → {trend}"]


# ---------- 4b. 财报日程（Finnhub，未来 30 天全部公司） ----------
def earnings():
    from quant_lab import finnhub
    cli = finnhub.Client()
    if not cli.token:
        raise RuntimeError("没有 FINNHUB_API_KEY")
    day = pd.Timestamp.today().normalize()
    raw = cli.get("/calendar/earnings", **{"from": day.strftime("%Y-%m-%d"), "to": (day + pd.Timedelta(days=30)).strftime("%Y-%m-%d")})
    ev = (raw or {}).get("earningsCalendar", [])
    d = pd.DataFrame([{"代码": str(e.get("symbol", "")).replace(".", "-"), "日期": e.get("date"), "时段": e.get("hour", "")} for e in ev])
    if d.empty:
        raise RuntimeError("Finnhub 财报日程为空")
    d.drop_duplicates("代码").sort_values("日期").to_csv(ROOT / "data/earnings_calendar.csv", index=False)
    soon = d[pd.to_datetime(d["日期"]) <= day + pd.Timedelta(days=7)]
    import flow_backfill as fb
    mine = soon[soon["代码"].isin(fb.default_tickers())]
    return [f"**7 天内财报（名单内）**：" + ("、".join(f"{r['代码']} {r['日期'][5:]}" for _, r in mine.iterrows()) or "无")]


# ---------- 5. 新闻摘要（Finnhub 公司新闻，只存标题和链接） ----------
def news(n_per: int = 2):
    from quant_lab import finnhub
    cli = finnhub.Client()
    if not cli.token:
        raise RuntimeError("没有 FINNHUB_API_KEY")
    wl = [ln.strip() for ln in (ROOT / "watchlist.txt").read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    board = ROOT / "data/resonance_board.csv"
    top = pd.read_csv(board).head(10)["代码"].tolist() if board.is_file() else []
    names = [t for t in dict.fromkeys(top + wl) if t not in ("SPY", "QQQ", "IWM", "DIA")][:30]
    day = pd.Timestamp.today().normalize()
    L = []
    for t in names:
        try:
            items = cli.get("/company-news", symbol=t, **{"from": (day - pd.Timedelta(days=2)).strftime("%Y-%m-%d"),
                                                          "to": day.strftime("%Y-%m-%d")}) or []
        except Exception:  # noqa: BLE001
            continue
        items = sorted(items, key=lambda x: -x.get("datetime", 0))[:n_per]
        if items:
            L.append(f"- **{t}**：" + "；".join(f"[{x.get('headline', '')[:70]}]({x.get('url', '')})" for x in items))
    text = "\n".join([f"# 新闻摘要 · {day:%Y-%m-%d}", "", "共振榜前 10 + 关注股，每只最近两天 2 条标题（Finnhub）。只用来了解原因，不作信号。", ""] + L) + "\n"
    (ROOT / "shared/新闻摘要.md").write_text(text, encoding="utf-8")
    return L


def main(which: str, push: bool):
    jobs = {"short": short_interest, "pc": cboe_pc, "margin": margin, "fred": fred, "liquidity": liquidity, "earnings": earnings}
    lines, news_lines = [], []
    for k, fn in jobs.items():
        if which in (k, "all"):
            try:
                lines += fn()
            except Exception as e:  # noqa: BLE001
                LOG.append(f"{k} 失败：{type(e).__name__} {str(e)[:120]}")
    if which in ("news", "all"):
        try:
            news_lines = news()
        except Exception as e:  # noqa: BLE001
            LOG.append(f"news 失败：{type(e).__name__} {str(e)[:120]}")
    if lines:
        txt = "\n".join([f"# 补充数据 · {pd.Timestamp.today():%Y-%m-%d}", ""] + [f"- {x}" for x in lines]
                        + ([""] + [f"- ⚠️ {x}" for x in LOG] if LOG else []) + ["", "💭 观察，未回测。不构成投资建议。"]) + "\n"
        (ROOT / "shared/补充数据.md").write_text(txt, encoding="utf-8")
        print(txt)
    for x in LOG:
        print("⚠️", x)
    url = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
    if push and url:
        msg = "\n".join(["📊 **补充数据**"] + lines + ([""] + ["📰 **新闻**"] + [re.sub(r"\]\((.*?)\)", "]", x).replace("[", "") for x in news_lines[:12]] if news_lines else []))
        requests.post(url, json={"content": msg[:1990], "username": "量化信号"}, timeout=30)
    return 0 if not LOG else 1


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sys.exit(main(args[0] if args else "all", "--push" in sys.argv))
