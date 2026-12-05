"""大宗交易日报：七大科技股的股票大宗成交（Alpaca 逐笔）+ 科技股异常期权成交（雅虎期权链，免费近似）。

用法：python scripts/block_trades_report.py [YYYY-MM-DD]
输出：shared/大宗日报.md（最新一份）和 reports/blocks/<日期>.md

股票大宗：单笔 ≥ 1 万股且 ≥ 200 万美元，或单笔 ≥ 1000 万美元；标出场内/场外（暗池等）、相对当日 VWAP 的位置。
期权异常：成交量 ≥ 1000 张、成交量 > 未平仓量、权利金（成交量 × 最新价 × 100）≥ 50 万美元。
  雅虎只给日终汇总，看不出买卖方向，也拆不出单笔；真正的期权大单（逐笔、扫单、主动方向）需要 ThetaData 或 Alpaca 实时版。
只是描述成交，没有回测过预测力。不构成投资建议。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import sip_sessions as sip  # noqa: E402

MAG7 = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA"]
TECH = MAG7 + ["AVGO", "AMD", "ORCL", "PLTR", "NFLX", "CRM", "ADBE", "MU", "INTC", "QCOM", "TSM", "SMCI", "ARM", "COIN", "MSTR"]
MIN_SH, MIN_USD, BIG_USD = 10_000, 2_000_000, 10_000_000
AUCTION = {"O", "Q", "M", "6", "5"}  # 开盘/收盘/再开盘集合竞价相关条件码


def stock_blocks(bounds) -> tuple[list[str], list[dict]]:
    L, summary = [], []
    for tk in MAG7:
        try:
            t = sip.session_trades(tk, bounds)
        except Exception as e:  # noqa: BLE001
            L.append(f"- {tk} 缺数据（{sip.fetch_error(e)}）")
            continue
        if t.empty:
            L.append(f"- {tk} 缺数据（没有可用逐笔）")
            continue
        vwap = (t["price"] * t["size"]).sum() / t["size"].sum()
        # 开盘/收盘集合竞价的大单是撮合价成交，不是某个大户的主动大宗，单独列出、不算进大宗
        auct = t["conditions"].apply(lambda c: bool(AUCTION.intersection(c)))
        a = t[auct & (t["dollars"] >= BIG_USD)]
        t = t[~auct]
        b = t[((t["size"] >= MIN_SH) & (t["dollars"] >= MIN_USD)) | (t["dollars"] >= BIG_USD)]
        tot = t["dollars"].sum()
        s = {"代码": tk, "笔数": len(b), "金额": b["dollars"].sum(), "占成交额": b["dollars"].sum() / tot if tot else np.nan,
             "场外占比": b["off_exchange"].mean() if len(b) else np.nan, "VWAP": vwap,
             "大宗均价": (b["price"] * b["size"]).sum() / b["size"].sum() if len(b) else np.nan,
             "高于VWAP金额": b.loc[b["price"] > vwap, "dollars"].sum(), "低于VWAP金额": b.loc[b["price"] < vwap, "dollars"].sum()}
        summary.append(s)
        if b.empty:
            continue
        if len(a):
            L.append(f"\n{tk} 集合竞价大单（不计入大宗）：" + "，".join(f"{ts:%H:%M} {r['dollars']/1e6:.0f} 百万" for ts, r in a.iterrows()))
        L.append(f"\n**{tk}**（全天 VWAP {vwap:.2f}；大宗 {len(b)} 笔，{s['金额']/1e6:.0f} 百万美元，"
                 f"占成交额 {s['占成交额']:.1%}，场外 {s['场外占比']:.0%}）")
        L.append("\n| 时间 | 价格 | 股数 | 金额（百万$） | 场所 | 相对 VWAP |\n|---|---:|---:|---:|---|---|")
        for ts, r in b.sort_values("dollars", ascending=False).head(8).iterrows():
            pos = "上方" if r["price"] > vwap else ("下方" if r["price"] < vwap else "持平")
            L.append(f"| {ts:%H:%M:%S} | {r['price']:.2f} | {int(r['size']):,} | {r['dollars']/1e6:.1f} | "
                     f"{'场外/暗池' if r['off_exchange'] else '交易所'} | {pos} |")
    return L, summary


def option_unusual() -> list[dict]:
    import yfinance as yf

    rows = []
    for tk in TECH:
        try:
            T = yf.Ticker(tk)
            spot = np.nan
            try:
                spot = float(ad.daily(tk, (pd.Timestamp.today() - pd.Timedelta(days=10)).strftime("%Y-%m-%d"))["Close"].iloc[-1]) if ad.has_keys() else np.nan
            except Exception:  # noqa: BLE001
                pass
            if not np.isfinite(spot):
                spot = float(T.history(period="5d")["Close"].iloc[-1])
            for exp in T.options[:6]:
                ch = T.option_chain(exp)
                for kind, df in (("看涨", ch.calls), ("看跌", ch.puts)):
                    d = df.copy()
                    d["premium"] = d["volume"].fillna(0) * d["lastPrice"].fillna(0) * 100
                    d = d[(d["volume"] >= 1000) & (d["volume"] > d["openInterest"].fillna(0)) & (d["premium"] >= 500_000)
                          & (abs(d["strike"] / spot - 1) <= 0.30)  # 去掉深度价内/价外（多为合成仓位、雅虎报价异常）
                          & (d["impliedVolatility"].between(0.05, 3.0))]
                    for _, r in d.iterrows():
                        rows.append({"代码": tk, "类型": kind, "行权价": r["strike"], "到期": exp, "成交量": int(r["volume"]),
                                     "未平仓": int(r["openInterest"]) if pd.notna(r["openInterest"]) else 0,
                                     "权利金": r["premium"], "IV": r.get("impliedVolatility", np.nan),
                                     "价外": (r["strike"] / spot - 1) * (1 if kind == "看涨" else -1)})
        except Exception as e:  # noqa: BLE001
            print(f"{tk} 期权取数失败：{e}")
    return rows


def main(day: str | None = None):
    today = pd.Timestamp.now(tz=ad.NY).tz_localize(None).normalize()
    d = pd.Timestamp(day) if day else today
    schedule, calendar_error = {}, None
    if ad.has_keys():
        try:
            since = d if day else d - pd.Timedelta(days=10)
            schedule = sip.session_schedule(since, d)
            if not day and schedule:
                d = max(schedule)
        except Exception as exc:
            calendar_error = sip.fetch_error(exc)
    bounds = sip.completed_sessions(schedule).get(d)
    L = [f"# 大宗交易日报 {d.date()}", "",
         "> 只描述成交，不代表方向判断；没有回测过预测力。不构成投资建议。", "",
         "## 一、七大科技股：股票大宗成交（Alpaca 全市场逐笔）",
         f"标准：单笔 ≥ {MIN_SH:,} 股且 ≥ {MIN_USD/1e6:.0f} 百万美元，或单笔 ≥ {BIG_USD/1e6:.0f} 百万美元。"
         "场外成交（含暗池）看不出买卖方向；成交价高于 VWAP 通常偏向买方愿意加价，低于 VWAP 偏向卖方让价，仅供参考。"]
    if bounds is not None:
        det, summ = stock_blocks(bounds)
        L.append(f"完整交易时段 {bounds[0]:%H:%M}–{bounds[1]:%H:%M}（美东），标的覆盖 {len(summ)}/{len(MAG7)}。")
        if summ:
            S = pd.DataFrame(summ).sort_values("金额", ascending=False)
            L += ["", "| 代码 | 大宗笔数 | 金额（百万$） | 占成交额 | 场外占比 | 大宗均价 | 全天 VWAP | 高于/低于 VWAP（百万$） |",
                  "|---|---:|---:|---:|---:|---:|---:|---|"]
            for _, r in S.iterrows():
                L.append(f"| {r['代码']} | {r['笔数']} | {r['金额']/1e6:.0f} | {r['占成交额']:.1%} | {r['场外占比']:.0%} | "
                         f"{r['大宗均价']:.2f} | {r['VWAP']:.2f} | {r['高于VWAP金额']/1e6:.0f} / {r['低于VWAP金额']/1e6:.0f} |")
        L += det
    elif not ad.has_keys():
        L.append("\n股票逐笔缺数据（未配置 Alpaca 授权）。")
    elif calendar_error:
        L.append(f"\n股票逐笔缺数据（无法读取交易日历，{calendar_error}）。")
    elif d not in schedule:
        L.append("\n该日无常规交易时段。")
    else:
        L.append("\n股票逐笔待更新，完整交易时段尚不可取。")

    L += ["", "## 二、科技股异常期权成交（雅虎期权链，日终近似）",
          "标准：成交量 ≥ 1000 张、成交量 > 未平仓量（多为新开仓）、权利金 ≥ 50 万美元。看不出买卖方向，也拆不出单笔。"]
    try:
        O = pd.DataFrame(option_unusual()) if d == today else pd.DataFrame()
    except Exception as e:  # noqa: BLE001
        O = pd.DataFrame()
        L.append(f"（期权数据失败：{e}）")
    if not O.empty:
        O = O.sort_values("权利金", ascending=False).head(25)
        L += ["", "| 代码 | 类型 | 行权价 | 到期 | 成交量 | 未平仓 | 量/仓 | 权利金（百万$） | IV | 价外程度 |",
              "|---|---|---:|---|---:|---:|---:|---:|---:|---:|"]
        for _, r in O.iterrows():
            ratio = r["成交量"] / max(1, r["未平仓"])
            L.append(f"| {r['代码']} | {r['类型']} | {r['行权价']:g} | {r['到期']} | {r['成交量']:,} | {r['未平仓']:,} | {ratio:.1f} | "
                     f"{r['权利金']/1e6:.1f} | {r['IV']:.0%} | {r['价外']:+.1%} |")
        calls = O.loc[O["类型"] == "看涨", "权利金"].sum()
        puts = O.loc[O["类型"] == "看跌", "权利金"].sum()
        L.append(f"\n合计：看涨权利金 {calls/1e6:.0f} 百万，看跌 {puts/1e6:.0f} 百万。")
    elif d != today:
        L.append("\n历史回补仅含股票逐笔汇总。本入口提供当日期权快照。")
    else:
        L.append("\n今天没有可列出的符合条件的期权成交。")
    L += ["", "说明：真正的期权大单（逐笔、扫单、主动买卖方向）需要 ThetaData（$80/月）或 Alpaca 实时版。"]
    text = "\n".join(L)
    print(text)
    (ROOT / "shared").mkdir(exist_ok=True)
    (ROOT / "shared" / "大宗日报.md").write_text(text, encoding="utf-8")
    out = ROOT / "reports" / "blocks"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{d.date()}.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
