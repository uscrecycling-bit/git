"""个股体检：用机构式模型的同一套因子，看一只股票在同行业里处于什么位置。

    python scripts/stock_report.py TSLA

输出：
  1. 价格概况：近 1 / 3 / 6 / 12 个月涨跌、年化波动、beta、距 52 周高点、最大回撤
  2. 每个指标的原始值、行业内 z 值、行业内分位（100% = 行业最高）
  3. 每类综合因子分数和模型总分、在行业 / 全市场的排名，是否在模型最新持仓里
  4. 每类综合因子过去 24 个月的分数变化
结果同时存成 backtests/results/stock_<代码>.txt
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import pro_model as pm  # noqa: E402

pd.set_option("display.float_format", lambda x: f"{x:,.4f}")
pd.set_option("display.width", 160)


def main(ticker: str):
    ticker = ticker.upper().replace(".", "-")
    uni = pm.load_universe()
    sectors = uni.set_index("yf")["sector"]
    if ticker not in sectors.index:
        print(f"{ticker} 不在 S&P 500 当前成分股里，行业比较无法进行")
        return
    sec = sectors[ticker]
    px = pm.download_prices(uni["yf"].tolist() + ["SPY"], "2012-01-01")
    spy = px["Close"].pop("SPY")
    for k in ("Open", "Volume", "RawClose", "Dividends", "High", "Low"):
        if k in px:
            px[k] = px[k].drop(columns=["SPY"], errors="ignore")
    res = pm.run(px, spy, sectors, None, pm.ProConfig())
    d = res.rebal[-1]
    peers = [c for c in res.alpha.columns if sectors.get(c) == sec]

    c = px["Close"][ticker].dropna()
    r = c.pct_change().dropna()
    m = spy.reindex(c.index).pct_change()
    last = c.index[-1]

    def chg(days):
        return c.iloc[-1] / c.iloc[-1 - days] - 1 if len(c) > days else np.nan

    beta = np.cov(r[-252:], m.reindex(r.index)[-252:].fillna(0))[0, 1] / m.reindex(r.index)[-252:].var()
    eq = c[-756:]
    out = []
    out.append(f"===== {ticker} 个股体检 | 行业：{sec}（{len(peers)} 只同业）| 数据截至 {last.date()} | 模型最新调仓日 {d.date()} =====\n")
    out.append("一、价格概况")
    out.append(pd.Series({
        "最新收盘价（复权）": c.iloc[-1], "近1个月": chg(21), "近3个月": chg(63), "近6个月": chg(126), "近12个月": chg(252),
        "年化波动（近1年）": r[-252:].std() * np.sqrt(252), "beta（近1年，对SPY）": beta,
        "距52周高点": c.iloc[-1] / c[-252:].max() - 1, "近3年最大回撤": (eq / eq.cummax() - 1).min(),
        "SPY近12个月": spy.iloc[-1] / spy.iloc[-253] - 1,
    }).to_string())

    out.append("\n二、各指标：原始值、行业内 z 值、行业内分位（100% = 行业最高）")
    rows = {}
    for comp, members in pm.COMPOSITES.items():
        for name in members:
            if name not in res.raw:
                continue
            raw = res.raw[name].loc[d]
            z = pm.sector_neutral_z(pm.winsorize(res.raw[name].loc[[d]]), sectors.reindex(res.raw[name].columns)).loc[d]
            pv = raw[peers].dropna()
            rows[name] = {"类别": comp, "原始值": raw.get(ticker, np.nan), "行业中位数": pv.median(),
                          "行业内z值": z.get(ticker, np.nan),
                          "行业内分位": (pv < raw.get(ticker, np.nan)).mean() if ticker in pv.index else np.nan}
    out.append(pd.DataFrame(rows).T.to_string())

    out.append("\n三、综合因子与模型总分（行业中性 z 值，0 = 行业平均）")
    comp_rows = {}
    for comp, t in list(res.composites.items()) + [("模型总分", res.alpha)]:
        s = t.loc[d]
        sp = s[peers].dropna()
        comp_rows[comp] = {"分数": s.get(ticker, np.nan),
                           "行业内排名": f"{int((sp > s.get(ticker, np.nan)).sum()) + 1} / {len(sp)}" if ticker in sp.index else "—",
                           "全市场分位": (s.dropna() < s.get(ticker, np.nan)).mean() if ticker in s.dropna().index else np.nan}
    out.append(pd.DataFrame(comp_rows).T.to_string())
    w = res.targets.loc[d].get(ticker, 0.0)
    out.append(f"\n模型最新持仓权重：{w:.2%}" + ("（不在持仓里）" if w == 0 else ""))
    out.append(f"是否在可投资池（价格和流动性过滤）：{'是' if bool(res.eligible.loc[d].get(ticker, False)) else '否'}")

    out.append("\n四、综合因子分数近 24 个月变化（每季度末）")
    hist = pd.DataFrame({k: v[ticker] for k, v in list(res.composites.items()) + [("模型总分", res.alpha)]}).iloc[-24:]
    out.append(hist.iloc[::3].to_string())

    out.append("\n说明：不含财报因子（未设置 SEC_USER_AGENT）；股票池为今天的 S&P 500 成分股。仅供学习，不构成投资建议。")
    text = "\n".join(out)
    print(text)
    dest = Path(os.environ.get("RESULT_DIR_STOCK", ROOT / "backtests" / "results"))
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"stock_{ticker}.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "TSLA")
