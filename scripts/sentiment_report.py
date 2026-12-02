"""个股情绪分析（期权市场 + 大盘恐慌指数）。

    python scripts/sentiment_report.py NVDA

1. 看跌/看涨比率（成交量、未平仓量），按近月和全部到期日
2. 隐含波动率：平值期权 IV、与近 30 天实际波动率比较
3. 偏度：25 delta 附近的虚值看跌 IV − 虚值看涨 IV（越高 = 越多人花钱买下跌保护）
4. 期限结构：近月 IV vs 远月 IV（近月高于远月 = 短期恐慌）
5. 未平仓量最多的行权价（市场关注的价位）
6. VIX、VXN（纳指波动率）在过去一年的分位
输出 senti_<代码>.txt
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def option_snapshot(ticker: str, max_exp: int = 8):
    import yfinance as yf

    tk = yf.Ticker(ticker)
    spot = tk.history(period="5d")["Close"].iloc[-1]
    exps = list(tk.options)[:max_exp]
    rows = []
    for e in exps:
        ch = tk.option_chain(e)
        for kind, df in (("call", ch.calls), ("put", ch.puts)):
            df = df.copy()
            df["type"], df["expiry"] = kind, pd.Timestamp(e)
            rows.append(df)
    opt = pd.concat(rows, ignore_index=True)
    opt["dte"] = (opt["expiry"] - pd.Timestamp.today().normalize()).dt.days.clip(lower=0)
    opt["moneyness"] = opt["strike"] / spot
    for c in ("volume", "openInterest", "impliedVolatility"):
        opt[c] = pd.to_numeric(opt[c], errors="coerce")
    return spot, opt


def atm_iv(opt: pd.DataFrame, exp) -> float:
    x = opt[(opt["expiry"] == exp) & opt["impliedVolatility"].between(0.01, 5)]
    x = x.assign(dist=(x["moneyness"] - 1).abs()).nsmallest(4, "dist")
    return float(x["impliedVolatility"].mean()) if len(x) else np.nan


def skew(opt: pd.DataFrame, exp) -> float:
    """约 10% 虚值看跌 IV − 约 10% 虚值看涨 IV（用价内外程度近似 25 delta）。"""
    x = opt[(opt["expiry"] == exp) & opt["impliedVolatility"].between(0.01, 5)]
    p = x[(x["type"] == "put")].assign(d=(x["moneyness"] - 0.9).abs()).nsmallest(2, "d")["impliedVolatility"].mean()
    c = x[(x["type"] == "call")].assign(d=(x["moneyness"] - 1.1).abs()).nsmallest(2, "d")["impliedVolatility"].mean()
    return float(p - c)


def pct_rank(s: pd.Series) -> float:
    s = s.dropna()
    return float((s.iloc[:-1] < s.iloc[-1]).mean()) if len(s) > 1 else np.nan


def main(ticker: str):
    import yfinance as yf

    ticker = ticker.upper()
    out = []
    spot, opt = option_snapshot(ticker)
    out.append(f"===== {ticker} 情绪分析（期权市场）| 现价 {spot:.2f} | {pd.Timestamp.today().date()} =====\n")

    out.append("一、看跌/看涨比率（Put/Call）")
    for label, sub in (("最近到期日", opt[opt["expiry"] == opt["expiry"].min()]),
                       ("30 天内到期", opt[opt["dte"] <= 30]), ("取到的全部到期日", opt)):
        pv, cv = sub.loc[sub["type"] == "put", "volume"].sum(), sub.loc[sub["type"] == "call", "volume"].sum()
        po, co = sub.loc[sub["type"] == "put", "openInterest"].sum(), sub.loc[sub["type"] == "call", "openInterest"].sum()
        out.append(f"  {label}：成交量 P/C = {pv / cv:.2f}（看跌 {pv:,.0f} / 看涨 {cv:,.0f}）；未平仓 P/C = {po / co:.2f}")
    out.append("  参考：个股 P/C 一般在 0.5–0.8 之间；明显高于 1 表示看跌或对冲需求大")

    out.append("\n二、隐含波动率与期限结构")
    exps = sorted(opt["expiry"].unique())
    hist = yf.Ticker(ticker).history(period="1y")["Close"]
    rv30 = hist.pct_change().iloc[-21:].std() * np.sqrt(252)
    rv1y = hist.pct_change().std() * np.sqrt(252)
    ivs = []
    for e in exps:
        iv = atm_iv(opt, e)
        sk = skew(opt, e)
        dte = int((pd.Timestamp(e) - pd.Timestamp.today().normalize()).days)
        ivs.append((dte, iv))
        out.append(f"  {pd.Timestamp(e).date()}（{dte} 天）：平值 IV {iv:.0%}，偏度（10% 虚值看跌 − 看涨）{sk:+.1%}")
    out.append(f"  近 30 天实际波动率 {rv30:.0%}，近 1 年实际波动率 {rv1y:.0%}")
    near = [iv for d, iv in ivs if d >= 5 and not np.isnan(iv)]
    if len(near) >= 2:
        shape = "近月高于远月（倒挂）：市场在为短期的大波动付溢价，通常对应恐慌或重大事件" if near[0] > near[-1] else \
            "远月高于近月（正常）：短期没有特别的恐慌定价"
        out.append(f"  期限结构：{shape}")
        out.append(f"  近月 IV / 近 30 天实际波动 = {near[0] / rv30:.2f}（>1 表示期权比最近的实际波动更贵）")

    out.append("\n三、未平仓量最多的行权价（30 天内到期）")
    m = opt[opt["dte"] <= 30].groupby(["type", "strike"])["openInterest"].sum()
    for kind in ("call", "put"):
        top = m.loc[kind].nlargest(5)
        out.append(f"  {'看涨' if kind == 'call' else '看跌'}：" + "，".join(f"{k:g}（{v:,.0f}）" for k, v in top.items()))
    tot = opt[opt["dte"] <= 30]
    pain = {}
    for k in sorted(tot["strike"].unique()):
        c = ((k - tot.loc[tot["type"] == "call", "strike"]).clip(lower=0) * tot.loc[tot["type"] == "call", "openInterest"]).sum()
        p = ((tot.loc[tot["type"] == "put", "strike"] - k).clip(lower=0) * tot.loc[tot["type"] == "put", "openInterest"]).sum()
        pain[k] = c + p
    if pain:
        out.append(f"  最大痛点（30 天内，期权买方总价值最小的价位）：{min(pain, key=pain.get):g}")

    out.append("\n四、大盘恐慌指数")
    for sym, name in (("^VIX", "VIX（标普 500）"), ("^VXN", "VXN（纳斯达克 100）")):
        try:
            s = yf.Ticker(sym).history(period="1y")["Close"]
            out.append(f"  {name}：{s.iloc[-1]:.1f}，过去一年分位 {pct_rank(s):.0%}，一个月前 {s.iloc[-22]:.1f}")
        except Exception as e:
            out.append(f"  {name}：获取失败 {e}")

    out.append("\n提醒：期权数据来自雅虎财经的延迟报价，盘后或周末的成交量可能为 0 或不完整。情绪指标描述的是市场在为什么定价，"
               "我们的回测中 VIX 择时没有改善收益。不构成投资建议。")
    text = "\n".join(out)
    print(text)
    dest = Path(os.environ.get("RESULT_DIR_STOCK", Path(__file__).resolve().parents[1] / "backtests" / "results"))
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"senti_{ticker}.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "NVDA")
