"""主力资金流入 / 流出信号：先检验哪些信号历史上有用，再看今天哪些股票触发了。

1. 用 S&P 500 成分股 2016 年至今的日线，检验每个日线信号出现后 5/21/63 天的超额收益
   （相对当天全部股票的等权平均），按月聚合算 t 值。|t| > 2 才算显著。
2. 列出 watchlist.txt 里的股票今天的信号，以及 NVDA 的盘中大单信号（近 60 天）。

注意：股票池是今天的成分股，有幸存者偏差；信号是公开规则，不是"真实的主力数据"。
不构成投资建议。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from quant_lab import flow_signals as fs  # noqa: E402
from quant_lab import pro_model as pm  # noqa: E402


def main():
    uni = pm.load_universe()
    px = pm.download_prices(uni["yf"].tolist(), start="2016-01-01")
    C, H, L, V = px["Close"], px["High"], px["Low"], px["Volume"]
    keep = C.columns[C.notna().sum() > 500]
    sig = {s: {} for s in fs.EVENT_SIGNALS}
    latest = {}
    for tk in keep:
        d = pd.DataFrame({"Close": C[tk], "High": H[tk], "Low": L[tk], "Volume": V[tk]}).dropna()
        if len(d) < 300:
            continue
        f = fs.daily_flow_features(d)
        for s in fs.EVENT_SIGNALS:
            sig[s][tk] = f[s]
        latest[tk] = f.iloc[-1]
    sig = {s: pd.DataFrame(v) for s, v in sig.items()}
    res = fs.panel_event_returns(C[keep], sig)

    print("=" * 70)
    print(f"一、信号检验：S&P 500 成分股 {C.index[0].date()} ~ {C.index[-1].date()}，{len(keep)} 只")
    print("   超额收益 = 个股收益 − 当天全部股票平均；从信号次日收盘起算")
    print("=" * 70)
    print("  信号        持有期     次数    平均超额   跑赢概率   月度t值   判断")
    for _, r in res.iterrows():
        t = r["月度t值"]
        verdict = "显著" if abs(t) > 2 else ("边缘" if abs(t) > 1.5 else "无效")
        print(f"  {r['信号']:<8} {r['持有期']:>6} {r['次数']:>8} {r['平均超额']*100:+9.2f}% {r['跑赢概率']*100:8.0f}% {t:9.2f}   {verdict}")

    print("\n" + "=" * 70)
    print("二、今天的信号（watchlist）")
    print("=" * 70)
    wl = [x.strip().replace(".", "-") for x in (ROOT / "watchlist.txt").read_text().split() if x.strip() and not x.startswith("#")]
    cols = ["CMF20", "吸筹日数25", "派发日数25", "净吸筹25"] + fs.EVENT_SIGNALS
    print(f"  数据日期：{C.index[-1].date()}")
    print("  代码    CMF20  吸筹日  派发日  净吸筹  今天触发")
    for tk in wl:
        if tk not in latest:
            continue
        r = latest[tk]
        hits = [s for s in fs.EVENT_SIGNALS if bool(r[s])]
        print(f"  {tk:<6} {r['CMF20']:+6.2f}  {int(r['吸筹日数25']):5d}  {int(r['派发日数25']):5d}  {int(r['净吸筹25']):+5d}  {'、'.join(hits) or '—'}")

    print("\n" + "=" * 70)
    print("三、NVDA 盘中大单信号（近 60 天 5 分钟数据估算）")
    print("=" * 70)
    try:
        from volume_report import intraday_big_flow
        fl = intraday_big_flow("NVDA")
        t = fs.intraday_signals(fl, C["NVDA"])
        show = t.tail(15)
        print("  日期        大单净额(亿$)  5日净额占比  5日涨跌  连续流入/流出  信号")
        for d, r in show.iterrows():
            hits = [k for k in ("5日净额转正", "5日净额转负", "价跌资金入", "价涨资金出") if bool(r[k])]
            run = f"入{int(r['连续流入天数'])}" if r["连续流入天数"] else f"出{int(r['连续流出天数'])}"
            print(f"  {d.date()}  {r['大单净流入']/1e8:+10.0f}  {r['5日大单占比']*100:+9.1f}%  {r['5日涨跌']*100:+6.1f}%  {run:>8}  {'、'.join(hits) or ''}")
        print("  盘中信号只有 60 天数据，无法长期回测，只能看方向。")
    except Exception as e:  # noqa: BLE001
        print(f"  取不到盘中数据：{e}")

    out = ROOT / "backtests" / "results"
    res.to_csv(out / "flow_signal_test.csv", index=False, encoding="utf-8-sig")
    print("\n提醒：信号是公开规则对成交量的统计，不是真实的机构下单数据。不构成投资建议。")


if __name__ == "__main__":
    main()
