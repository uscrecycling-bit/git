"""大盘评分卡（每日）→ shared/大盘评分.md：按具体指标逐项判断"见底 / 见顶 / 中性"，给出明确结论和关键价位。

指标分四类：恐慌（VIX 家族）、情绪（AAII）、价格与广度（S&P 500 成分股）、资金与宏观（流动性、信用）。
每项给 ✅ 支持底部/上涨、⚠️ 偏顶部/风险、➖ 中性。结论按 ✅ 与 ⚠️ 的数量给出。不构成投资建议。
"""
from __future__ import annotations

import json

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import free_data as fd  # noqa: E402
from quant_lab import pro_model as pm  # noqa: E402
from quant_lab.data import load_fred  # noqa: E402


def row(rows, cat, name, now, judge, note=""):
    rows.append((cat, name, now, judge, note))


def main():
    st = (pd.Timestamp.today() - pd.Timedelta(days=520)).strftime("%Y-%m-%d")
    uni = pm.load_universe()["yf"].tolist()
    px = pm.download_prices(uni + ["SPY"], st)
    spy, vol = px["Close"]["SPY"].dropna(), px["Volume"]["SPY"].dropna()
    c = px["Close"].drop(columns=["SPY"], errors="ignore")
    rows: list = []

    # ---- 恐慌 ----
    v = fd.vol_family().ffill()
    x = v.iloc[-1]
    if {"VIX", "VIX3M"} <= set(v):
        r = v["VIX"] / v["VIX3M"]
        mx10 = r.iloc[-10:].max()
        if r.iloc[-1] > 1:
            row(rows, "恐慌", "VIX/VIX3M 期限结构", f"{r.iloc[-1]:.2f}（倒挂）", "⚠️", "恐慌进行中")
        elif mx10 > 1.05:
            row(rows, "恐慌", "VIX/VIX3M 期限结构", f"{r.iloc[-1]:.2f}（10 天内最高 {mx10:.2f}）", "✅", "恐慌退潮：检验过最可靠的见底信号")
        else:
            row(rows, "恐慌", "VIX/VIX3M 期限结构", f"{r.iloc[-1]:.2f}", "➖", "正常")
    if "VIX" in v:
        p = (v["VIX"].tail(252).rank(pct=True).iloc[-1]) * 100
        row(rows, "恐慌", "VIX", f"{x['VIX']:.1f}（1 年分位 {p:.0f}%）",
            "✅" if 20 <= p <= 85 and v["VIX"].iloc[-20:].max() > x["VIX"] * 1.2 else "⚠️" if p < 10 else "➖",
            "从高位回落" if v["VIX"].iloc[-20:].max() > x["VIX"] * 1.2 else ("极度自满" if p < 10 else ""))
    if "SKEW" in v:
        p = (v["SKEW"].tail(252).rank(pct=True).iloc[-1]) * 100
        row(rows, "恐慌", "SKEW 尾部风险", f"{x['SKEW']:.0f}（1 年分位 {p:.0f}%）", "⚠️" if p > 85 else "➖",
            "机构在买深度虚值看跌" if p > 85 else "")

    # ---- 情绪 ----
    try:
        a = pd.read_csv(ROOT / "data" / "aaii.csv", parse_dates=["week_ending"]).sort_values("week_ending")
        last, spread = a.iloc[-1], a["bullish"] - a["bearish"]
        worst = a["bearish"].tail(8).max()
        j = "⚠️" if last["bullish"] > 50 else "✅" if worst > 45 and spread.iloc[-1] > spread.tail(8).min() + 10 else "➖"
        row(rows, "情绪", "AAII 散户", f"看多 {last['bullish']:.1f}% / 看空 {last['bearish']:.1f}%（{last['week_ending']:%m-%d}）", j,
            "极度悲观之后回暖" if j == "✅" else ("散户过热" if j == "⚠️" else ""))
    except Exception:  # noqa: BLE001
        row(rows, "情绪", "AAII 散户", "无数据", "➖", "每周四手动更新 data/aaii.csv")

    # ---- 价格与广度 ----
    ma200 = spy.rolling(200).mean()
    hi = spy.rolling(252, min_periods=200).max()
    low60 = spy.iloc[-60:].min()
    low_day = spy.iloc[-60:].idxmin()
    row(rows, "价格", "SPY vs 200 日线", f"{spy.iloc[-1]:.2f} vs {ma200.iloc[-1]:.2f}（{spy.iloc[-1] / ma200.iloc[-1] - 1:+.1%}）",
        "✅" if spy.iloc[-1] > ma200.iloc[-1] else "⚠️")
    row(rows, "价格", "近 60 天低点", f"{low60:.2f}（{low_day:%m-%d}），现价高出 {spy.iloc[-1] / low60 - 1:+.1%}",
        "✅" if spy.iloc[-1] / low60 - 1 > 0.03 and (spy.index[-1] - low_day).days > 5 else "➖", "低点没被跌破" if spy.iloc[-1] > low60 else "")
    row(rows, "价格", "离 52 周高点", f"{spy.iloc[-1] / hi.iloc[-1] - 1:+.1%}（高点 {hi.iloc[-1]:.2f}）", "➖")
    a50 = (c > c.rolling(50).mean()).where(c.notna()).mean(axis=1) * 100
    a200 = (c > c.rolling(200).mean()).where(c.notna()).mean(axis=1) * 100
    row(rows, "广度", "站上 50 日线的股票", f"{a50.iloc[-1]:.0f}%（60 天最低 {a50.iloc[-60:].min():.0f}%）",
        "✅" if a50.iloc[-1] > 50 and a50.iloc[-60:].min() < 35 else "⚠️" if a50.iloc[-1] < 30 else "➖")
    row(rows, "广度", "站上 200 日线的股票", f"{a200.iloc[-1]:.0f}%", "✅" if a200.iloc[-1] > 55 else "⚠️" if a200.iloc[-1] < 40 else "➖")
    ret = spy.pct_change()
    dist = int(((ret <= -0.002) & (vol > vol.shift(1))).iloc[-25:].sum())
    row(rows, "广度", "派发日（25 天）", f"{dist} 个", "⚠️" if dist >= 5 else "➖", "上方有卖压" if dist >= 5 else "")
    i0 = spy.index.get_loc(low_day)
    seg = spy.iloc[i0:]
    ftd = [d for k, d in enumerate(seg.index) if 4 <= k <= 15 and ret.loc[d] >= 0.012 and vol.loc[d] > vol.shift(1).loc[d]]
    row(rows, "价格", "欧奈尔追盘日", f"{ftd[0]:%m-%d}" if ftd else "低点后还没出现", "✅" if ftd else "➖",
        "反弹获得确认" if ftd else "确认还差这一步")
    nh = (c >= c.rolling(252, min_periods=200).max()).sum(axis=1)
    nl_ = (c <= c.rolling(252, min_periods=200).min()).sum(axis=1)
    row(rows, "广度", "52 周新高 − 新低", f"{int(nh.iloc[-1])} − {int(nl_.iloc[-1])}", "✅" if nh.iloc[-1] > nl_.iloc[-1] else "⚠️")

    # ---- 资金与宏观 ----
    try:
        liq = fd.liquidity((pd.Timestamp.today() - pd.Timedelta(days=400)).strftime("%Y-%m-%d"))["净流动性"]
        d13 = liq.diff(13).iloc[-1]
        row(rows, "宏观", "美联储净流动性（13 周）", f"{d13:+,.0f} 十亿美元", "✅" if d13 > 0 else "⚠️")
    except Exception as e:  # noqa: BLE001
        row(rows, "宏观", "美联储净流动性", f"取不到：{str(e)[:40]}", "➖")
    try:
        hy = load_fred("BAMLH0A0HYM2", st).dropna()
        ch = hy.iloc[-1] - hy.iloc[-21]
        row(rows, "宏观", "高收益债利差", f"{hy.iloc[-1]:.2f}%（20 天 {ch:+.2f}）", "⚠️" if ch > 0.4 else "✅" if ch < -0.2 else "➖")
    except Exception:  # noqa: BLE001
        pass

    ok = sum(r[3] == "✅" for r in rows)
    bad = sum(r[3] == "⚠️" for r in rows)
    n = len(rows)
    if ok >= bad + 5:
        verdict = "偏多：底部结构成立，回调到 200 日线附近是机会，跌破近 60 天低点才算看错"
    elif bad >= ok + 3:
        verdict = "偏空：风险大于机会，降低仓位，等恐慌退潮信号"
    else:
        verdict = "中性：多空拉锯，区间操作，等方向确认"
    L = [f"# 大盘评分卡 · {spy.index[-1]:%Y-%m-%d}", "",
         f"**结论：{n} 项里 ✅ {ok} 项、⚠️ {bad} 项 → {verdict}**", "",
         f"关键价位：200 日线 **{ma200.iloc[-1]:.1f}**（连续 3 天收在下方 = 转弱）· 近 60 天低点 **{low60:.1f}**（跌破 = 底部失败）· "
         f"52 周高点 **{hi.iloc[-1]:.1f}**", "",
         "| 类别 | 指标 | 现在 | 判断 | 说明 |", "|---|---|---|:-:|---|"]
    L += [f"| {a} | {b} | {c_} | {d} | {e} |" for a, b, c_, d, e in rows]
    try:  # 共振（观察，不计入上面的 ✅/⚠️ 计数）
        rz = json.loads((ROOT / "data" / "w3data" / "latest.json").read_text(encoding="utf-8")).get("共振", {})
        if rz.get("看多") is not None:
            L += ["", f"**多信号共振（观察，未计分）**：看多 {rz['看多']}/6、风险 {rz['风险']}/4 —— "
                  + "、".join(k for k, v in rz["明细"].items() if v == 1)]
    except Exception:  # noqa: BLE001
        pass
    L += ["", "✅ 支持底部/上涨 · ⚠️ 偏顶部/风险 · ➖ 中性。检验过可靠的只有恐慌退潮（见底）；顶部类信号历史上预测力弱，主要用来控制风险。",
          "AAII 每周四更新 data/aaii.csv。不构成投资建议。"]
    text = "\n".join(L) + "\n"
    (ROOT / "shared" / "大盘评分.md").write_text(text, encoding="utf-8")
    from quant_lab import signals as sg
    direction = "多" if ok >= bad + 5 else "空" if bad >= ok + 3 else "中性"
    sg.write("大盘评分卡", [{"代码": "SPY", "方向": direction, "强度": int(min(100, max(0, 50 + 5 * (ok - bad)))),
                           "止损": round(float(ma200.iloc[-1]), 2), "状态": "观察"}], spy.index[-1])
    print(text)


if __name__ == "__main__":
    main()
