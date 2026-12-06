"""交易操作台：读 shared/交易计划.csv，按收盘数据给每条计划出技术信号 → shared/操作台.md + data/signals/交易计划.csv。
只发信号、不下单；仓位是占总资金的百分比建议（按单笔风险和止损距离算，乘大盘闸门）。不构成投资建议。"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd

from quant_lab import finnhub
from quant_lab import plans as pl
from quant_lab import signals as sg
from quant_lab.pro_model import download_prices

plans = pd.read_csv(ROOT / "shared" / "交易计划.csv", dtype=str).fillna("")
plans = plans[~plans["状态"].isin(["已结束", "取消"])]
tks = sorted(set(plans["代码"]) | {"SPY"})
start = (pd.Timestamp.today() - pd.Timedelta(days=420)).strftime("%Y-%m-%d")
px = download_prices(tks, start)
if "High" not in px:  # 某些数据源只给 Open/Close：用雅虎补 High/Low
    import yfinance as yf
    raw = yf.download(tks, start=start, auto_adjust=True, progress=False)
    px = {k: raw[k] for k in ("Open", "High", "Low", "Close", "Volume")}


def frame(t):
    return pd.DataFrame({k: px[k][t] for k in ("Open", "High", "Low", "Close", "Volume")}).dropna()


spy = frame("SPY")
spy_st = pl.tech_state(spy)
gate = 1.0 if spy_st["收盘"] > spy_st["MA200"] else 0.5
day = spy.index[-1]

rows, sig = [], []
for _, p in plans.iterrows():
    try:
        st = pl.tech_state(frame(p["代码"]))
    except Exception as e:  # noqa: BLE001
        rows.append({"代码": p["代码"], "方案": p["方案"], "信号": f"取数失败：{e}"})
        continue
    r = pl.evaluate(p.to_dict(), st, gate)
    rows.append(r)
    if r["信号"] in ("买入信号", "止损/失效", "减仓（目标1）", "减仓（目标2）"):
        row = {"代码": r["代码"], "方向": "多" if r["信号"] == "买入信号" else "中性",
               "强度": 60 if r["信号"] == "买入信号" else 0, "止损": r["止损"], "状态": "观察"}
        if str(p.get("来源", "")).strip():  # 群友 / 其他 AI 的计划：按来源单独记成绩（真人计划不进公开库，见私人库）
            row["模型"] = f"{str(p['来源']).strip()}判断"
        sig.append(row)
sg.write("交易计划", sig, day)

icon = {"买入信号": "🟢", "止损/失效": "🔴", "减仓（目标1）": "🟡", "减仓（目标2）": "🟡",
        "进入区间，等确认": "🔵", "突破待放量": "🔵", "接近": "⚪"}
L = [f"# 操作台（{day:%Y-%m-%d} 收盘）", "",
     f"**大盘闸门**：SPY {spy_st['收盘']:.2f}，200 日线 {spy_st['MA200']:.2f} → "
     f"{'在上方，仓位系数 1.0' if gate == 1 else '在下方，仓位系数 0.5（建议仓位减半）'}", "",
     "| | 代码 | 方案 | 信号 | 收盘 | 依据 | 建议仓位 | RSI | 量比 |", "|---|---|---|---|---|---|---|---|---|"]
for r in sorted(rows, key=lambda x: list(icon).index(x.get("信号")) if x.get("信号") in icon else 99):
    pos = f"{r['建议仓位%']}%" if r.get("建议仓位%") else ""
    L.append(f"| {icon.get(r.get('信号'), '')} | {r.get('代码')} | {r.get('方案')} | {r.get('信号')} | {r.get('收盘', '')} | "
             f"{r.get('依据', '')} | {pos} | {r.get('RSI', '')} | {r.get('量比', '')} |")
client = finnhub.Client()
if client.token:
    warnings, unavailable = [], []
    today = pd.Timestamp.now(tz="America/New_York").date()
    for ticker in sorted(set(plans["代码"]) - {"SPY", "QQQ"}):
        try:
            note = finnhub.earnings_warning(client.next_earnings(ticker, today, horizon=3))
        except (finnhub.FinnhubError, TypeError, AttributeError):
            unavailable.append(ticker)
            continue
        if note:
            warnings.append(f"- {ticker} {note}")
    if warnings or unavailable:
        L += ["", "## 财报风险（观察）", *warnings]
        if unavailable:
            L.append("- Finnhub 财报日历缺数据 " + "、".join(unavailable))

L += ["", "说明：",
      "- 计划写在 `shared/交易计划.csv`（任何人/AI 可追加；状态填 已结束/取消 即停止监控）。",
      "- 信号只看收盘：突破要放量（量比≥1.5）；回踩要确认（阳线收回 / 长下影 / RSI 低位拐头）；跌破止损即失效。",
      "- 建议仓位 = 单笔风险% ÷ 止损距离%，乘大盘闸门，上限 25%（占总资金）。",
      "- 状态：**观察**——计划规则还没经过历史检验；只发信号，不下单。不构成投资建议。"]
(ROOT / "shared" / "操作台.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
