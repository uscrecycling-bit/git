"""读 shared/监测价位.csv，检查最新收盘是否突破 / 跌破，写 shared/提醒.md，并可推送 Discord。

规则：
- 上破：前一天收盘 ≤ 价位，今天收盘 > 价位 → 触发；已在上方则标“仍在上方”
- 下破：前一天收盘 ≥ 价位，今天收盘 < 价位 → 触发；已在下方则标“仍在下方”
- 距离价位 1% 以内 → 标“接近”
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def check(levels: pd.DataFrame, closes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in levels.iterrows():
        tk, lv, way = r["代码"], float(r["价位"]), r["方向"]
        if tk not in closes or closes[tk].dropna().shape[0] < 2:
            rows.append({**r, "状态": "无数据", "收盘": None, "距离": None})
            continue
        s = closes[tk].dropna()
        prev, now = float(s.iloc[-2]), float(s.iloc[-1])
        dist = now / lv - 1
        if way == "上破":
            st = "🔔 今日上破" if prev <= lv < now else ("仍在上方" if now > lv else ("接近" if dist > -0.01 else "未到"))
        else:
            st = "🔔 今日跌破" if prev >= lv > now else ("仍在下方" if now < lv else ("接近" if dist < 0.01 else "未到"))
        rows.append({**r, "状态": st, "收盘": now, "距离": dist})
    return pd.DataFrame(rows)


def render(res: pd.DataFrame, date) -> str:
    lines = [f"# 价位提醒 · 数据截至 {date}", "", "（自动生成，勿手改；价位在 `监测价位.csv` 里维护）", ""]
    hits = res[res["状态"].str.startswith("🔔") | (res["状态"] == "接近")]
    lines.append("## 今日触发 / 接近")
    if hits.empty:
        lines.append("- 无")
    for _, r in hits.iterrows():
        lines.append(f"- **{r['代码']}** {r['状态']} {r['价位']}（收盘 {r['收盘']:.2f}，{r['距离']:+.1%}）：{r['说明']}")
    lines += ["", "## 全部价位", "| 代码 | 价位 | 方向 | 收盘 | 距离 | 状态 |", "|---|---:|---|---:|---:|---|"]
    for _, r in res.iterrows():
        c = "—" if r["收盘"] is None else f"{r['收盘']:.2f}"
        d = "—" if r["距离"] is None else f"{r['距离']:+.1%}"
        lines.append(f"| {r['代码']} | {r['价位']} | {r['方向']} | {c} | {d} | {r['状态']} |")
    return "\n".join(lines) + "\n"


def main():
    import yfinance as yf
    from quant_lab.notify import send_discord

    levels = pd.read_csv(ROOT / "shared" / "监测价位.csv")
    tks = sorted(levels["代码"].unique())
    px = yf.download(tks, period="10d", auto_adjust=False, progress=False)["Close"]
    if isinstance(px, pd.Series):
        px = px.to_frame(tks[0])
    res = check(levels, px)
    date = px.index[-1].date()
    text = render(res, date)
    (ROOT / "shared" / "提醒.md").write_text(text, encoding="utf-8")
    print(text)
    hits = res[res["状态"].str.startswith("🔔")]
    if len(hits):
        msg = f"价位提醒 {date}\n" + "\n".join(f"{r['代码']} {r['状态']} {r['价位']}（收盘 {r['收盘']:.2f}）{r['说明']}" for _, r in hits.iterrows())
        send_discord(msg, dry_run=not os.environ.get("DISCORD_WEBHOOK_URL"))


if __name__ == "__main__":
    main()
