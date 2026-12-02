"""每日成交量监控：找出成交量明显异常的股票。

对每只股票，用最近一个交易日和之前 N 天比较（不含当天，避免自己和自己比）：
- 量比 = 当天成交量 / 过去 N 天平均成交量
- 成交额 = 收盘价 × 成交量
- 涨跌幅
再按量比分类：放量上涨、放量下跌、放量平盘、缩量。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def volume_snapshot(prices: dict[str, pd.DataFrame], lookback: int = 20) -> pd.DataFrame:
    rows = []
    for tk, px in prices.items():
        px = px.dropna(subset=["Close", "Volume"])
        if len(px) < lookback + 1:
            continue
        today = px.iloc[-1]
        hist = px["Volume"].iloc[-lookback - 1 : -1]
        avg = hist.mean()
        prev_close = px["Close"].iloc[-2]
        rows.append({
            "代码": tk,
            "日期": px.index[-1].date(),
            "收盘价": today["Close"],
            "涨跌幅": today["Close"] / prev_close - 1,
            "成交量": today["Volume"],
            f"{lookback}日均量": avg,
            "量比": today["Volume"] / avg if avg > 0 else np.nan,
            "量的Z值": (today["Volume"] - avg) / hist.std() if hist.std() > 0 else np.nan,
            "成交额(百万美元)": today["Close"] * today["Volume"] / 1e6,
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values("量比", ascending=False).reset_index(drop=True)


def classify(row, high: float = 2.0, low: float = 0.5, flat: float = 0.005) -> str:
    r, chg = row["量比"], row["涨跌幅"]
    if pd.isna(r):
        return ""
    if r >= high:
        if chg > flat:
            return "放量上涨"
        if chg < -flat:
            return "放量下跌"
        return "放量平盘"
    if r <= low:
        return "缩量"
    return ""


def flag(snapshot: pd.DataFrame, high: float = 2.0, low: float = 0.5) -> pd.DataFrame:
    if snapshot.empty:
        return snapshot
    out = snapshot.copy()
    out["信号"] = out.apply(classify, axis=1, high=high, low=low)
    return out


def to_markdown(table: pd.DataFrame, lookback: int = 20) -> str:
    """生成日报（Markdown 格式，GitHub 上能直接看）。"""
    if table.empty:
        return "# 成交量日报\n\n没有拿到数据。\n"
    date = table["日期"].max()
    alerts = table[table["信号"] != ""]
    lines = [f"# 成交量日报 {date}", ""]
    if alerts.empty:
        lines += ["今天没有成交量异常的股票。", ""]
    else:
        lines += [f"## 异常（{len(alerts)} 只）", ""]
        for _, r in alerts.iterrows():
            lines.append(f"- **{r['代码']}** {r['信号']}：量比 {r['量比']:.1f}，涨跌 {r['涨跌幅']:+.2%}")
        lines.append("")
    lines += ["## 全部", "", f"| 代码 | 收盘价 | 涨跌幅 | 成交量 | {lookback}日均量 | 量比 | 成交额(百万) | 信号 |",
              "|---|---:|---:|---:|---:|---:|---:|---|"]
    for _, r in table.iterrows():
        lines.append(
            f"| {r['代码']} | {r['收盘价']:.2f} | {r['涨跌幅']:+.2%} | {r['成交量']:,.0f} | "
            f"{r[f'{lookback}日均量']:,.0f} | {r['量比']:.2f} | {r['成交额(百万美元)']:,.0f} | {r['信号']} |"
        )
    lines += ["", "量比 = 当天成交量 ÷ 之前 20 个交易日平均成交量。量比 ≥ 2 算放量，≤ 0.5 算缩量。",
              "", "*仅供学习，不构成投资建议。*", ""]
    return "\n".join(lines)


def discord_message(table: pd.DataFrame) -> str:
    alerts = table[table["信号"] != ""] if not table.empty else table
    if table.empty:
        return "成交量日报：没有拿到数据"
    date = table["日期"].max()
    if alerts.empty:
        return f"📊 {date} 成交量日报：没有异常"
    body = "\n".join(f"{r['代码']} {r['信号']} 量比{r['量比']:.1f} {r['涨跌幅']:+.1%}" for _, r in alerts.iterrows())
    return f"📊 {date} 成交量异常 {len(alerts)} 只\n{body}"
