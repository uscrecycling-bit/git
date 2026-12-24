"""SPY 未来 20 个交易日收益的五档概率：历史标准化收益 × 当前预测波动。

- z = 过去每天的（20 日收益 ÷ 当时预测的 20 日波动）；今天的分布 = z × 今天的预测波动。没有加入任何方向判断。
- 只用已到期的标签（隔离 42 个交易日）。收益从下一个开盘算到第 21 个开盘。
- 2026-12-24 样本外检验（2014-12 至 2026-11，2991 天，按季度分块自助）：RPS 技能分 +4.8%，单侧 99% 下限 +1.3%，
  2015–19、2020–22、2023–26 三段点估计都为正。单看涨或横盘只接近显著；单看下跌没有增量，平静期低估大跌（预测 1%，实际 7%）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

EDGES = [-np.inf, -0.05, -0.02, 0.02, 0.05, np.inf]
NAMES = ["跌超5%", "跌2-5%", "横盘2%内", "涨2-5%", "涨超5%"]
GAP = 42
H = 20


def table(ret: pd.Series, vol: pd.Series, vol_now: float) -> tuple[np.ndarray, np.ndarray]:
    """（模型概率, 历史平均）。ret、vol 按日期对齐，只传截至今天的行。"""
    scale = np.sqrt(H / 252)
    r, z = ret.iloc[:-GAP].dropna(), (ret / (vol * scale)).iloc[:-GAP].dropna()
    if len(z) < 700:
        raise ValueError("到期样本不足")
    cut = lambda x: np.histogram(np.clip(x, -0.99, 9), EDGES)[0] / len(x)  # noqa: E731
    return cut(z.to_numpy() * vol_now * scale), cut(r.to_numpy())


def rps(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """分档概率误差，越小越好。"""
    return ((np.cumsum(p, 1) - np.cumsum(y, 1))[:, :-1] ** 2).sum(1)


def record(path: Path, day, close: float, p: np.ndarray, b: np.ndarray) -> pd.DataFrame:
    """每天存一行，已有的日期不改，免得事后修饰。"""
    row = {"日期": str(pd.Timestamp(day).date()), "收盘": round(close, 2), **{f"预测_{n}": round(float(v), 4) for n, v in zip(NAMES, p, strict=True)},
           **{f"平均_{n}": round(float(v), 4) for n, v in zip(NAMES, b, strict=True)}}
    old = pd.read_csv(path) if path.is_file() else pd.DataFrame()
    if old.empty or row["日期"] not in set(old["日期"]):
        old = pd.concat([old, pd.DataFrame([row])], ignore_index=True).sort_values("日期")
        path.parent.mkdir(parents=True, exist_ok=True)
        old.to_csv(path, index=False)
    return old


def score(log: pd.DataFrame, ret: pd.Series) -> dict:
    """已到期的预测对答案。相邻日期的 20 日窗口重叠，独立窗口数约 = 天数 ÷ 20。"""
    d = log.set_index(pd.to_datetime(log["日期"]))
    y = ret.reindex(d.index)
    d, y = d[y.notna()], y[y.notna()]
    if d.empty:
        return {"n": 0}
    hit = np.array([np.histogram([v], EDGES)[0] for v in y])
    a, b = rps(d[[f"预测_{n}" for n in NAMES]].to_numpy(), hit), rps(d[[f"平均_{n}" for n in NAMES]].to_numpy(), hit)
    return {"n": len(d), "windows": max(1, len(d) // H), "skill": 1 - a.mean() / b.mean() if b.mean() else 0.0}


def lines(p: np.ndarray, b: np.ndarray, close: float, s: dict, events: list[str]) -> list[str]:
    """填进现有“今天的预测”一节：看多 / 震荡 / 看空三种情景的概率。"""
    rows = [("看多", "涨超过 2%", p[3] + p[4], b[3] + b[4], f"高于 {close * 1.02:.0f}"),
            ("震荡", "涨跌 2% 以内", p[2], b[2], f"{close * .98:.0f}–{close * 1.02:.0f}"),
            ("看空", "跌超过 2%", p[0] + p[1], b[0] + b[1], f"低于 {close * .98:.0f}")]
    done = f"已到期 {s['n']} 天（约 {s['windows']} 个独立窗口），技能分 {s['skill']:+.1%}（>0 = 比历史平均准）" if s["n"] else "还没有到期的预测"
    out = ["", "| 情景 | 20 个交易日后 | 概率 | 历史平均 | SPY 大约位置 |", "|---|---|---:|---:|---|",
           *[f"| {n} | {d} | {x:.0%} | {y:.0%} | {lv} |" for n, d, x, y, lv in rows], "",
           f"其中涨超过 5%：{p[4]:.0%}（平均 {b[4]:.0%}）；跌超过 5%：{p[0]:.0%}（平均 {b[0]:.0%}，按到期价算，和上面“期间最低跌超 5%”口径不同）。", "",
           "算法：历史收益形状 × 今天预测的波动，不含方向判断。样本外（2014-12 至 2026-11）整张表比历史平均准（技能分 +4.8%）；"
           "**单看“看空”没有证明更准，平静期容易低估大跌**，不能当保底。",
           f"上线后对答案：{done}。每天的预测存 `data/forecast/prob_log.csv`，存后不改。"]
    if events:
        out += ["", f"宏观日期（只列时间，不猜结果；公布前后波动可能变大）：{'；'.join(events)}。"]
    return out


def macro_events(up: dict, today, days: int = 35) -> list[str]:
    """economic_calendar.upcoming 的结果 → 文字；没读到的写“未读到”。"""
    out, t0 = [], pd.Timestamp(today)
    for name, label in (("非农就业", "非农就业"), ("CPI", "CPI"), ("FOMC", "美联储议息（末日）")):
        e = up.get(name) or {}
        if not e.get("date"):
            out.append((pd.Timestamp.max, f"{label} 未读到"))
        elif 0 <= (pd.Timestamp(e["date"]) - t0).days <= days:
            out.append((pd.Timestamp(e["date"]), f"{e['date']}{' ' + e['time_et'] if e.get('time_et') else ''} {label}"))
    return [x for _, x in sorted(out)]
