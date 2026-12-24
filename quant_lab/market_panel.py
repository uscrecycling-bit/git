"""大盘三指数（SPY、QQQ、IWM）未来 20 个交易日的看多 / 震荡 / 看空概率，加影响大盘的因素。观察，0 票，不改仓位规则。

只用仓库里的派生数据，三个指数同一算法：先用过去 5/20/60 日波动和 VIX 预测未来波动，再套历史收益形状（quant_lab/prob_table.py）。
不含方向判断。美债等因素只列读数，不进模型：2016 年以来 10 年期利率 20 日变化分 5 档，之后上涨率看不出规律。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant_lab import prob_table as pt

INDEXES = ("SPY", "QQQ", "IWM")
START = 500


def _csv(root: Path, rel: str) -> pd.DataFrame:
    return pd.read_csv(root / rel, index_col=0, parse_dates=True)


def vol_forecast(px: pd.DataFrame, vix: pd.Series) -> tuple[pd.Series, pd.Series]:
    """（预测的 20 日年化波动, 20 日收益标签）。每季度重训，训练标签隔离 42 天。"""
    r = np.log(px["Close"]).diff()
    x = pd.DataFrame({n: np.log(r.rolling(n).std() * 252 ** .5) for n in (5, 20, 60)})
    x["vix"] = np.log(vix.reindex(px.index).ffill(limit=5) / 100)
    y = np.log(r[::-1].rolling(20).std()[::-1].shift(-1) * 252 ** .5)
    ret = px["Open"].shift(-21) / px["Open"].shift(-1) - 1
    a = np.c_[np.ones(len(x)), x.to_numpy()]
    good, out = np.isfinite(a).all(1), np.full(len(x), np.nan)
    q = px.index.to_period("Q")
    for p in q.unique():
        now = np.flatnonzero(q == p)
        tr = np.arange(max(0, now[0] - pt.GAP))
        tr = tr[good[tr] & np.isfinite(y.to_numpy()[tr])]
        if len(tr) < START:
            continue
        w = np.linalg.lstsq(a[tr], y.to_numpy()[tr], rcond=None)[0]
        out[now] = np.where(good[now], np.exp(a[now] @ w), np.nan)
    return pd.Series(out, px.index), ret


def skill(vol: pd.Series, ret: pd.Series, reps: int = 1000) -> dict:
    """样本外技能分（1 − 模型误差 ÷ 历史平均误差）和按季度分块的单侧 99% 下限。"""
    ok = vol.notna()
    vol, ret = vol[ok], ret[ok]
    m, b, idx = [], [], []
    for i in range(700 + pt.GAP, len(vol)):
        if np.isfinite(ret.iloc[i]):
            p, q = pt.table(ret.iloc[:i + 1], vol.iloc[:i + 1], vol.iloc[i])
            hit = np.histogram([ret.iloc[i]], pt.EDGES)[0][None]
            m.append(pt.rps(p[None], hit)[0])
            b.append(pt.rps(q[None], hit)[0])
            idx.append(vol.index[i])
    if not m:
        return {"n": 0}
    m, b = np.array(m), np.array(b)
    blocks = list(pd.Series(range(len(m))).groupby(pd.DatetimeIndex(idx).to_period("Q").astype(str)).apply(np.array))
    rng = np.random.default_rng(0)
    boot = [1 - m[k].mean() / b[k].mean() for k in (np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))]) for _ in range(reps))]
    return {"n": len(m), "start": str(idx[0].date()), "skill": 1 - m.mean() / b.mean(), "lo": float(np.percentile(boot, 1))}


def grade(s: dict) -> str:
    if not s["n"]:
        return "样本不足"
    return ("✅ 比历史平均准" if s["lo"] > 0 else "🟡 可能略准" if s["skill"] > 0 else "⚪ 无效") + f"（{s['skill']:+.1%}）"


def index_rows(root: Path) -> list[dict]:
    vix = _csv(root, "data/macro/vix_family_long.csv")["VIX"].dropna()
    rows = []
    for t in INDEXES:
        px = _csv(root, f"data/kline/{t}.csv")
        vol, ret = vol_forecast(px, vix)
        c, now = px["Close"], vol.iloc[-1]
        row = {"代码": t, "日期": px.index[-1], "收盘": float(c.iloc[-1]), "均线": {n: float(c.iloc[-1] / c.tail(n).mean() - 1) for n in (20, 50, 200)}}
        if np.isfinite(now):
            keep = vol.notna()
            p, b = pt.table(ret[keep], vol[keep], now)
            row |= {"波动": float(now), "p": p, "b": b, "skill": skill(vol, ret), "ret": ret}
        rows.append(row)
    return rows


def factors(root: Path) -> list[tuple[str, str, str, str]]:
    """（层级, 因素, 读数, 数据日期）。读不到的写“未读到”，不补造。"""
    out = []

    def add(tier, name, fn):
        try:
            text, day = fn()
        except (OSError, KeyError, ValueError, IndexError, TypeError):
            text, day = "未读到", "—"
        out.append((tier, name, text, day))

    def series(rel, col, fmt, n=20, unit=""):
        def get():
            s = _csv(root, rel)[col].dropna()
            return f"{fmt.format(s.iloc[-1])}{unit}，{n} 个交易日 {s.iloc[-1] - s.iloc[-1 - n]:+.2f}", str(s.index[-1].date())
        return get

    def liquidity():
        d = _csv(root, "data/macro/net_liquidity.csv").iloc[-1]
        return f"{d['净流动性']:,.0f} 十亿美元，4 周 {d['4周变化']:+.0f}，13 周 {d['13周变化']:+.0f}", str(d.name.date())

    def breadth():
        d = json.loads((root / "data/w3data/latest.json").read_text(encoding="utf-8"))
        return f"{d['广度']['站上200日比例']:.0%} 站上 200 日线，McClellan {d['广度']['振荡器']:+.3f}", d["日期"]

    def fear_greed():
        d = json.loads((root / "data/fear_greed/market_v3.json").read_text(encoding="utf-8"))
        v = float(d["score"])
        name = next(n for top, n in ((25, "极度恐惧"), (45, "恐惧"), (55, "中性"), (75, "贪婪"), (101, "极度贪婪")) if v <= top)
        return f"{v:.0f}，{name}", str(d["as_of"])[:10]

    def dix():
        s = _csv(root, "data/dix/history.csv")["ratio"].dropna()
        return f"{s.iloc[-1]:.1%}，20 日平均 {s.tail(20).mean():.1%}", str(s.index[-1].date())

    def short(code):
        def get():
            d = _csv(root, f"data/finra_short/{code}.csv")
            s = d["short"] / d["total"]
            return f"{s.iloc[-1]:.1%}，20 日平均 {s.tail(20).mean():.1%}", str(s.index[-1].date())
        return get
    macro = "data/macro/fred_long.csv"
    add("主要看", "恐惧贪婪（自算，0–100）", fear_greed)
    add("主要看", "美债 10 年期（%）", series(macro, "10年美债", "{:.2f}"))
    add("主要看", "美债 10 年 − 2 年（百分点）", series(macro, "10Y减2Y利差", "{:.2f}"))
    add("主要看", "VIX", series("data/macro/vix_family_long.csv", "VIX", "{:.1f}"))
    add("主要看", "净流动性", liquidity)
    add("主要看", "市场广度", breadth)
    add("当警报", "高收益债利差（%）", series("data/macro/credit_spread.csv", "高收益利差", "{:.2f}"))
    add("只记录", "卖空成交占比：标普成分股场外", dix)
    for code in INDEXES:
        add("只记录", f"卖空成交占比：{code}", short(code))
    add("只记录", "美元指数（广义）", series("data/macro/dollar_rates.csv", "美元指数", "{:.1f}"))
    return out


def render(rows: list[dict], facts, scores: dict, events: list[str]) -> list[str]:
    L = ["## 三大指数：看多 / 震荡 / 看空（未来 20 个交易日，从下一个开盘起）", "",
         "| 指数 | 收盘 | 离 20 / 50 / 200 日线 | 看多（涨 >2%） | 震荡（±2%） | 看空（跌 >2%） | 跌 >5% | 预测波动 | 样本外成绩 |",
         "|---|---:|---|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        ma = " / ".join(f"{v:+.1%}" for v in r["均线"].values())
        if "p" not in r:
            L.append(f"| {r['代码']} | {r['收盘']:.2f} | {ma} | 未算出 | | | | | |")
            continue
        p, b = r["p"], r["b"]
        cell = lambda k: f"{p[k].sum():.0%}（平均 {b[k].sum():.0%}）"  # noqa: E731
        L.append(f"| {r['代码']} | {r['收盘']:.2f} | {ma} | {cell([3, 4])} | {cell([2])} | {cell([0, 1])} | {cell([0])} | {r['波动']:.0%} | {grade(r['skill'])} |")
    L += ["", f"数据截至 {max(r['日期'] for r in rows):%Y-%m-%d}。概率 = 历史收益形状 × 预测波动，**不含方向判断**；成绩评的是整张概率表，不代表能判断涨跌，平静期容易低估大跌。SPY 的预测波动和下面“今天的预测”算法不同，数值会有差别。"]
    done = [f"{t} {s['n']} 天、技能分 {s['skill']:+.1%}" for t, s in scores.items() if s["n"]]
    L += [f"上线后对答案：{'；'.join(done) if done else '还没有到期的预测'}（每天存 `data/forecast/prob_log.csv`，存后不改）。", "",
          "## 影响大盘的因素（只列读数，不进模型，不自动改仓位）", "", "| 层级 | 因素 | 读数 | 数据日期 |", "|---|---|---|---|",
          *[f"| {a} | {n} | {v} | {d} |" for a, n, v, d in facts], "",
          "重点：SPY 看盈利、流动性、广度；QQQ 看美债利率、大科技盈利；IWM 看利率、信用利差、经济强弱。油价、关税和地缘只在有事件时记录。",
          "恐惧贪婪 ≤25 时，之后 20 日上涨率没有更高，但平均涨幅更大（2016 年起，📐）：适合分批，不适合一次买满。卖空成交占比多含做市交易，不等于有人看空，也不是空头持仓；没有稳定预测力。",
          f"宏观日期（不猜结果，公布前后波动可能变大）：{'；'.join(events) or '35 天内没有'}。", ""]
    return L


def build(root: Path, events: list[str], save: bool = True) -> list[str]:
    rows = index_rows(root)
    path, scores = root / "data" / "forecast" / "prob_log.csv", {}
    for r in rows:
        if "p" in r and save:
            scores[r["代码"]] = pt.score(pt.record(path, r["日期"], r["代码"], r["收盘"], r["p"], r["b"]), r["代码"], r["ret"])
    return render(rows, factors(root), scores, events)
