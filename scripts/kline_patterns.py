"""K 线（蜡烛图）导出 + 形态识别 + 历史统计。

输出：
- data/kline/<代码>.csv   最近 160 个交易日 日 K（开高低收量），给图表用
- shared/K线形态.md       今日各标的出现的形态 + 每种形态的历史表现（观察，零票）

历史统计口径（统一公平标准）：形态在收盘确认 → 次日开盘入场 → 持有 5 / 20 个交易日收盘，
扣 0.10% 单边成本，与同标的同期全部日子的基准比较。样本是关注池 3 年，未分发现/验证期，只作观察。
不构成投资建议。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import alpaca_data as ad  # noqa: E402

WATCH = ["SPY", "QQQ", "IWM", "NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA", "AMD", "AVGO",
         "MU", "TSM", "PLTR", "COIN", "MSTR", "NFLX", "ORCL", "SMH"]
COST = 0.001


def patterns(df: pd.DataFrame) -> pd.DataFrame:
    """每天是否出现各形态（只用当天及之前的 K 线）。"""
    o, h, l, c = df["Open"], df["High"], df["Low"], df["Close"]
    body = (c - o).abs()
    rng = (h - l).replace(0, np.nan)
    upper = h - pd.concat([o, c], axis=1).max(axis=1)
    lower = pd.concat([o, c], axis=1).min(axis=1) - l
    down5 = c < c.shift(5)            # 之前 5 天在跌
    up5 = c > c.shift(5)
    po, pc = o.shift(1), c.shift(1)
    pbody = (pc - po).abs()
    avg_body = body.rolling(20).mean()
    vol_up = df["Volume"] > df["Volume"].rolling(20).mean()
    p = pd.DataFrame(index=df.index)
    p["锤子线"] = down5 & (lower >= 2 * body) & (upper <= body) & (body / rng < 0.35)
    p["上吊线"] = up5 & (lower >= 2 * body) & (upper <= body) & (body / rng < 0.35)
    p["射击之星"] = up5 & (upper >= 2 * body) & (lower <= body) & (body / rng < 0.35)
    p["倒锤子"] = down5 & (upper >= 2 * body) & (lower <= body) & (body / rng < 0.35)
    p["看涨吞没"] = down5 & (pc < po) & (c > o) & (c >= po) & (o <= pc) & (body > pbody)
    p["看跌吞没"] = up5 & (pc > po) & (c < o) & (o >= pc) & (c <= po) & (body > pbody)
    p["十字星"] = body / rng < 0.1
    mid2 = (o.shift(2) + c.shift(2)) / 2
    small1 = (c.shift(1) - o.shift(1)).abs() < 0.3 * avg_body.shift(1)
    p["早晨之星"] = down5.shift(1, fill_value=False) & (c.shift(2) < o.shift(2)) & small1 & (c > o) & (c > mid2)
    p["黄昏之星"] = up5.shift(1, fill_value=False) & (c.shift(2) > o.shift(2)) & small1 & (c < o) & (c < mid2)
    p["刺透形态"] = down5 & (pc < po) & (o < pc) & (c > (po + pc) / 2) & (c < po)
    p["乌云盖顶"] = up5 & (pc > po) & (o > pc) & (c < (po + pc) / 2) & (c > po)
    p["放量长阳"] = (c > o) & (body > 2 * avg_body) & vol_up
    p["放量长阴"] = (c < o) & (body > 2 * avg_body) & vol_up
    return p.fillna(False).astype(bool)


BULL = {"锤子线", "倒锤子", "看涨吞没", "早晨之星", "刺透形态", "放量长阳"}


def forward(df: pd.DataFrame, n: int) -> pd.Series:
    """收盘确认 → 次日开盘入场 → 第 n 个交易日收盘，扣双边成本。"""
    entry = df["Open"].shift(-1)
    exit_ = df["Close"].shift(-n)
    return exit_ / entry - 1 - 2 * COST


def main():
    end = pd.Timestamp(ad._default_end())
    start = end - pd.Timedelta(days=3 * 365 + 30)
    data = ad.bars(WATCH, start.to_pydatetime(), end.to_pydatetime(), adjustment="all")
    out = ROOT / "data/kline"
    out.mkdir(parents=True, exist_ok=True)
    rows, today = [], []
    for sym in WATCH:
        df = data.get(sym)
        if df is None or len(df) < 60:
            continue
        df = df.copy()
        df.index = df.index.tz_localize(None).normalize() if df.index.tz is not None else df.index.normalize()
        df[["Open", "High", "Low", "Close", "Volume"]].tail(160).round(4).to_csv(out / f"{sym}.csv", index_label="日期")
        p = patterns(df)
        f5, f20 = forward(df, 5), forward(df, 20)
        for name in p.columns:
            hit = p[name]
            rows.append({"形态": name, "代码": sym, "次数": int(hit.sum()),
                         "5日": f5[hit].dropna().tolist(), "20日": f20[hit].dropna().tolist(),
                         "基准5": f5.dropna().mean(), "基准20": f20.dropna().mean()})
        last = p.iloc[-1]
        for name in last[last].index:
            today.append((sym, name, df.index[-1].date(), df["Close"].iloc[-1]))
    stats = []
    for name in dict.fromkeys(r["形态"] for r in rows):
        rs = [r for r in rows if r["形态"] == name]
        r5 = np.concatenate([np.array(r["5日"]) for r in rs]) if rs else np.array([])
        r20 = np.concatenate([np.array(r["20日"]) for r in rs]) if rs else np.array([])
        b5 = np.mean([r["基准5"] for r in rs]) if rs else np.nan
        b20 = np.mean([r["基准20"] for r in rs]) if rs else np.nan
        stats.append({"形态": name, "方向": "看涨" if name in BULL else ("中性" if name == "十字星" else "看跌"),
                      "次数": len(r5), "5日均": r5.mean() * 100 if len(r5) else np.nan,
                      "5日超额": (r5.mean() - b5) * 100 if len(r5) else np.nan,
                      "5日胜率": (r5 > 0).mean() * 100 if len(r5) else np.nan,
                      "20日超额": (r20.mean() - b20) * 100 if len(r20) else np.nan,
                      "20日胜率": (r20 > 0).mean() * 100 if len(r20) else np.nan})
    st = pd.DataFrame(stats)

    def verdict(r):
        if r["次数"] < 30:
            return "样本不足"
        want = 1 if r["方向"] == "看涨" else -1 if r["方向"] == "看跌" else 0
        if want == 0:
            return "中性形态"
        edge = want * r["5日超额"]
        return "符合方向" if edge > 0.3 else "反向" if edge < -0.3 else "无明显差异"
    st["结论"] = st.apply(verdict, axis=1) if len(st) else []
    day = max((d for _, _, d, _ in today), default=end.date())
    lines = [f"# K 线形态（蜡烛图）· {day} 收盘", "",
             "形态按收盘确认，次日开盘入场，扣 0.10% 单边成本。**超额** = 形态后收益减去同标的所有日子的平均。",
             f"样本：关注池 {len(WATCH)} 只、约 3 年日 K。只作观察（零票），没分发现/验证期，不构成投资建议。", "",
             "## 今天出现的形态", "", "| 代码 | 形态 | 收盘 |", "|---|---|---|"]
    lines += [f"| {s} | {n} | {c:.2f} |" for s, n, d, c in today if d == day] or ["| — | 无 | — |"]
    lines += ["", "## 各形态历史表现", "",
              "| 形态 | 方向 | 次数 | 5日平均% | 5日超额% | 5日胜率% | 20日超额% | 20日胜率% | 结论 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for _, r in st.sort_values("次数", ascending=False).iterrows():
        lines.append(f"| {r['形态']} | {r['方向']} | {r['次数']} | {r['5日均']:+.2f} | {r['5日超额']:+.2f} | "
                     f"{r['5日胜率']:.0f} | {r['20日超额']:+.2f} | {r['20日胜率']:.0f} | {r['结论']} |")
    (ROOT / "shared/K线形态.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
