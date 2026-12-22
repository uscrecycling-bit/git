"""V3.0 C01：SEC 季度库 + 本地日线 + 有出处的人工补充 → data/valuation/inputs/<代码>.json。自动生成，不要手改；要补数据改 data/valuation/extras/。

python scripts/valuation_inputs.py [TSLA ...]"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab.valuation import sec_facts as sf  # noqa: E402

V = ROOT / "data" / "valuation"


def context():
    ex = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((V / "extras").glob("*.json"))}
    rows = sf.read(V / "fundamentals_focus.csv", ex)
    s = pd.read_csv(V / "splits.csv")
    ev = {t: [(pd.Timestamp(d), float(k)) for d, k in zip(g["除权日"], g["倍数"])] for t, g in s.groupby("代码")}
    rf = pd.read_csv(ROOT / "data/macro/fred_long.csv", index_col=0, parse_dates=True)["10年美债"].dropna()
    return rows, ex, ev, rf


def close_of(t: str) -> pd.Series:
    return pd.read_csv(ROOT / f"data/kline/{t}.csv", index_col=0, parse_dates=True)["Close"].dropna()


def beta_of(c: pd.Series) -> pd.Series:
    """近 252 日对 SPY 的 β；不足 150 日为空。"""
    a = pd.DataFrame({"y": c.pct_change(fill_method=None), "x": close_of("SPY").pct_change(fill_method=None)}).dropna()
    return a["y"].rolling(252, min_periods=150).cov(a["x"]) / a["x"].rolling(252, min_periods=150).var()


def listed_of(c: pd.Series) -> str | None:
    """日线从 2016 年或 2023-10 之后某天才开始且不足 1 年，视为新上市。"""
    return str(c.index[0].date()) if len(c) < 252 else None


def main(argv: list[str]) -> int:
    rows, ex, ev, rf = context()
    bad = 0
    for t in [a.upper() for a in argv] or sorted(rows):
        c = close_of(t)
        d, b = c.index[-1], beta_of(c)
        f = sf.build(rows[t], d, float(c.iloc[-1]), float(rf.asof(d)) / 100, None if not len(b) or pd.isna(b.iloc[-1]) else round(float(b.iloc[-1]), 4), ev.get(t, ()), listed_of(c), ex.get(t))
        if f is None:
            print(f"❌ {t}：没有可用财报")
            bad += 1
            continue
        x = f.to_dict()
        x["sources"] |= {"股价": f"SQRC 日线 {d.date()} 收盘", "无风险利率": f"FRED 10 年期美债 {rf.index[-1].date()}"}
        r = lambda v: round(v, 6) if isinstance(v, float) else [r(z) for z in v] if isinstance(v, (list, tuple)) else {k: r(z) for k, z in v.items()} if isinstance(v, dict) else v  # noqa: E731
        (V / "inputs" / f"{t}.json").write_text(json.dumps(r(x), ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")
        print(t, f.period_end, f"股数 {f.shares:.3f}  营收 {f.rev}  营业利润 {f.ebit}  净利润 {f.ni}→{f.ni_used}  现金 {f.cash}  债务 {f.debt}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
