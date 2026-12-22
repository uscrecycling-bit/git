"""#71 智能估值引擎（V3.0 C01）的时点回测。观察，0 票；不改登记表和正式权重。

股票池：当时的标普 500 成分（含后来退市的），剔除金融和地产（需要专门的财报字段，时点库里没有）。
时点：每季度末，只用当天以前已申报的年度财报；次日开盘买入，持有 3 / 12 个月；同池等权为基准；双边共扣 0.20%。
分段：发现期 2016-12 至 2020，验证期 2021 至 2025-06；不使用封存段（2025-07-01 起）。退市按最后收盘价离场。
检验两件事：① 价值 ÷ 市价的中位数是否接近 1（有没有系统偏差）；② 便宜的一组之后是否真的跑赢，是否强于简单的盈利收益率。

python examples/71_valuation_pit.py <数据目录>   # 目录里要有 data-prices Release 的 prices_alpaca.pkl.gz、fundamentals_pit.parquet、sp500_members.csv
"""
from __future__ import annotations

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab.backtest_utils import newey_west_t as nw  # noqa: E402
from quant_lab.valuation import params as P  # noqa: E402
from quant_lab.valuation.classify import ROUTES, classify  # noqa: E402
from quant_lab.valuation.engine import run_method  # noqa: E402
from quant_lab.valuation.facts import Facts  # noqa: E402

START, SPLIT, END, COST = pd.Timestamp("2016-12-01"), pd.Timestamp("2021-01-01"), pd.Timestamp("2025-06-30"), 0.002
NEED = ("营收", "营业利润", "净利润", "股东权益", "股数")
FIELDS = NEED + ("现金", "有息负债", "盈利能力", "总资产")


def build(folder: Path) -> list:
    px = pd.read_pickle(folder / "prices_alpaca.pkl.gz")["prices"]
    o, c, raw = (px[k].copy() for k in ("Open", "Close", "RawClose"))
    s = pd.DatetimeIndex(o.index).normalize()
    for x in (o, c, raw):
        x.index = s
    spy = pd.read_csv(ROOT / "data/kline/SPY.csv", index_col=0, parse_dates=True)["Close"].pct_change().reindex(s)
    rf = pd.read_csv(ROOT / "data/macro/fred_long.csv", index_col=0, parse_dates=True)["10年美债"].dropna()
    sec = pd.read_csv(ROOT / "data/sector_map.csv").set_index("代码").iloc[:, 0].to_dict()
    m = pd.read_csv(folder / "sp500_members.csv", parse_dates=["date"]).sort_values("date")
    f = pd.read_parquet(folder / "fundamentals_pit.parquet")
    f = f[f["field"].isin(FIELDS)].sort_values("filed")
    ev = {k: (g["filed"].to_numpy(), g["value"].to_numpy()) for k, g in f.groupby(["ticker", "field"])}
    ret, last_px, out = c.pct_change(), c.ffill(), []
    for d in pd.Series(s, index=s).groupby(s.to_period("Q")).last():
        if not START <= d <= END:
            continue
        i = s.get_loc(d)
        win, mk = ret.iloc[max(0, i - 251):i + 1], spy.iloc[max(0, i - 251):i + 1]
        for t in sorted(set(str(m["tickers"].iloc[m["date"].searchsorted(d, side="right") - 1]).split(","))):
            if t not in raw.columns or not np.isfinite(raw.iloc[i][t]) or sec.get(t) in ("XLF", "XLRE"):
                continue
            h = {}
            for k in FIELDS:
                e = ev.get((t, k))
                h[k] = [] if e is None else list(e[1][:np.searchsorted(e[0], np.datetime64(d), side="left")])   # 申报日 < 当天
            if not all(h[k] for k in NEED) or h["营收"][-1] <= 0 or not 1e5 < h["股数"][-1] < 5e10:
                continue
            filed = pd.Timestamp(ev[(t, "营收")][0][len(h["营收"]) - 1])
            if (d - filed).days > 460:
                continue
            rev = np.array(h["营收"][-10:]) / 1e9
            n = min(len(rev), len(h["营业利润"]))
            eb = np.array(h["营业利润"][-n:]) / 1e9
            y = win[t]
            fwd = {}
            for mo in (3, 12):
                a, b = s.searchsorted(d, side="right"), s.searchsorted(d + pd.DateOffset(months=mo), side="right")
                if b < len(s) and s[b] <= END and np.isfinite(o.iloc[a][t]):
                    q = o.iloc[b][t]
                    fwd[mo] = (q if np.isfinite(q) else last_px.iloc[b][t]) / o.iloc[a][t] - 1
            out.append((d, t, fwd.get(3), fwd.get(12), Facts(
                symbol=t, name=t, business="power" if sec.get(t) == "XLU" else "corp", price=float(raw.iloc[i][t]), price_as_of=str(d.date()), shares=h["股数"][-1] / 1e9,
                period_end=str((filed - pd.Timedelta(days=1)).date()), available_from=str(filed.date()), rf=float(rf.asof(d - pd.Timedelta(days=2))) / 100,
                beta=float(y.cov(mk) / mk.var()) if y.count() > 150 else None, rev=float(rev[-1]), rev_yoy=float(rev[-1] / rev[-2] - 1) if len(rev) > 1 and rev[-2] > 0 else None,
                rev_cagr3=float((rev[-1] / rev[-4]) ** (1 / 3) - 1) if len(rev) > 3 and rev[-4] > 0 else None,
                gross=h["盈利能力"][-1] * h["总资产"][-1] / 1e9 if h["盈利能力"] and h["总资产"] else None, ebit=float(eb[-1]), ni=h["净利润"][-1] / 1e9,
                cash=(h["现金"][-1] if h["现金"] else 0) / 1e9, debt=(h["有息负债"][-1] if h["有息负债"] else 0) / 1e9, equity=h["股东权益"][-1] / 1e9,
                ebit_margins=tuple(float(a / b) if b > 0 else None for a, b in zip(eb, rev[-n:])), revs=tuple(float(x) for x in rev))))
    return out


def value(rows) -> pd.DataFrame:
    out = []
    for d, t, r3, r12, f in rows:
        kind, _ = classify(f)
        a, b = ROUTES[kind]
        a = "DCF" if a == "EV/EBITDA" else a           # 时点库没有折旧摊销，发电公用改用 DCF
        r = next((x for x in (run_method(n, f, kind) for n in (a, *b)) if x.status == "ok"), None)
        if r:
            lo, mid, hi = r.values
            out.append((d, t, kind, max(lo, 0), mid, hi, f.price, f.ni / f.mcap, r3, r12))
    q = pd.DataFrame(out, columns=["d", "t", "类型", "lo", "mid", "hi", "px", "ey", "r3", "r12"])
    q["vp"] = q["mid"] / q["px"]
    return q


def grid(rows) -> str:
    """参数网格只用发现期，每三只取一只。"""
    sub = [x for x in rows if x[0] < SPLIT][::3]
    keep = {k: getattr(P, k) for k in ("ERP", "BETA_RANGE", "G_SHRINK", "ROIC_RANGE", "ROIC_DEFAULT")}
    res = {}
    for erp, cap, sh, lo in product((.03, .035, .04, .045), (1.2, 1.6), (.7, 1.0), (.12, .20)):
        P.ERP, P.BETA_RANGE, P.G_SHRINK, P.ROIC_RANGE, P.ROIC_DEFAULT = erp, (.7, cap), sh, (lo, .35), max(lo, .15)
        q = value(sub)
        x = np.log(q["mid"].clip(lower=.05 * q["px"]) / q["px"])
        res[erp, cap, sh, lo] = (np.exp(x.median()), (x - x.median()).abs().median())
    for k, v in keep.items():
        setattr(P, k, v)
    win = lambda j, a, b: sum(res[k][1] > res[k[:j] + (b,) + k[j + 1:]][1] for k in res if k[j] == a)  # noqa: E731
    return (f"离散度更低的对数（共 16 对）：回报下限 20% 胜 12%：{win(3, .12, .20)}；β 上限 1.2 胜 1.6：{win(1, 1.6, 1.2)}；增长 7 折胜不打折：{win(2, 1.0, .7)}。\n"
            f"32 组的“价值 ÷ 市价”中位数在 {min(v[0] for v in res.values()):.2f}–{max(v[0] for v in res.values()):.2f} 之间。")


def main() -> int:
    rows = build(Path(sys.argv[1]))
    q = value(rows)
    L = [f"#71 智能估值引擎时点回测（引擎 {P.VERSION}）", "", f"{q['d'].nunique()} 个季度末，{q['t'].nunique()} 只股票，{len(q)} 个样本；{q['d'].min():%Y-%m-%d} 至 {q['d'].max():%Y-%m-%d}。不含封存段。", "", "一、参数网格（只用发现期）", grid(rows), "",
         "二、有没有系统偏差"]
    parts = (("发现期", q[q["d"] < SPLIT]), ("验证期", q[q["d"] >= SPLIT]))
    for n, a in parts:
        L.append(f"{n}：价值÷市价中位数 {a['vp'].median():.2f}；现价在区间内 {((a['px'] >= a['lo']) & (a['px'] <= a['hi'])).mean():.0%}，低于区间 {(a['px'] < a['lo']).mean():.0%}，高于区间 {(a['px'] > a['hi']).mean():.0%}")
    L += ["", "分类型（全期）："] + [f"  {k}：{len(g)} 个样本，中位数 {g['vp'].median():.2f}" for k, g in q.groupby("类型")]
    L += ["", "三、便宜的一组之后有没有跑赢（相对同池等权，扣成本）"]
    for col, lag, name in (("r12", 3, "12 个月"), ("r3", 1, "3 个月")):
        z = q.dropna(subset=[col, "vp"]).copy()
        z["x"] = z[col] - z.groupby("d")[col].transform("mean")
        pre = pd.Timestamp("2020-01-01") if col == "r12" else SPLIT
        for k, kn in (("vp", "引擎：价值÷市价"), ("ey", "对照：盈利收益率")):
            z["p"] = z.groupby("d")[k].rank(pct=True)
            hi = z[z["p"] > .8].groupby("d")["x"].mean() - COST
            ic = z.groupby("d")[[k, col]].apply(lambda g, k=k, col=col: g[k].corr(g[col], method="spearman"))
            for n, a in (("发现期", hi.index < pre), ("验证期", hi.index >= SPLIT)):
                L.append(f"{name} · {kn} · {n}：{a.sum()} 批，前 20% 超额 {hi[a].mean():+.2%}（t {nw(hi[a], lag):+.2f}）；秩相关 {ic[a].mean():+.3f}（t {nw(ic[a], lag):+.2f}）")
    L += ["", "结论：发现期没有选股能力，验证期较强；两段不一致，季度批次重叠、独立样本少，达不到“两段都有效且 p<0.01”的标准。→ 观察，0 票。",
          "局限：只有年度财报；剔除金融地产用的是现在的行业表；缺财报的股票没有进池；银行、REIT、分部估值、EV/EBITDA 没有回测。不构成投资建议。"]
    text = "\n".join(L) + "\n"
    (ROOT / "backtests" / "results" / "71_valuation_pit.txt").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
