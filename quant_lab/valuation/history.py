"""历史估值曲线：每天用当天已经可用的财报算 PE、PEG、EV/EBITDA、FCF Yield、PB、EV/Sales；每次新财报和每个月末用引擎重算合理价值。
没有前视：财报从 usable_from 当天起才用；股数、价格都在当前拆股口径。"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from . import sec_facts as sf
from .engine import evaluate

NAMES = {"PE": "PE", "PE_经营": "PE（经营口径）", "PEG": "PEG", "EV_EBITDA": "EV/EBITDA", "FCF_Yield": "FCF Yield", "PB": "PB", "EV_Sales": "EV/Sales"}
CHEAP_HIGH = {"FCF_Yield"}               # 数值越高越便宜


def per_filing(rows: pd.DataFrame, events=()) -> pd.DataFrame:
    """每次申报一行的分母（总额，美元；股数已换到当前口径）。"""
    out = []
    for _, r in rows.iterrows():
        v = lambda k: sf._v(r, k)  # noqa: E731,B023
        ni, e, da, c, d, bank = v("净利润"), v("营业利润"), v("折旧摊销"), sf.cash(r), sf.debt(r), r["业务"] in ("bank", "insurance")
        core = None if bank else sf.core_ni(e, v("利息支出"))
        eq = v("股东权益")
        out.append({"usable_from": r["usable_from"], "period_end": r["period_end"], "股数": sf.shares(r, events), "净利润": ni, "经营净利润": core,
                    "EBITDA": None if bank or e is None or da is None else e + da,
                    "净债务": None if bank or c is None or d is None else d - c + (v("优先股") or 0) + (v("少数股东权益") or 0), "自由现金流": None if bank else v("自由现金流"),
                    "净资产": None if eq is None else eq - (v("优先股") or 0), "营收": v("营收")})
    q = pd.DataFrame(out)
    eps = q["净利润"].astype(float) / q["股数"].astype(float)
    old = [eps[(q["period_end"] - (e - pd.Timedelta(days=365))).abs().dt.days <= 20] for e in q["period_end"]]      # 去年同期那一行，当时就已公布
    q["利润增长"] = [a / b.iloc[-1] - 1 if len(b) and b.iloc[-1] > 0 else None for a, b in zip(eps, old)]
    return q.astype({k: float for k in ("股数", "净利润", "经营净利润", "利润增长", "EBITDA", "净债务", "自由现金流", "净资产", "营收")})


def multiples(close: pd.Series, rows: pd.DataFrame, events=()) -> pd.DataFrame:
    p = per_filing(rows, events).sort_values("usable_from")
    d = pd.merge_asof(pd.DataFrame({"日期": pd.DatetimeIndex(close.index).as_unit("ns"), "收盘": close.to_numpy(float)}), p.assign(usable_from=p["usable_from"].astype("datetime64[ns]")),
                      left_on="日期", right_on="usable_from").set_index("日期")
    d.loc[(d.index - pd.DatetimeIndex(d["period_end"])).days > sf.STALE_DAYS, p.columns.drop(["usable_from", "period_end"])] = np.nan
    pos = lambda x: x.where(x > 0)  # noqa: E731
    m = d["收盘"] * d["股数"]
    ev = m + d["净债务"]
    o = pd.DataFrame({"收盘": d["收盘"], "市值_十亿": m / 1e9, "PE": m / pos(d["净利润"]), "PE_经营": m / pos(d["经营净利润"])})
    o["PEG"] = o["PE"] / (100 * d["利润增长"].where(d["利润增长"].between(.08, 1.0)))       # 增长低于 8% 或超过 100%：PEG 没有意义，留空
    o["EV_EBITDA"], o["FCF_Yield"], o["PB"], o["EV_Sales"] = ev / pos(d["EBITDA"]), d["自由现金流"] / m, m / pos(d["净资产"]), pos(ev) / pos(d["营收"])
    return o.assign(period_end=d["period_end"])


def percentile(s: pd.Series, k: str) -> float | None:
    """当前值在窗口里的分位；统一成“越高越贵”。"""
    s = s.dropna()
    if len(s) < 250:
        return None
    x = float((s <= s.iloc[-1]).mean())
    return 1 - x if k in CHEAP_HIGH else x


def table(o: pd.DataFrame, years=(3, 5)) -> list[dict]:
    end, out = o.index[-1], []
    for k, n in NAMES.items():
        r = {"指标": n, "当前": None if pd.isna(o[k].iloc[-1]) else float(o[k].iloc[-1])}
        for y in years:
            s = o.loc[o.index > end - pd.DateOffset(years=y), k]
            full = o.index[0] <= end - pd.DateOffset(years=y) + pd.Timedelta(days=10)
            x = s.dropna()
            r[f"{y}年"] = None if not full or len(x) < max(250, .7 * len(s)) else {"低20%": float(x.quantile(.2)), "中位": float(x.median()), "高80%": float(x.quantile(.8)),
                                                              "分位": percentile(s, k) if r["当前"] is not None else None, "有效天数占比": round(len(x) / len(s), 2)}
        out.append(r)
    return out


def fair_values(close: pd.Series, rows: pd.DataFrame, rf: pd.Series, beta: pd.Series, events=(), extra=None, years=5) -> pd.DataFrame:
    """每个月末 + 每次新财报可用日，重算三情景价值。分部、预期利润等只有当前值的人工补充不用于历史（避免前视）。"""
    s = close[close.index > close.index[-1] - pd.DateOffset(years=years)]
    days = set(s.groupby(s.index.to_period("M")).tail(1).index) | {s.index[i] for u in rows["usable_from"] if (i := s.index.searchsorted(u)) < len(s) and u >= s.index[0]} | {s.index[-1]}
    out = []
    for d in sorted(days):
        b = beta.asof(d)
        f = sf.build(rows, d, float(s[d]), float(rf.asof(d - pd.Timedelta(days=2))) / 100, None if pd.isna(b) else float(b), events, listed=(extra or {}).get("listed"))
        if f is None:
            continue
        r = evaluate(replace(f, notes=()))
        if r["区间"]:
            out.append({"日期": d, "收盘": f.price, "悲观": r["区间"][0], "基准": r["区间"][1], "乐观": r["区间"][2], "类型": r["类型"], "方法": r["主方法"], "财报截至": f.period_end})
    q = pd.DataFrame(out)
    if len(q):
        q["价格偏离"] = q["收盘"] / q["基准"].where(q["基准"] > 0) - 1
    return q


def svg(o: pd.DataFrame, q: pd.DataFrame, symbol: str, years=5) -> str:
    """一张图（只画最近 years 年）：上面是收盘价和三情景价值带，下面是四条估值曲线；灰线为中位数。纯 SVG，不依赖绘图库。"""
    o = o[o.index > o.index[-1] - pd.DateOffset(years=years)]
    keys = [k for k in ("PE", "PEG", "EV_EBITDA", "FCF_Yield") if o[k].notna().sum() >= 40] or [k for k in ("EV_Sales", "PB") if o[k].notna().sum() >= 40]
    W, L, R, top, H = 720, 64, 12, 40, 210
    hs = [H] + [110] * len(keys)
    tot = top + sum(hs) + 34 * len(hs) + 10
    t0, t1 = o.index[0], o.index[-1]
    X = lambda t: L + (W - L - R) * (t - t0).days / max((t1 - t0).days, 1)  # noqa: E731
    g = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {tot}" font-family="sans-serif" font-size="13"><rect width="{W}" height="{tot}" fill="#fff"/>',
         f'<text x="{L}" y="22" font-size="16" font-weight="bold" fill="#1a1a1a">{symbol} 历史估值（{t0:%Y-%m} 至 {t1:%Y-%m-%d}）</text>']

    def line(s, y, color, w=1.6):
        s = s.dropna()
        s = s.iloc[::max(len(s) // 400, 1)] if len(s) > 400 else s
        seg, prev = [], None
        for t, v in s.items():
            seg.append(("M" if prev is None or (t - prev).days > 25 and len(s) > 100 else "L") + f"{X(t):.1f},{y(v):.1f}")
            prev = t
        return f'<path d="{"".join(seg)}" fill="none" stroke="{color}" stroke-width="{w}"/>'

    y0 = top
    for i, h in enumerate(hs):
        if i == 0:
            hi = max(float(o["收盘"].max()), float(np.nanquantile(q["乐观"], .9)) if len(q) else 0) * 1.05
            lo, title, fmt = 0.0, "收盘价（黑）与三情景价值带（蓝）", "${:,.0f}"
        else:
            x = o[keys[i - 1]].dropna()
            lo, hi = float(x.quantile(.01)), max(float(x.quantile(.98)), float(x.iloc[-1])) * 1.02
            lo, title = (min(lo, 0) if keys[i - 1] == "FCF_Yield" else 0.0), NAMES[keys[i - 1]] + "（超出上限的部分截断）"
            fmt = "{:.1%}" if keys[i - 1] == "FCF_Yield" else "{:.1f}"
        base = y0 + 18 + h
        y = lambda v, lo=lo, hi=hi, base=base, h=h: base - h * (min(max(v, lo), hi) - lo) / (hi - lo or 1)  # noqa: E731
        g.append(f'<text x="{L}" y="{y0 + 10}" fill="#444">{title}</text>')
        for a in (lo, (lo + hi) / 2, hi):
            g.append(f'<line x1="{L}" x2="{W - R}" y1="{y(a):.1f}" y2="{y(a):.1f}" stroke="#e5e5e5"/><text x="{L - 6}" y="{y(a) + 4:.1f}" text-anchor="end" fill="#666">{fmt.format(a)}</text>')
        if i == 0:
            if len(q) > 1:
                z = q.set_index("日期")
                pts = [f"{X(t):.1f},{y(v):.1f}" for t, v in z["乐观"].items()] + [f"{X(t):.1f},{y(v):.1f}" for t, v in z["悲观"][::-1].items()]
                g.append(f'<polygon points="{" ".join(pts)}" fill="#2a6fdb" opacity="0.16"/>' + line(z["基准"], y, "#2a6fdb", 2))
            g.append(line(o["收盘"], y, "#1a1a1a"))
        else:
            med = float(o[keys[i - 1]].median())
            g.append(f'<line x1="{L}" x2="{W - R}" y1="{y(med):.1f}" y2="{y(med):.1f}" stroke="#999" stroke-dasharray="5 4"/>' + line(o[keys[i - 1]], y, "#b4491f"))
        y0 += h + 34
    for yr in range(t0.year + 1, t1.year + 1):
        a = X(pd.Timestamp(yr, 1, 1))
        g.append(f'<text x="{a:.1f}" y="{tot - 4}" text-anchor="middle" fill="#666">{yr}</text>')
    return "\n".join(g) + "\n</svg>\n"
