"""SEC 季度快照（sec_quarterly）→ 估值输入 Facts。只用 asof 当天已经可用的行；股数统一换到今天的拆股口径（价格库也是这个口径）。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import splits
from .facts import Facts

STALE_DAYS = 200                         # 最近一期财报截止日超过 200 天：不估
MONEY = ("营收", "毛利", "营业利润", "净利润", "折旧摊销", "利息支出", "股东权益", "优先股", "少数股东权益", "自由现金流", "经营现金流", "资本支出")


def _v(r, k):
    x = r.get(k) if hasattr(r, "get") else r[k]
    return None if x is None or not np.isfinite(x) else float(x)


def shares(r, events=()) -> float | None:
    """稀释股数和封面股数取较大者（封面含未归属的限制性股票）；封面数和稀释数相差超过一倍视为口径不同，不用。"""
    d, c = _v(r, "稀释股数"), _v(r, "封面股数")
    x = max(d, c) if d and c and .5 < c / d < 2 else d or c
    return None if not x else x * splits.factor(events, r["filed"])


def debt(r) -> float | None:
    lt, cur, st, tot = (_v(r, k) for k in ("长期负债", "一年内到期负债", "短期借款", "负债合计标签"))
    if lt is None and tot is not None:
        lt = tot                          # 有的公司用 LongTermDebt 表示非流动部分；一年内到期另加，可能略偏高（保守）
    if lt is None:                         # 没有长期负债：只有在也没有利息和其他借款时才当作零，否则按缺失处理
        return 0.0 if not (cur or st or (_v(r, "利息支出") or 0) > 0) else None
    return (lt or 0) + (cur or 0) + (st or 0)


def cash(r) -> float | None:
    c = _v(r, "现金等价物")
    return None if c is None else c + (_v(r, "短期投资") or 0) + (_v(r, "长期有价证券") or 0)


def core_ni(ebit, interest) -> float | None:
    """剔除投资收益等非经营项目后的净利润：（营业利润 − 利息）×（1 − 21%）。"""
    return None if ebit is None else (ebit - (interest or 0)) * .79


def ratio(a, b):
    return None if a is None or b is None or b <= 0 else a / b - 1


def visible(rows: pd.DataFrame, asof) -> pd.DataFrame:
    """asof 当天收盘时可用的行。rows 是单家公司，按 filed 排好序。"""
    return rows.iloc[:int(np.searchsorted(rows["usable_from"].to_numpy("datetime64[D]"), np.datetime64(pd.Timestamp(asof), "D"), side="right"))]


def build(rows: pd.DataFrame, asof, price: float, rf: float, beta=None, events=(), listed=None, extra: dict | None = None) -> Facts | None:
    v = visible(rows, asof)
    if not len(v):
        return None
    r, x = v.iloc[-1], extra or {}
    n = shares(r, events)
    if not n or (pd.Timestamp(asof) - r["period_end"]).days > STALE_DAYS:
        return None
    m = {k: None if (z := _v(r, k)) is None else z / 1e9 for k in MONEY}
    fy = v[v["form"].str.startswith(("10-K", "20-F", "40-F"))].tail(10)
    old = v[(v["period_end"] - (r["period_end"] - pd.Timedelta(days=1096))).abs().dt.days <= 20]
    r3 = _v(old.iloc[-1], "营收") if len(old) else None
    rev, biz = m["营收"], {"insurance": "bank"}.get(r["业务"], r["业务"])
    q, ni, d, c = _v(r, "营收_季"), m["净利润"], debt(r), cash(r)
    dps = _v(r, "每股股息")
    if dps is not None:
        dps *= n and 1 / splits.factor(events, r["filed"])
    if not dps and _v(r, "现金股息"):
        dps = _v(r, "现金股息") / n
    eq = m["股东权益"]
    ago = v[(v["period_end"] - (r["period_end"] - pd.Timedelta(days=365))).abs().dt.days <= 20]
    n0 = shares(ago.iloc[-1], events) if len(ago) else None
    ni0 = _v(ago.iloc[-1], "净利润") if len(ago) else None
    notes = []
    k = core_ni(m["营业利润"], m["利息支出"])
    if ni and k and ni > 1.25 * k > 0:
        notes.append(f"净利润 {ni:,.1f} 十亿美元里有大额非经营收益（多为投资增值）；PE 类方法改用经营口径 {k:,.1f}")
    f = dict(symbol=r["代码"], name=x.get("name") or r["公司"], business=biz, price=float(price), price_as_of=str(pd.Timestamp(asof).date()), shares=n / 1e9,
             shares_basis="稀释加权与封面股数取大，已换到当前拆股口径", period_end=str(r["period_end"].date()), available_from=str(r["usable_from"].date()), rf=rf, beta=beta, listed=listed,
             rev=rev, rev_run=None if q is None else q * 4 / 1e9, rev_yoy=ratio(rev, None if (z := _v(r, "营收_去年TTM")) is None else z / 1e9), eps_yoy=None if ni is None or not n0 or not ni0 or ni0 <= 0 else (ni * 1e9 / n) / (ni0 / n0) - 1, q_yoy=ratio(q, _v(r, "营收_去年季")),
             rev_cagr3=(rev * 1e9 / r3) ** (1 / 3) - 1 if rev and rev > 0 and r3 and r3 > 0 else None, gross=m["毛利"], ebit=m["营业利润"], da=m["折旧摊销"], ni=ni, ni_core=k,
             cash=None if c is None else c / 1e9, debt=None if d is None else d / 1e9, pref=m["优先股"] or 0.0, minority=m["少数股东权益"] or 0.0,
             equity=None if eq is None else eq - (m["优先股"] or 0), fcf=m["自由现金流"], dps=dps,
             ebit_margins=tuple(None if not (a := _v(z, "营收")) or a <= 0 or (b := _v(z, "营业利润")) is None else b / a for _, z in fy.iterrows()),
             revs=tuple(a / 1e9 for _, z in fy.iterrows() if (a := _v(z, "营收"))),
             ffo_ps=(ni + m["折旧摊销"]) / (n / 1e9) if biz == "reit" and ni is not None and m["折旧摊销"] is not None else None,
             notes=tuple(notes + list(x.get("notes", ()))), sources={"财报": f"SEC {r['form']}（{r['accession']}），申报 {r['filed'].date()}，{r['usable_from'].date()} 起可用"} | x.get("sources", {}))
    return Facts(**(f | {k: tuple(z) if isinstance(z, list) else z for k, z in x.get("facts", {}).items()}))


def read(path, patches: dict[str, dict] | None = None) -> dict[str, pd.DataFrame]:
    """读季度库（csv / parquet），并用有出处的人工补充填空。补充只填空值，不覆盖 SEC 已有数字。"""
    d = pd.read_parquet(path) if str(path).endswith("parquet") else pd.read_csv(path, dtype={"accession": str})
    for c in ("period_end", "filed", "usable_from"):
        d[c] = pd.to_datetime(d[c])
    out = {t: g.sort_values("filed").reset_index(drop=True) for t, g in d.groupby("代码")}
    for t, x in (patches or {}).items():
        for p in x.get("rows", ()):
            g = out.get(t, d.iloc[:0].copy())
            e = pd.Timestamp(p["period_end"])
            i = g.index[g["period_end"] == e]
            if len(i):
                for k, z in p["values"].items():
                    if pd.isna(g.at[i[0], k]):
                        g.at[i[0], k] = z
            else:
                new = {"代码": t, "period_end": e, "filed": pd.Timestamp(p["filed"]), "usable_from": pd.Timestamp(p["usable_from"]), **{k: p[k] for k in ("form", "accession", "公司", "业务")}, **p["values"]}
                g = pd.concat([g, pd.DataFrame([new])], ignore_index=True).sort_values("filed").reset_index(drop=True)
            out[t] = g
    return out
