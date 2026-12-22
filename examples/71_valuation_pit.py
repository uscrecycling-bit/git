"""#71 智能估值引擎（V3.0 C01）的时点回测，第二版。观察，0 票；不改登记表和正式权重。

第一版（2026-12-22 06:49）作废：股数没有换到拆股口径，后来拆股的大涨股被误判为便宜，等于用了未来信息（见 examples/72_split_bias_audit.py）。
数据：data-prices Release 里已有的 SEC 年度时点库（fundamentals_pit.parquet，按申报日）和 Alpaca 日线。季度库（sec_quarterly）还没有全量数据，等受控采集上线后再复核。
口径：申报日之后的第一个交易日才可用。股数换到今天的拆股口径；股数有大跳变但解释不了的，跳变之前的样本全部剔除。缺现金、有息负债、营业利润、净资产的样本剔除，不当作零。
样本 A：当时的标普 500 成分（含后来退市的）。样本 B：从未进入标普 500 的高流动性股票（名单按今天的流动性选，有幸存者偏差：只看估值误差和同池相对排序，不证明绝对收益）。
时点：每季度末；次日开盘买入，持有 12 个月；同池等权为基准；双边共扣 0.20%。12 个月窗口重叠，另给出每年只取一批（6 月底）的不重叠结果。
分段：标定段 = 样本 A 的 2016-12 至 2020 + 样本 B 中代码哈希为偶数的一半的 2016-12 至 2020；所有参数只看这一段。
检验段（参数冻结后才看）：甲 = 样本 A 的 2021 至 2025-06；乙 = 样本 B 奇数一半的 2016-12 至 2020；丙 = 样本 B 奇数一半的 2021 至 2025-06。不使用封存段（2025-07-01 起）。
事先写定的标准：
  估值没有明显偏差 = 甲乙丙中样本 ≥200 的每一段，价值÷市价中位数都在 0.67–1.5，并且误差小于朴素基准（标定段同类企业的 EV/营收 中位数；银行用 PB 中位数）；至少要有两段够样本。
  允许给方向 = 上一条成立，而且便宜的前 20% 在甲乙丙都跑赢同池，NW-t 对应 p<0.01。
如实说明：冻结之前，看过一次旧参数在样本 B 全部分段的分类型中位数（汇总表），没有据此改参数。

python examples/71_valuation_pit.py <数据目录>   # prices_alpaca.pkl.gz、fundamentals_pit.parquet、sp500_members.csv
"""
from __future__ import annotations

import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab.backtest_utils import newey_west_t as nw  # noqa: E402
from quant_lab.valuation import params as P  # noqa: E402
from quant_lab.valuation import splits  # noqa: E402
from quant_lab.valuation.classify import ROUTES, classify  # noqa: E402
from quant_lab.valuation.engine import run_method  # noqa: E402
from quant_lab.valuation.facts import Facts  # noqa: E402

START, SPLIT, END, COST = pd.Timestamp("2016-12-01"), pd.Timestamp("2021-01-01"), pd.Timestamp("2025-06-30"), 0.002
FIELDS = ("营收", "营业利润", "净利润", "股东权益", "股数", "现金", "有息负债", "盈利能力", "总资产")


def share_basis(f: pd.DataFrame, official: pd.DataFrame | None = None) -> dict:
    """每只股票：拆股事件，以及“口径不明”的最后日期（在它之前的样本不用）。有官方记录的以官方为准。"""
    out, assets = {}, {t: g for t, g in f[f["field"] == "总资产"].groupby("ticker")}
    known = {} if official is None else {t: [(pd.Timestamp(d), float(k)) for d, k in zip(g["除权日"], g["倍数"])] for t, g in official.groupby("代码")}
    for t, g in f[f["field"] == "股数"].groupby("ticker"):
        g = g.drop_duplicates("filed", keep="last").sort_values("filed")
        a = assets.get(t)
        x = pd.DataFrame({"filed": g["filed"].to_numpy("datetime64[ns]"), "稀释股数": g["value"].to_numpy(float)})
        x["总资产"] = np.nan if a is None else pd.merge_asof(x, a[["filed", "value"]].sort_values("filed").assign(filed=lambda z: z["filed"].astype("datetime64[ns]")), on="filed")["value"]
        ev = known.get(t) or splits.from_shares(x)
        v = x["稀释股数"].to_numpy() * np.array([splits.factor(ev, d) for d in x["filed"]])
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.abs(np.log(v[1:] / v[:-1]))
        bad = np.flatnonzero(~(r < np.log(1.45)))
        out[t] = (ev, pd.Timestamp(x["filed"].iloc[bad[-1] + 1]) if len(bad) else pd.Timestamp("1900-01-01"))
    return out


def build(folder: Path) -> tuple[list, dict]:
    px = pd.read_pickle(folder / "prices_alpaca.pkl.gz")["prices"]
    s = pd.DatetimeIndex(px["Open"].index).normalize()
    names = {t: i for i, t in enumerate(px["Close"].columns)}
    o, c, raw = (px[k].to_numpy(float) for k in ("Open", "Close", "RawClose"))
    last = px["Close"].ffill().to_numpy(float)
    ret = px["Close"].pct_change(fill_method=None).to_numpy(float)
    spy = pd.read_csv(ROOT / "data/kline/SPY.csv", index_col=0, parse_dates=True)["Close"].pct_change(fill_method=None).reindex(s).to_numpy(float)
    r10 = pd.read_csv(ROOT / "data/macro/fred_long.csv", index_col=0, parse_dates=True)["10年美债"].dropna()
    sec = pd.read_csv(ROOT / "data/sector_map.csv").set_index("代码").iloc[:, 0].to_dict()
    m = pd.read_csv(folder / "sp500_members.csv", parse_dates=["date"]).sort_values("date")
    ever = {t for x in m.loc[m["date"] >= "2015-06-01", "tickers"].dropna() for t in x.split(",")}
    f = pd.read_parquet(folder / "fundamentals_pit.parquet")
    f = f[f["field"].isin(FIELDS)].sort_values("filed")
    basis = share_basis(f, pd.read_csv(ROOT / "data/valuation/splits.csv"))
    ev = {t: {k: (g["filed"].to_numpy("datetime64[D]"), g["value"].to_numpy(float)) for k, g in q.groupby("field")} for t, q in f.groupby("ticker")}
    out, n = [], {"候选": 0, "没有价格": 0, "没有财报库": 0, "缺字段": 0, "股数口径不明": 0, "财报过期": 0, "入选": 0}
    for d in pd.Series(s, index=s).groupby(s.to_period("Q")).last():
        if not START <= d <= END:
            continue
        i, rf = s.get_loc(d), float(r10.asof(d - pd.Timedelta(days=2))) / 100
        mem = set(str(m["tickers"].iloc[m["date"].searchsorted(d, side="right") - 1]).split(","))
        for t in sorted(mem | (set(ev) - ever)):
            sp = t in mem
            j = names.get(t)
            n["候选"] += sp
            if j is None or not np.isfinite(raw[i, j]):
                n["没有价格"] += sp
                continue
            if t not in ev or sec.get(t) == "XLRE":
                n["没有财报库"] += sp
                continue
            h = {k: (lambda e: e[1][:np.searchsorted(e[0], np.datetime64(d, "D"), side="left")])(ev[t][k]) if k in ev[t] else np.empty(0) for k in FIELDS}
            bank = sec.get(t) == "XLF" and not len(h["营业利润"])
            need = ("营收", "净利润", "股东权益", "股数") + (() if bank else ("营业利润", "现金", "有息负债"))
            if not all(len(h[k]) for k in need) or h["营收"][-1] <= 0 or not 1e5 < h["股数"][-1] < 5e10 or h["有息负债"][-1:].sum() < 0:
                n["缺字段"] += sp
                continue
            k = len(h["营收"]) - 1
            filed, sf = pd.Timestamp(ev[t]["营收"][0][k]), pd.Timestamp(ev[t]["股数"][0][len(h["股数"]) - 1])
            if (d - filed).days > 460:
                n["财报过期"] += sp
                continue
            sev, unknown = basis[t]
            if sf < unknown:
                n["股数口径不明"] += sp
                continue
            sh = h["股数"][-1] * splits.factor(sev, sf) / 1e9
            if raw[i, j] * sh < .3:
                continue
            rev = h["营收"][-10:] / 1e9
            q = min(len(rev), len(h["营业利润"]))
            eb = h["营业利润"][-q:] / 1e9 if q else np.empty(0)
            y, x = ret[max(0, i - 251):i + 1, j], spy[max(0, i - 251):i + 1]
            ok = np.isfinite(y) & np.isfinite(x)
            a, b = i + 1, s.searchsorted(d + pd.DateOffset(months=12), side="right")
            fwd = None
            if b < len(s) and s[b] <= END and np.isfinite(o[a, j]) and o[a, j] > 0:
                fwd = float((o[b, j] if np.isfinite(o[b, j]) else last[b, j]) / o[a, j] - 1)
            n["入选"] += sp
            out.append((d, t, sp, fwd, Facts(
                symbol=t, name=t, business="bank" if bank else "power" if sec.get(t) == "XLU" else "corp", price=float(raw[i, j]), price_as_of=str(d.date()), shares=float(sh),
                period_end=str((filed - pd.Timedelta(days=1)).date()), available_from=str(filed.date()), rf=rf, beta=float(np.cov(y[ok], x[ok])[0, 1] / np.var(x[ok], ddof=1)) if ok.sum() > 150 else None,
                rev=float(rev[-1]), rev_yoy=float(rev[-1] / rev[-2] - 1) if len(rev) > 1 and rev[-2] > 0 else None, rev_cagr3=float((rev[-1] / rev[-4]) ** (1 / 3) - 1) if len(rev) > 3 and rev[-4] > 0 else None,
                gross=float(h["盈利能力"][-1] * h["总资产"][-1] / 1e9) if len(h["盈利能力"]) and len(h["总资产"]) else None, ebit=float(eb[-1]) if len(eb) else None, ni=float(h["净利润"][-1] / 1e9),
                cash=float(h["现金"][-1] / 1e9) if len(h["现金"]) and h["现金"][-1] >= 0 else None, debt=float(h["有息负债"][-1] / 1e9) if len(h["有息负债"]) else None, equity=float(h["股东权益"][-1] / 1e9),
                ebit_margins=tuple(float(u / w) if w > 0 else None for u, w in zip(eb, rev[-q:] if q else ())), revs=tuple(float(w) for w in rev))))
    return out, n


def value(rows) -> pd.DataFrame:
    out = []
    for d, t, sp, r12, f in rows:
        kind, _ = classify(f)
        a = ROUTES[kind][0]
        r = run_method(a, f, kind) if a else None
        if r and r.status == "ok":                       # 只检验原定主方法；退到参考方法的不算
            lo, mid, hi = sorted(r.values)
            out.append((d, t, sp, kind, max(lo, 0), mid, hi, f.price, f.ni / f.mcap, f.rev / f.mcap, r12))
    q = pd.DataFrame(out, columns=["d", "t", "标普", "类型", "lo", "mid", "hi", "px", "ey", "sy", "r12"])
    q["vp"] = q["mid"] / q["px"]
    return q


def half(t: str) -> int:
    return zlib.crc32(t.encode()) % 2


def naive(q: pd.DataFrame) -> pd.Series:
    """朴素基准：标定段同类企业的中位倍数（银行用 PB，其余用 EV/营收）× 自己的分母。"""
    mult = q[q["段"] == "标定"].groupby("类型")["倍数"].median()
    return (q["类型"].map(mult) * q["分母"] - q["净债务"]) / q["股数"]


def excess(z: pd.DataFrame, col: str, days=None) -> tuple[float, float, int]:
    z = z.dropna(subset=[col, "r12"])
    z = z if days is None else z[z["d"].isin(days)]
    z = z.assign(x=z["r12"] - z.groupby("d")["r12"].transform("mean"), p=z.groupby("d")[col].rank(pct=True))
    hi = z[z["p"] > .8].groupby("d")["x"].mean() - COST
    return (np.nan, np.nan, 0) if len(hi) < 3 else (float(hi.mean()), float(nw(hi, 3 if days is None else 0)), len(hi))


def main() -> int:
    rows, n = build(Path(sys.argv[1]))
    q = value(rows)
    f = {(d, t): x for d, t, _, _, x in rows}
    x = [f[a, b] for a, b in zip(q["d"], q["t"])]
    bank = q["类型"] == "银行"
    q["股数"], q["净债务"] = [z.shares for z in x], [0.0 if z.business == "bank" else z.net_debt or 0.0 for z in x]
    q["分母"] = [z.equity if z.business == "bank" else z.rev for z in x]
    q["倍数"] = (q["px"] * q["股数"] + q["净债务"]) / q["分母"].where(q["分母"] > 0)
    late, odd = q["d"] >= SPLIT, q["t"].map(half) == 1
    q["段"] = np.select([q["标普"] & ~late, q["标普"] & late, ~q["标普"] & ~odd & ~late, ~q["标普"] & odd & ~late, ~q["标普"] & odd & late], ["标定", "甲", "标定", "乙", "丙"], "未用")
    q["nv"] = naive(q) / q["px"]
    err = lambda s: float(np.log(s.clip(lower=.05)).abs().median())  # noqa: E731
    L = [f"#71 智能估值引擎时点回测，第二版（引擎 {P.VERSION}，参数已冻结）", "", "一、样本", f"标普 500 股票-季度候选 {n['候选']}，入选 {n['入选']}（{n['入选'] / n['候选']:.0%}）。没进来的原因：" + "；".join(f"{k} {v}" for k, v in n.items() if k not in ("候选", "入选")) + "。",
         "段：" + "；".join(f"{k} {len(g)} 个样本 / {g['t'].nunique()} 只" for k, g in q.groupby("段") if k != "未用"), "",
         "二、估值误差（误差 = |ln(价值÷市价)| 的中位数，越小越好；市价本身不是“真实价值”，只能检验有没有系统偏差）", "类型｜段｜样本｜价值÷市价中位数｜误差｜朴素基准误差｜现价落在区间内"]
    ok = {}
    for k, g in q.groupby("类型"):
        v = []
        for s in ("标定", "甲", "乙", "丙"):
            z = g[g["段"] == s]
            if len(z) < 30:
                L.append(f"{k}｜{s}｜{len(z)}｜样本太少")
                continue
            m, e, b = float(z["vp"].median()), err(z["vp"]), err(z["nv"].dropna())
            L.append(f"{k}｜{s}｜{len(z)}｜{m:.2f}｜{e:.2f}｜{b:.2f}｜{((z['px'] >= z['lo']) & (z['px'] <= z['hi'])).mean():.0%}")
            if s != "标定" and len(z) >= 200:
                v.append(.67 <= m <= 1.5 and e < b)
        ok[k] = len(v) >= 2 and all(v)
        L.append(f"  → {'通过' if ok[k] else '没有通过'}事先写定的偏差标准")
    L += ["", "三、便宜的前 20%，12 个月相对同池等权的超额（扣 0.20%）", "分组｜段｜指标｜全部季度（窗口重叠，NW-t）｜每年 6 月底一批（不重叠，t）"]
    good = {}
    for k in ["全部类型", *q["类型"].unique()]:
        for s in ("标定", "甲", "乙", "丙"):
            z = q[(q["段"] == s) & ((q["类型"] == k) | (k == "全部类型"))]
            cnt = z.groupby("d").size()
            z = z[z["d"].isin(cnt[cnt >= 25].index)]
            for c, nm in (("vp", "引擎"), ("ey", "盈利收益率"), ("sy", "营收÷市值")):
                a, t, m = excess(z, c)
                b, u, h = excess(z, c, [d for d in z["d"].unique() if pd.Timestamp(d).month == 6])
                if m:
                    L.append(f"{k}｜{s}｜{nm}｜{a:+.1%}（t {t:+.1f}，{m} 批）｜" + (f"{b:+.1%}（t {u:+.1f}，{h} 批）" if h else "不足 3 批"))
                    if c == "vp" and s != "标定":
                        good.setdefault(k, []).append(a > 0 and t > 2.58)
    win = [k for k, v in good.items() if len(v) == 3 and all(v) and (k == "全部类型" or ok.get(k))]
    L += ["", "四、结论", "通过偏差标准：" + ("、".join(k for k, v in ok.items() if v) or "没有") + "。", "允许给方向（VALIDATED）：" + ("、".join(k for k in win if k != "全部类型") or "没有，所有方向都输出 unavailable，权重 0") + "。",
          "局限：年度财报，更新比季度慢；现金不含短期投资，净债务偏高；REIT、发电公用（缺折旧）、分部估值、PEG、IPO 类没有检验；样本 B 有幸存者偏差；拆股由股数跳变推断（重点股票用 Alpaca 官方记录）；缺字段的样本被剔除，结果偏向数据完整的公司。不构成投资建议。"]
    text = "\n".join(L) + "\n"
    (ROOT / "backtests" / "results" / "71_valuation_pit.txt").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
