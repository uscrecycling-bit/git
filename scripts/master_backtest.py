"""三位选股大师统一回测 + 今日候选（在 GitHub 上跑：.github/workflows/masters.yml）。

统一标准（CLAUDE.md）：月末收盘出信号 → 次日开盘买入 → 持有 H 个月后次日开盘卖出；单边 0.10%；
股票池 = 当时的标普 500 成分股（含后来退市的）；价格 Alpaca 单源（2016 起）；基本面按 SEC 申报日。
每月一批，前 20 名等权，对比同池等权（超额）和 SPY；发现期 = 退出日在 2021-01-01 前，验证期 = 入场日在其后（split_cohorts）；
重叠批次用 Newey–West t，新想法要求验证期 p<0.01。每位大师测两种：只按大师 / 大师 + 底部条件。
输出：shared/选股大师回测.md、shared/选股大师候选.md、data/signals/选股大师.csv（观察，0 票）、data/masters/回测.json。
用法：python scripts/master_backtest.py <prices_alpaca.pkl> <fundamentals_pit.parquet>
"""
from __future__ import annotations

import io
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import backtest_utils as bu  # noqa: E402
from quant_lab import master_screens as ms  # noqa: E402

SPLIT = pd.Timestamp("2021-01-01")
COST, TOP, HOLDS = 0.001, 20, (1, 3, 6, 12)
MEMBERS_URL = "https://raw.githubusercontent.com/fja05680/sp500/master/S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv"


def members() -> pd.DataFrame:
    import requests

    r = requests.get(MEMBERS_URL, timeout=60)
    r.raise_for_status()
    d = pd.read_csv(io.StringIO(r.text), parse_dates=["date"]).sort_values("date")
    d["set"] = d["tickers"].str.replace(".", "-", regex=False).str.split(",").apply(set)
    return d[["date", "set"]].set_index("date")


def p_two_sided(t: float) -> float:
    return math.erfc(abs(t) / math.sqrt(2)) if np.isfinite(t) else np.nan


def run(o, c, raw, fund, mem, sector):
    idx = c.index
    me = pd.Series(idx, index=idx).groupby(idx.to_period("M")).last()
    rebal = pd.DatetimeIndex(me.values)
    rebal = rebal[(rebal >= idx[0] + pd.Timedelta(days=370))]
    P = ms.asof(fund, rebal)
    if "股东权益" not in P or "F分数" not in P:
        return None, rebal, None, None
    shares = _shares(fund, rebal)
    mcap = shares.reindex(index=rebal, columns=c.columns) * raw.reindex(rebal)
    S = ms.scores(P, mcap, sector)
    bot = ms.bottom(c).reindex(rebal)

    def mem_at(d):
        i = mem.index.searchsorted(d, side="right") - 1
        return mem["set"].iloc[i] if i >= 0 else set()

    spy = "SPY" if "SPY" in o.columns else None
    res, cover = {}, {}
    for H in HOLDS:
        for name in ms.MASTERS:
            for variant in ("大师", "大师+底部"):
                rows = []
                for d in rebal:
                    a = idx.searchsorted(d, side="right")
                    b = idx.searchsorted(d + pd.DateOffset(months=H), side="right")
                    if b >= len(idx):
                        continue
                    pool = [t for t in mem_at(d) if t in o.columns and np.isfinite(o.iat[a, o.columns.get_loc(t)])]
                    if len(pool) < 300:
                        continue
                    allowed = set(pool)
                    if variant == "大师+底部":
                        allowed &= set(bot.loc[d][bot.loc[d].fillna(False)].index)
                    picks = ms.pick(S[name].loc[d], TOP, allowed)
                    if H == 1 and variant == "大师":
                        cover.setdefault(name, []).append(S[name].loc[d].reindex(pool).notna().mean())
                    if len(picks) < 5:
                        continue
                    ex_all = bu.exit_prices(o, c, a, b, pool)
                    r_all = ex_all / o.iloc[a][pool] - 1
                    r_pick = r_all[picks]
                    r_spy = (o[spy].iloc[b] / o[spy].iloc[a] - 1) if spy else np.nan
                    rows.append({"d": d, "n": len(picks), "策略": r_pick.mean() - 2 * COST, "同池": r_all.mean() - 2 * COST,
                                 "SPY": r_spy, "超额": r_pick.mean() - r_all.mean()})
                if rows:
                    res[(H, name, variant)] = pd.DataFrame(rows).set_index("d")
    return res, rebal, S, cover


def _shares(fund, rebal):
    s = fund[fund["field"] == "股数"].rename(columns={"value": "v"})
    out = {}
    left = pd.DataFrame({"date": pd.DatetimeIndex(rebal).astype("datetime64[ns]")})
    for tk, e in s.groupby("ticker"):
        e = e[["filed", "v"]].sort_values("filed").rename(columns={"filed": "date"})
        e["date"] = pd.to_datetime(e["date"]).astype("datetime64[ns]")
        e["_t"] = e["date"]
        m = pd.merge_asof(left, e, on="date", direction="backward")
        out[tk] = m["v"].where((m["date"] - m["_t"]).dt.days <= 450).to_numpy()
    return pd.DataFrame(out, index=pd.DatetimeIndex(rebal))


def summarize(res, sessions):
    lines, js = [], {}
    for (H, name, variant), df in sorted(res.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][0])):
        disc, val = bu.split_cohorts(df.index, H, SPLIT, sessions=sessions)
        row = {"H": H, "大师": name, "版本": variant}
        cells = []
        for lab, part in (("发现期", df[disc]), ("验证期", df[val])):
            ex = part["超额"]
            t = bu.newey_west_t(ex, max(0, H - 1))
            p = p_two_sided(t)
            ann = (1 + ex.mean()) ** (12 / H) - 1 if len(ex) else np.nan
            vs = (part["策略"] - part["SPY"]).mean()
            row[lab] = {"批数": int(len(ex)), "超额每期": float(ex.mean()) if len(ex) else None, "年化": float(ann) if len(ex) else None,
                        "NW_t": float(t) if np.isfinite(t) else None, "p": float(p) if np.isfinite(p) else None,
                        "跑赢比例": float((ex > 0).mean()) if len(ex) else None, "对SPY每期": float(vs) if len(ex) else None,
                        "平均只数": float(part["n"].mean()) if len(part) else None}
            cells.append(f"{len(ex)} 批，超额 {ex.mean():+.2%}/期（年化 {ann:+.1%}），NW-t {t:+.1f}，p {p:.3f}，跑赢 {(ex > 0).mean():.0%}，对 SPY {vs:+.2%}/期"
                         if len(ex) else "无样本")
        v = row["验证期"]
        ok = v["p"] is not None and v["p"] < .01 and (v["超额每期"] or 0) > 0 and (row["发现期"]["超额每期"] or 0) > 0
        row["结论"] = "✅ 通过" if ok else ("🟡 方向对但不显著" if (v["超额每期"] or 0) > 0 and (row["发现期"]["超额每期"] or 0) > 0 else "❌ 未通过")
        lines.append(f"| {name} | {variant} | {H} 个月 | {cells[0]} | {cells[1]} | {row['结论']} |")
        js[f"{name}|{variant}|{H}"] = row
    return lines, js


def candidates(S, c, rebal, sector, names, pool=None) -> tuple[list[str], list[dict]]:
    """本月候选；pool = 当前标普 500 成分（和回测同一个池子，避免小盘股混进来）。"""
    d = rebal[-1]
    bot = ms.bottom(c).iloc[-1]
    last_day = c.index[-1]
    L, sig = [], []
    for name in ms.MASTERS:
        picks = ms.pick(S[name].loc[d], TOP, pool)
        L += [f"## {name}（标普 500 里前 {TOP}，{d:%Y-%m-%d} 月末数据）", "",
              "| # | 代码 | 行业 | 底部 | 离 52 周高 | 站上 20 日线 |", "|---:|---|---|---|---:|---|"]
        for i, t in enumerate(picks, 1):
            cc = c[t].dropna()
            dd = cc.iloc[-1] / cc.tail(252).max() - 1 if len(cc) else np.nan
            above = bool(len(cc) >= 20 and cc.iloc[-1] > cc.tail(20).mean())
            b = bool(bot.get(t, False))
            L.append(f"| {i} | {t} | {names.get(t) or sector.get(t, '')} | {'✅ 底部' if b else '—'} | {dd:+.0%} | {'是' if above else '否'} |")
            sig.append({"日期": f"{last_day:%Y-%m-%d}", "代码": t, "方向": "多", "强度": TOP + 1 - i, "止损": "",
                        "模型": f"大师-{name}{'+底部' if b else ''}", "状态": "观察"})
        L.append("")
    return L, sig


def main(argv: list[str]) -> int:
    pk, fq = Path(argv[0]), Path(argv[1])
    panel = pd.read_pickle(pk)
    px = panel.get("prices", panel)
    o, c = px["Open"].sort_index(), px["Close"].sort_index()
    raw = px.get("RawClose", c).sort_index()
    fund = pd.read_parquet(fq)
    sm = ROOT / "data" / "sector_map.csv"
    sector = pd.read_csv(sm).set_index("代码")["行业ETF"].to_dict() if sm.is_file() else {}
    mem = members()
    res, rebal, S, cover = run(o, c, raw, fund, mem, sector)
    md = ROOT / "shared" / "选股大师回测.md"
    if res is None:
        md.write_text("# 选股大师回测\n\n基本面库还没有大师字段（股东权益、F 分数等）。请先重跑基本面工作流（build_fundamentals），再跑本回测。\n", encoding="utf-8")
        print("缺大师字段，先重跑基本面")
        return 0
    lines, js = summarize(res, o.index)
    cov = "，".join(f"{k} {np.mean(v):.0%}" for k, v in cover.items())
    L = ["# 选股大师回测（格林布拉特 / 皮奥特洛斯基 / 林奇）", "",
         f"更新 {pd.Timestamp.today():%Y-%m-%d}。月末信号 → 次日开盘买，持有 H 个月，单边 0.10%；池子 = 当时标普 500 成分（含退市）；Alpaca 价格 {c.index[0]:%Y-%m} 起；基本面按 SEC 申报日。",
         f"前 {TOP} 名等权 vs 同池等权（超额）；发现期 = 2021 年前退出，验证期 = 2021 年起入场；NW-t；通过 = 两期超额都为正且验证期 p<0.01。",
         f"每月池内有大师分数的比例（覆盖率）：{cov}。", "",
         "| 大师 | 版本 | 持有 | 发现期 | 验证期 | 结论 |", "|---|---|---|---|---|---|"] + lines + [
         "", "怎么用：这些只是**候选信号**，入选后还要看技术面、资金面、情绪面综合判断（用户 2026-12-06）。✅ 才能在 `data/model_registry.json` 改状态。不构成投资建议。"]
    md.write_text("\n".join(L) + "\n", encoding="utf-8")
    (ROOT / "data" / "masters").mkdir(parents=True, exist_ok=True)
    (ROOT / "data" / "masters" / "回测.json").write_text(json.dumps(js, ensure_ascii=False, indent=1), encoding="utf-8")
    names = {}
    nm = ROOT / "data" / "universe_liquid.csv"
    if nm.is_file():
        u = pd.read_csv(nm)
        if {"ticker", "name"} <= set(u.columns):
            names = dict(zip(u["ticker"], u["name"]))
    cur = mem["set"].iloc[-1] if len(mem) else None
    C, sig = candidates(S, c, rebal, sector, names, set(cur) & set(c.columns) if cur else None)
    (ROOT / "shared" / "选股大师候选.md").write_text("\n".join(
        ["# 选股大师候选（每月更新）", "", "三位大师各自的前 20 名；✅ 底部 = 离 52 周高点跌 ≥20% 且重新站上 20 日线（好股票底部建仓的候选）。",
         "这是**候选池**，买不买看技术、资金、情绪综合判断。回测见 `shared/选股大师回测.md`。💭 观察，不构成投资建议。", ""] + C), encoding="utf-8")
    out = ROOT / "data" / "signals" / "选股大师.csv"
    new = pd.DataFrame(sig)
    if out.is_file() and len(new):
        new = pd.concat([pd.read_csv(out, dtype=str), new.astype(str)]).drop_duplicates(["日期", "代码", "模型"], keep="last")
    if len(new):
        new.to_csv(out, index=False)
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
