"""财报因子检验（M3）：SEC companyfacts 点时数据 + 历史成分股，按 18_honest_eval 的严格标准检验。

因子：SUE（盈利超预期）、盈利能力（毛利/资产）、应计质量、资产增长、盈利收益率（见 quant_lab/fundamentals_pit.py）
标准：发现期 2013–2020 |t| ≥ 3 且验证期 2021 起方向一致 → 入选（同时列出 |t| ≥ 2 的"候选"）。
另报：验证期多空组合（前 20% − 后 20%）、因子覆盖率、入选因子等权合成后的表现。
需要环境变量 SEC_USER_AGENT。不构成投资建议。
"""
from __future__ import annotations

import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))
from quant_lab import fundamentals_pit as fp  # noqa: E402
from quant_lab import pro_model as pm  # noqa: E402
from quant_lab import sec_edgar as se  # noqa: E402

v2 = importlib.import_module("15_ml_v2")
he = importlib.import_module("18_honest_eval")
DISC = ("2013-01-01", "2021-01-01")
T_PASS, T_CAND = 3.0, 2.0


def fetch_all(tickers: list[str]) -> dict[str, dict]:
    table = json.loads(se._get("https://www.sec.gov/files/company_tickers.json"))
    cik = {r["ticker"].upper().replace(".", "-"): int(r["cik_str"]) for r in table.values()}
    out, t0 = {}, time.time()
    todo = [t for t in tickers if t in cik]
    print(f"SEC：{len(todo)}/{len(tickers)} 只能对上 CIK（退市股多半对不上）", flush=True)
    for i, t in enumerate(todo):
        try:
            facts = se.fetch_company_facts_by_cik(cik[t])
        except Exception as e:  # noqa: BLE001
            print(f"  {t} 取数失败：{e}", flush=True)
            continue
        try:
            q = fp.quarterly_eps(facts)
            out[t] = {"sue": fp.sue_events(q), "ann": fp.annual_events(facts), "sh": fp.shares_events(facts)}
        except Exception as e:  # noqa: BLE001
            print(f"  {t} 解析失败：{e}", flush=True)
        if (i + 1) % 100 == 0:
            print(f"  已处理 {i+1}/{len(todo)}，用时 {time.time()-t0:.0f} 秒", flush=True)
    return out


def fundamental_panels(B) -> tuple[dict, dict[str, pd.DataFrame]]:
    """下载 SEC 数据并生成月度原始因子面板（调仓日 × 股票），供 19 和 20_ml_v3 共用。"""
    rebal, cols, raw_close = B["rebal"], B["cols"], B["raw_close"]
    F = fetch_all(list(cols))
    ann = {t: v["ann"] for t, v in F.items()}
    panels = {"SUE": fp.asof_panel({t: v["sue"] for t, v in F.items()}, "SUE", rebal, 120)}
    for c in ("盈利能力", "应计质量", "资产增长"):
        panels[c] = fp.asof_panel(ann, c, rebal, 450)
    ni = fp.asof_panel(ann, "净利润", rebal, 450)
    sh = fp.asof_panel({t: v["sh"] for t, v in F.items()}, "shares", rebal, 450)
    px = raw_close.reindex(rebal).reindex(columns=ni.columns)
    panels["盈利收益率"] = ni / (sh.reindex(columns=ni.columns) * px).replace(0, np.nan)
    return F, {k: v.reindex(index=rebal, columns=cols) for k, v in panels.items()}


def main():
    members = he.load_members()
    extra, mask = (), None
    if members is not None:
        since = members[members.index >= v2.START]
        extra = sorted(set().union(*since["set"]))
        mask = he.make_mask(members)
    B = v2.build(extra_tickers=extra, member_mask=mask)
    rebal, fwd, elig, cols, sec, raw_close = (B[k] for k in ("rebal", "fwd", "elig", "cols", "sec", "raw_close"))
    res, spy_fwd = he.residual_fwd(B)

    F, panels = fundamental_panels(B)

    L = ["===== 财报因子检验（SEC 点时数据 + 历史成分股） =====", "",
         f"公司数：{len(F)}；调仓月份 {len(rebal)}（{rebal[0].date()} ~ {rebal[-1].date()}）",
         "入选 = 发现期 2013–2020 |t| ≥ 3 且验证期同向；候选 = |t| ≥ 2。IC 对原始收益和残差收益各算一次。", "",
         "  因子        覆盖率   发现期IC     t     验证期IC     t    残差IC(验证)  t    验证多空年化   t     结论"]
    Z, passed = {}, []
    el = elig.reindex(rebal).fillna(False)
    for name, P in panels.items():
        P = P.reindex(index=rebal, columns=cols)
        cov = (P.notna() & el).sum(axis=1) / el.sum(axis=1).replace(0, np.nan)
        z = pm.sector_neutral_z(pm.winsorize(P.where(el)), sec)
        Z[name] = z
        ic = pm.monthly_ic(z, fwd.where(el.reindex(fwd.index)))
        icr = pm.monthly_ic(z, res)
        d, h = ic[(ic.index >= DISC[0]) & (ic.index < DISC[1])], ic[ic.index >= DISC[1]]
        hr = icr[icr.index >= DISC[1]]
        ls, _, _, _ = he.long_short(z, fwd, el, spy_fwd)
        lsh = ls[ls.index >= DISC[1]]
        td, th = he.tt(d), he.tt(h)
        ok = abs(td) >= T_PASS and np.sign(h.mean()) == np.sign(d.mean())
        cand = abs(td) >= T_CAND and np.sign(h.mean()) == np.sign(d.mean())
        if ok:
            passed.append(name)
        tag = "✅ 入选" if ok else ("候选" if cand else "—")
        L.append(f"  {name:<10} {cov.loc[DISC[1]:].mean():6.0%}   {d.mean():+.4f}  {td:5.2f}   {h.mean():+.4f}  {th:5.2f}   "
                 f"{hr.mean():+.4f}  {he.tt(hr):5.2f}   {lsh.mean()*12:+7.1%}  {he.tt(lsh):5.2f}    {tag}")

    L.append("")
    if passed:
        comp = sum(Z[n].fillna(0) for n in passed) / len(passed)
        comp = comp.where(el)
        ic = pm.monthly_ic(comp, fwd.where(el.reindex(fwd.index)))
        ls, hedged, b, lb = he.long_short(comp, fwd, el, spy_fwd)
        lines = []
        he.summarize("入选因子等权合成", ls, hedged, ic, pm.monthly_ic(comp, res), b, lb, lines)
        L += ["入选因子等权合成：" + "、".join(passed)] + lines
    else:
        L.append(f"没有因子达到 |t| ≥ {T_PASS}。")
    L += ["", "说明：覆盖率 = 验证期内有该因子数值的成分股占比（退市股、非美国申报格式的公司常缺数据）。",
          "多空不含交易成本。只有验证期算真实成绩。不构成投资建议。"]
    text = "\n".join(L)
    print(text)
    out = ROOT / "backtests" / "results"
    recent = {k: v.iloc[-36:].stack(future_stack=True) for k, v in Z.items()}  # 只存最近 3 年，控制文件大小
    pd.concat(recent, axis=1).dropna(how="all").round(3).to_csv(out / "fundamental_z.csv.gz", compression="gzip")


if __name__ == "__main__":
    main()
