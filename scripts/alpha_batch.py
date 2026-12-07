"""AQMRE 任务 43：候选因子批量检验（日频、统一口径、自动登记）。

口径：t 日收盘信号 → t+1 开盘买 → t+1+h 开盘卖，单边 0.10%；超额 = 减去当日股票池平均；
股票池 = 时点标普 500 成分（含已退市，月初名单）且收盘价 ≥ 5 美元；持有期 5、20 个交易日；
发现 / 验证分界 2021-01-01（按实际成交日隔离）；研究数据截到封存段 2025-07-01 之前；
每个因子 × 持有期都进 data/research/test_registry.csv，受 data/research/budgets.csv 的试验预算约束；
族内 Holm p < 0.01 且两段同号、验证期 n ≥ 30 才有晋级资格（之后每月封存段只复核一次）。
所有因子都是“观察”，不改任何权重。

用法：python scripts/alpha_batch.py --cache data_cache/prices_spliced.pkl --manifest data/prices_manifest.json \
        [--finra data_cache/finra_short.parquet] [--fundamentals data_cache/fundamentals_pit.parquet]
"""
from __future__ import annotations

from argparse import ArgumentParser
from importlib import import_module
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]

from quant_lab import research_protocol as rp  # noqa: E402

SPLIT = pd.Timestamp("2021-01-01")
HORIZONS = (5, 20)
UNIVERSE = "PIT 标普 500（含退市）"
LIQUID = "约 3000 流动池"   # 收盘价 ≥ 5 且 20 日成交额中位数不低于当日全市场 20% 分位（同每月 IC 扩展池）
REPORT = ROOT / "shared" / "研究" / "Alpha批量检验.md"
HYPOTHESES = {
    "日频·经典技术": "学术与共振榜的价格 / 成交量信号（动量、反转、低波动、52 周高点、趋势模板等）对未来 5/20 日超额收益有横截面排序能力",
    "日频·候选TA/MA": "candidate_factors 的技术第二批与资金因子（残差动量、隔夜动量、MAX、OBV 背离、量价相关等）有横截面排序能力",
    "日频·暗池": "FINRA 场外卖空 / 场外成交结构反映知情交易，对未来超额收益有排序能力（方向待检验）",
    "日频·基本面": "按申报日可得的基本面（SUE、应计、资产增长、盈利能力、回购）对未来超额收益有排序能力",
}


def liquid_mask(p: dict) -> pd.DataFrame:
    """当日可得：原始收盘价 ≥ 5、20 日成交额中位数 ≥ 当日横截面 20% 分位。"""
    dollar = (p["RawClose"] * p["Volume"]).rolling(20, min_periods=15).median()
    ok = p["RawClose"].ge(5) & dollar.gt(0)
    cut = dollar.where(ok).quantile(0.2, axis=1)
    return ok & dollar.ge(cut, axis=0)


def pit_mask(members: pd.Series, index: pd.DatetimeIndex, columns) -> pd.DataFrame:
    """每个交易日用“该日之前最近一次”的成分名单（不用当日之后的变动）。"""
    pos = members.index.searchsorted(index, side="left") - 1
    rows = []
    for p in pos:
        s = members.iloc[p] if p >= 0 else frozenset()
        rows.append([c in s for c in columns])
    return pd.DataFrame(rows, index=index, columns=columns)


def families(p, spy, finra=None, fund=None) -> dict:
    from quant_lab import candidate_factors as cf
    from quant_lab import extra_factors as xf
    legacy = import_module("51_simons_ic_monthly")
    C, O, V = p["Close"], p["Open"], p["Volume"]
    f32 = lambda d: {k: v.astype("float32") for k, v in d.items()}  # noqa: E731  省内存（约 3000 只时）
    out = {"日频·经典技术": f32(legacy.signals(O, p["High"], p["Low"], C, V, spy))}
    cand = {}
    cand.update(cf.ta_factors2(C, O, spy))
    cand.update(cf.ma_factors(C, V))
    out["日频·候选TA/MA"] = f32(cand)
    if finra is not None:
        out["日频·暗池"] = f32(xf.darkpool_factors(finra, C, V))
    if fund is not None:
        out["日频·基本面"] = f32(xf.fundamental_factors(fund, C.index, C.columns))
    return out


def report(results: list[dict], universe: str = UNIVERSE) -> str:
    ok = rp.promotable()
    lines = [f"# Alpha 批量检验 · {universe}（AQMRE 任务 43，自动生成）", "",
             f"口径：{universe}；收盘信号 → 次日开盘、持有 {'/'.join(map(str, HORIZONS))} 日开盘退出、单边 0.10%；"
             f"发现期 / 验证期分界 {SPLIT.date()}；研究数据截到 {rp.SEAL_START.date()} 之前；IC = 每日 Spearman（对超额收益）；"
             "NW 滞后 ≥ 持有期。全部为“观察”，0 票。", ""] + ([
             "⚠️ **幸存者偏差**：价格面板只含现存股票和曾经的标普成分（含已退市），已退市的非标普小盘股不在里面。"
             "这个股票池的结果只作线索，走完验证线也不能直接晋级，须在时点标普 500（含退市）上复现。", ""]
             if universe != UNIVERSE else []) + [
             "| 研究族 | 因子 | 持有期 | 发现 IC | 发现 t | 验证 IC | 验证 t | 验证 n | 验证多空 |", "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(results, key=lambda r: -abs(r["验证期"]["NW_t"]) if np.isfinite(r["验证期"]["NW_t"]) else 0):
        d, v = r["发现期"], r["验证期"]
        lines.append(f"| {r['族']} | {r['因子']} | {r['h']} | {d['IC均值']:.4f} | {d['NW_t']:.2f} | {v['IC均值']:.4f} | "
                     f"{v['NW_t']:.2f} | {v['n']} | {v['多空均值']:.4%} |")
    lines += ["", "## 取得晋级资格（两段同号、验证期 n ≥ 30、族内 Holm p < 0.01）", ""]
    if ok.empty:
        lines.append("无。")
    else:
        for _, x in ok.iterrows():
            lines.append(f"- {x['研究族']} · {x['因子']} · {x['持有期']}：验证期均值 {x['均值']:.4f}，Holm p = {x['holm_族内']:.2g}")
    lines += ["", "有资格的因子由每月工作流在封存段上复核一次（`shared/研究/封存段复核.md`），是否升级由用户决定。"]
    return "\n".join(lines) + "\n"


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--finra", type=Path)
    ap.add_argument("--fundamentals", type=Path)
    ap.add_argument("--only", help="只跑某个研究族（调试用）")
    ap.add_argument("--seal-review", action="store_true",
                    help="只对本股票池里取得晋级资格、还没复核过的变体做封存段复核（每个只做一次）")
    ap.add_argument("--pool", choices=["pit", "liquid"], default="pit",
                    help="pit = 时点标普 500（含退市）；liquid = 约 3000 流动池（研究族名加后缀，单独预算）")
    cfg = ap.parse_args()
    mic = import_module("monthly_ic_data_center")
    legacy = import_module("51_simons_ic_monthly")
    p, spy, info = mic.load_data(cfg.cache, cfg.manifest)
    members = legacy.load_members()
    if members is None or members.empty:
        raise SystemExit("需要时点标普成分名单")
    if cfg.pool == "pit":
        ever = set().union(*members.values)
        cols = [c for c in p["Close"].columns if c in ever]
        p = {k: v[cols] for k, v in p.items()}
        universe = pit_mask(members, p["Close"].index, cols) & p["RawClose"].ge(5)
        uname, suffix = UNIVERSE, ""
    else:
        cols = list(p["Close"].columns)
        universe = liquid_mask(p)
        uname, suffix = LIQUID, "·约3000流动池"
    idx = p["Close"].index
    print(f"股票 {len(cols)}（曾为成分），交易日 {len(idx)}，{idx[0].date()}–{idx[-1].date()}", flush=True)
    finra = pd.read_parquet(cfg.finra) if cfg.finra and cfg.finra.exists() else None
    fund = pd.read_parquet(cfg.fundamentals) if cfg.fundamentals and cfg.fundamentals.exists() else None
    fams = families(p, spy, finra, fund)
    if cfg.seal_review:
        pend = rp.pending_seal_reviews()
        pend = pend[(pend["研究"] == "alpha_batch")] if not pend.empty else pend
        done = []
        for _, row in pend.iterrows():
            base = str(row["研究族"])[: len(str(row["研究族"])) - len(suffix)] if suffix else str(row["研究族"])
            if (suffix and not str(row["研究族"]).endswith(suffix)) or base not in fams or row["因子"] not in fams[base]:
                continue
            h = int(str(row["持有期"]).rstrip("日"))
            v = rp.seal_study(fams[base][row["因子"]].reindex(index=idx, columns=cols), p["Open"], p["Close"],
                              horizon=h, family=row["研究族"], study="alpha_batch", factor=row["因子"],
                              params=row["参数"], universe=universe, universe_name=uname,
                              horizon_label=row["持有期"], data_sha=info.get("sha256_unzipped", ""))
            done.append(f"{row['因子']} {row['持有期']}：封存段 IC {v['IC均值']:.4f} t={v['NW_t']:.2f} n={v['n']}")
        out = ROOT / "shared" / "研究" / "封存段复核.md"
        out.write_text(rp.seal_report(), encoding="utf-8")
        print("封存段复核：", done or "无", flush=True)
        return
    results = []
    for base, factors in fams.items():
        if cfg.only and base != cfg.only:
            continue
        fam = base + suffix
        st = rp.budget_status(fam)
        if st["预算"] is None:
            rp.set_budget(fam, len(factors) * len(HORIZONS), hypothesis=HYPOTHESES[base],
                          note=f"任务 43 首轮：{len(factors)} 个因子 × 持有期 {HORIZONS}，参数沿用现有定义、不调参")
        for name, sig in factors.items():
            for h in HORIZONS:
                try:
                    out = rp.run_study(sig.reindex(index=idx, columns=cols), p["Open"], p["Close"], horizon=h,
                                       family=fam, study="alpha_batch", factor=name, split=SPLIT,
                                       universe=universe, universe_name=uname, hypothesis=HYPOTHESES[base],
                                       data_sha=info.get("sha256_unzipped", ""))
                except rp.BudgetExceeded as e:
                    print("超预算，停：", e, flush=True)
                    break
                results.append({"族": fam, "因子": name, "h": f"{h}日", **out["阶段"]})
                v = out["阶段"]["验证期"]
                print(f"{fam} · {name} · {h}日：验证 IC {v['IC均值']:.4f} t={v['NW_t']:.2f} n={v['n']}", flush=True)
    out = REPORT if cfg.pool == "pit" else REPORT.with_name("Alpha批量检验-约3000流动池.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report(results, uname), encoding="utf-8")
    print("报告：", out, flush=True)


if __name__ == "__main__":
    main()
