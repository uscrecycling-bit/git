"""预注册的暗池细化检验（shared/研究/暗池卖空占比细化-预注册-2026-12-07.md）：场外卖空占比20 × 市值三分 / 波动状态。
参数全部固定在预注册里，这个脚本不接受调参。结果进登记表 + shared/研究/暗池卖空占比细化-结果.md。"""
from __future__ import annotations

from argparse import ArgumentParser
from importlib import import_module
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples"), str(ROOT / "scripts")]

from quant_lab import research_protocol as rp  # noqa: E402
from quant_lab import extra_factors as xf  # noqa: E402
from quant_lab.mre.timeseries import rolling_percentile  # noqa: E402

FAMILY = "暗池细化·场外卖空占比20"
FACTOR = "场外卖空占比20"
H = 20
SPLIT = pd.Timestamp("2021-01-01")
PREREG = "shared/研究/暗池卖空占比细化-预注册-2026-12-07.md"
HYP = "场外卖空占比高 → 之后 20 日跑输（负方向），按市值三分与波动状态细化；预注册：" + PREREG
OUT = ROOT / "shared" / "研究" / "暗池卖空占比细化-结果.md"


def variants(p: dict, spy: pd.Series, universe: pd.DataFrame) -> dict:
    dollar = (p["RawClose"] * p["Volume"]).rolling(20, min_periods=15).median().where(universe)
    pct = dollar.rank(axis=1, pct=True)
    vol = spy.pct_change(fill_method=None).rolling(60, min_periods=50).std()
    vpct = rolling_percentile(vol, 756, min_periods=252)
    high = vpct.ge(0.5).reindex(universe.index).fillna(False)
    low = vpct.lt(0.5).reindex(universe.index).fillna(False)
    return {
        "V1 小市值三分之一": universe & pct.lt(1 / 3),
        "V2 中间三分之一": universe & pct.ge(1 / 3) & pct.lt(2 / 3),
        "V3 大市值三分之一": universe & pct.ge(2 / 3),
        "V4 高波动状态": universe.mul(high, axis=0).astype(bool),
        "V5 低波动状态": universe.mul(low, axis=0).astype(bool),
    }


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--finra", type=Path, required=True)
    cfg = ap.parse_args()
    ab = import_module("alpha_batch")
    mic = import_module("monthly_ic_data_center")
    legacy = import_module("51_simons_ic_monthly")
    p, spy, info = mic.load_data(cfg.cache, cfg.manifest)
    members = legacy.load_members()
    ever = set().union(*members.values)
    cols = [c for c in p["Close"].columns if c in ever]
    p = {k: v[cols] for k, v in p.items()}
    idx = p["Close"].index
    universe = ab.pit_mask(members, idx, cols) & p["RawClose"].ge(5)
    sig = xf.darkpool_factors(pd.read_parquet(cfg.finra), p["Close"], p["Volume"])[FACTOR]
    if rp.budget_status(FAMILY)["预算"] is None:
        rp.set_budget(FAMILY, 5, hypothesis=HYP, note="预注册 5 个变体（市值三分 + 高 / 低波动），持有 20 日，不调参")
    lines = ["# 场外卖空占比20 细化检验结果（预注册见 `" + PREREG + "`）", "",
             "预期方向为负。注意：基础因子的验证期已被看过，结论以封存段复核为准。", "",
             "| 变体 | 发现 IC | 发现 t | 验证 IC | 验证 t | 验证 n | 验证多空 |", "|---|---|---|---|---|---|---|"]
    for name, mask in variants(p, spy, universe).items():
        out = rp.run_study(sig, p["Open"], p["Close"], horizon=H, family=FAMILY, study="darkpool_refine",
                           factor=FACTOR, params=name, split=SPLIT, universe=mask, universe_name="PIT 标普 500",
                           hypothesis=HYP, data_sha=info.get("sha256_unzipped", ""))
        d, v = out["阶段"]["发现期"], out["阶段"]["验证期"]
        lines.append(f"| {name} | {d['IC均值']:.4f} | {d['NW_t']:.2f} | {v['IC均值']:.4f} | {v['NW_t']:.2f} | {v['n']} | "
                     f"{v['多空均值']:.3%} |")
        print(name, round(v["IC均值"], 4), round(v["NW_t"], 2), flush=True)
    adj = rp.adjusted()
    adj = adj[adj["研究族"] == FAMILY]
    lines += ["", "族内 Holm（5 个变体）：" + "；".join(f"{x['参数']} {float(x['holm_族内']):.3g}" for _, x in adj.iterrows()),
              "", "取得资格的由每月工作流在封存段复核一次。全部观察、0 票。"]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
