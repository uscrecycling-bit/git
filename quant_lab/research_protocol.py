"""统一研究协议（SQRC V2.0 任务 41）：封存数据段 + 测试登记表 + 多重检验门槛。

1. 封存段：SEAL_START（2025-07-01）及以后的数据是“最终验证段”。研究、调参、发现期/验证期检验都不得使用；
   只有晋级评审时用 `final_review=True` 跑一次，结果自动登记、标“触碰封存段”。改 SEAL_START 需用户批准。
   注意：每日生产（成绩单、每月 IC 监控、报告）照常用全部数据——封存只约束“研究新候选”。
2. 登记表：data/research/test_registry.csv。每做一次检验追加一行（只追加、不改写），
   多重检验按同一研究族（family）的全部登记次数校正，不能只报告挑出来的那几个。
3. 晋级门槛：两段同号、验证期 n ≥ MIN_N、族内 Holm 校正后 p < ALPHA。
"""
from __future__ import annotations

import csv
import datetime as dt
import math
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from quant_lab.mre.multitest import bh_fdr, holm

ROOT = Path(__file__).resolve().parents[1]
SEAL_START = pd.Timestamp("2025-07-01")
REGISTRY = ROOT / "data" / "research" / "test_registry.csv"
ALPHA = 0.01
MIN_N = 30
FIELDS = ["时间", "提交", "研究族", "研究", "因子", "参数", "股票池", "持有期", "阶段", "开始", "结束",
          "n", "均值", "nw_t", "p", "触碰封存段", "备注"]


class SealedDataError(RuntimeError):
    """研究碰到了封存段。"""


def check_window(end, *, final_review: bool = False) -> None:
    """研究用数据的最后一天（含持有期的退出日）必须早于封存段；晋级评审除外。"""
    if final_review:
        return
    if pd.Timestamp(end) >= SEAL_START:
        raise SealedDataError(f"研究数据用到了 {pd.Timestamp(end).date()}，封存段从 {SEAL_START.date()} 开始；"
                              f"只有晋级评审（final_review=True）才能使用")


def truncate(frame, *, date_level=None, final_review: bool = False):
    """把 DataFrame / Series 截到封存段之前（研究用）；晋级评审原样返回。"""
    if final_review:
        return frame
    idx = frame.index if date_level is None else frame.index.get_level_values(date_level)
    return frame[pd.DatetimeIndex(idx) < SEAL_START]


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def p_from_t(t: float) -> float:
    """正态近似双侧 p（NW-t 样本较大时）。"""
    return math.erfc(abs(t) / math.sqrt(2)) if np.isfinite(t) else float("nan")


def register(*, family: str, study: str, factor: str, phase: str, start, end, n: int, mean: float,
             nw_t: float, p: float | None = None, params: str = "", universe: str = "", horizon: str = "",
             note: str = "", path: Path = REGISTRY) -> dict:
    """追加一行登记；p 不给就按 NW-t 正态近似。"""
    p = p_from_t(nw_t) if p is None else p
    row = {"时间": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "提交": _commit(),
           "研究族": family, "研究": study, "因子": factor, "参数": params, "股票池": universe, "持有期": horizon,
           "阶段": phase, "开始": str(pd.Timestamp(start).date()), "结束": str(pd.Timestamp(end).date()),
           "n": int(n), "均值": float(mean), "nw_t": float(nw_t), "p": float(p),
           "触碰封存段": bool(pd.Timestamp(end) >= SEAL_START), "备注": note}
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    return row


def load(path: Path = REGISTRY) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=FIELDS)


def adjusted(path: Path = REGISTRY, phase: str = "验证期") -> pd.DataFrame:
    """按研究族做 Holm（族内）和全库 BH-FDR；同一因子重复登记的都算进检验次数（防止只报好的）。"""
    r = load(path)
    r = r[r["阶段"] == phase].copy()
    if r.empty:
        return r.assign(holm_族内=[], fdr_全库=[])
    r["holm_族内"] = np.nan
    for fam, g in r.groupby("研究族"):
        r.loc[g.index, "holm_族内"] = holm(g["p"].to_numpy())
    r["fdr_全库"] = bh_fdr(r["p"].to_numpy())
    return r


def promotable(path: Path = REGISTRY) -> pd.DataFrame:
    """满足晋级门槛的（研究, 因子, 持有期）：发现期与验证期均值同号、验证期 n ≥ MIN_N、族内 Holm p < ALPHA、未碰封存段。
    这只是进入“晋级评审”的资格；评审时再用 final_review 跑一次封存段。"""
    r = load(path)
    if r.empty:
        return r
    key = ["研究族", "研究", "因子", "持有期"]
    disc = r[r["阶段"] == "发现期"].drop_duplicates(key, keep="last").set_index(key)["均值"]
    val = adjusted(path)
    val = val[~val["触碰封存段"].astype(bool)].drop_duplicates(key, keep="last").set_index(key)
    val["发现期均值"] = disc.reindex(val.index)
    ok = (np.sign(val["均值"]) == np.sign(val["发现期均值"])) & (val["n"] >= MIN_N) & (val["holm_族内"] < ALPHA)
    return val[ok].reset_index()
