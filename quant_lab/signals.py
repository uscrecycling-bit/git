"""统一信号格式（见 shared/统一训练方案.md 第五节）：data/signals/{模型名}.csv
列：日期, 代码, 方向(多/空/中性), 强度(0–100), 止损, 模型, 状态(有效/部分有效/观察/无效)"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "data" / "signals"
COLS = ["日期", "代码", "方向", "强度", "止损", "模型", "状态"]
WEIGHT = {"有效": 2, "部分有效": 1, "观察": 1, "无效": 0}


def retired() -> set[str]:
    """已退役的旧模型（data/retired_models.json，用户 2026-12-22：不再使用原有的模型）。文件缺失 = 没有退役。"""
    p = DIR.parent / "retired_models.json"
    return set(json.loads(p.read_text(encoding="utf-8")).get("退役", {})) if p.is_file() else set()


def write(model: str, rows: list[dict], day) -> Path:
    """写入当天信号；同一天重跑会覆盖当天的行，保留历史。退役模型不再写新信号，原文件一行不动。"""
    old_models = retired()
    left = [r for r in rows if r.get("模型", model) not in old_models]
    if model in old_models or (rows and not left):
        return DIR / f"{model}.csv"
    rows = left
    DIR.mkdir(parents=True, exist_ok=True)
    day = pd.Timestamp(day).strftime("%Y-%m-%d")
    new = pd.DataFrame([{**r, "日期": day, "模型": r.get("模型", model)} for r in rows], columns=COLS)
    p = DIR / f"{model}.csv"
    if p.exists():
        old = pd.read_csv(p, dtype={"日期": str})
        new = pd.concat([old[old["日期"] != day], new], ignore_index=True)
    new.to_csv(p, index=False)
    return p


def load_all() -> pd.DataFrame:
    if not DIR.exists():
        return pd.DataFrame(columns=COLS)
    parts = [pd.read_csv(p, dtype={"日期": str}) for p in sorted(DIR.glob("*.csv"))]
    parts = [p for p in parts if len(p)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLS)


VALIDATED = ("有效", "部分有效")


def consensus(sig: pd.DataFrame, max_age_days: int = 3, statuses=None) -> pd.DataFrame:
    """第 1 阶段投票：有效 2 票、部分有效/观察 1 票、无效 0 票；只用每个模型最近一天、且不超过 max_age_days 天的信号。
    statuses：只统计这些状态的模型（ChatGPT 审查后：已验证的和观察中的要分开投票，不能混在一起）。"""
    if statuses is not None and not sig.empty:
        sig = sig[sig["状态"].isin(statuses)]
    sig = drop_demoted(sig)
    if sig.empty:
        return pd.DataFrame(columns=["代码", "看多", "看空", "净票", "共识", "模型"])
    sig = sig.copy()
    sig["日期"] = pd.to_datetime(sig["日期"])
    latest = sig.groupby("模型")["日期"].transform("max")
    sig = sig[(sig["日期"] == latest) & (sig["日期"] >= sig["日期"].max() - pd.Timedelta(days=max_age_days))]
    sig["票"] = sig["状态"].map(WEIGHT).fillna(0)
    rows = []
    for t, g in sig.groupby("代码"):
        up = g.loc[g["方向"] == "多", "票"].sum()
        dn = g.loc[g["方向"] == "空", "票"].sum()
        net = up - dn
        label = "分歧（降仓）" if up > 0 and dn > 0 else "偏多" if net >= 2 else "偏空" if net <= -2 else "中性/单一信号"
        rows.append({"代码": t, "看多": up, "看空": dn, "净票": net, "共识": label,
                     "模型": "、".join(f"{m}{'↑' if d == '多' else '↓' if d == '空' else '·'}" for m, d in zip(g["模型"], g["方向"]))})
    return pd.DataFrame(rows).sort_values(["净票", "看多"], ascending=False)


def drop_demoted(sig: pd.DataFrame) -> pd.DataFrame:
    """模型成绩单自动降级的模型不再计票（data/model_registry.json，由 scripts/model_scorecard.py 维护）；退役的旧模型也不计票。"""
    out = retired()
    if out and not sig.empty:
        sig = sig[~sig["模型"].isin(out)]
    p = DIR.parent / "model_registry.json"
    if sig.empty or not p.exists():
        return sig
    try:
        reg = json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        return sig
    bad = {m for m, v in reg.items() if v.get("live_status") in ("自动降级", "退役")}
    return sig[~sig["模型"].isin(bad)] if bad else sig
