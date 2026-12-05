"""Exploratory, maturity-gated forecast error segmentation for SEE.

Market groups are derived only from forecast-time probabilities/volatility.
Security groups are used only when explicit point-in-time columns exist.
This module diagnoses; it does not train, recalibrate, or change model weights.
"""
from __future__ import annotations

from typing import Iterable

import pandas as pd

from .forecast_review import LABEL, PREDICTION, RETURN, matured_rows
from aoe.task_schema import stable_task_id, validate_task


MARKET_STRESS_CRASH_PROB = 0.40
MARKET_STRESS_VOL = 0.20
MARKET_CORRECTION_UP_PROB = 0.45
MARKET_UPTREND_UP_PROB = 0.60
MIN_GROUP_N = 40
MIN_HALF_N = 20
MAX_HYPOTHESES = 3

INDUSTRY_PIT_COLUMNS = ("industry_pit", "sector_pit", "industry_asof", "sector_asof")
STOCK_TRAIT_PIT_COLUMNS = (
    "market_cap_bucket_pit", "size_bucket_pit", "beta_bucket_pit",
    "volatility_bucket_pit", "liquidity_bucket_pit",
)


def _market_state(frame: pd.DataFrame) -> pd.Series:
    """Classify the forecast-time state, not the subsequently realized regime."""
    up = pd.to_numeric(frame[PREDICTION], errors="coerce")
    crash = pd.to_numeric(frame["预测大跌20"], errors="coerce") if "预测大跌20" in frame else pd.Series(float("nan"), index=frame.index)
    vol = pd.to_numeric(frame["预测波动20"], errors="coerce") if "预测波动20" in frame else pd.Series(float("nan"), index=frame.index)
    state = pd.Series("mixed", index=frame.index, dtype="object")
    stress = crash.ge(MARKET_STRESS_CRASH_PROB) | vol.ge(MARKET_STRESS_VOL)
    state.loc[stress.fillna(False)] = "stress_forecast"
    correction = ~stress.fillna(False) & up.lt(MARKET_CORRECTION_UP_PROB)
    state.loc[correction.fillna(False)] = "correction_forecast"
    uptrend = (~stress.fillna(False) & ~correction.fillna(False)
               & up.ge(MARKET_UPTREND_UP_PROB) & crash.lt(0.30))
    state.loc[uptrend.fillna(False)] = "uptrend_forecast"
    return state


def _loss_metrics(group: pd.DataFrame, complement: pd.DataFrame) -> dict:
    if group.empty:
        return {"n": 0, "brier": None, "complement_n": len(complement),
                "complement_brier": None, "brier_excess": None}
    loss = (group[PREDICTION].astype(float) - group[LABEL].astype(float)).pow(2)
    other_loss = (complement[PREDICTION].astype(float) - complement[LABEL].astype(float)).pow(2)
    other_brier = float(other_loss.mean()) if len(other_loss) else None
    brier = float(loss.mean())
    return {"n": int(len(group)), "brier": brier, "complement_n": int(len(complement)),
            "complement_brier": other_brier,
            "brier_excess": (brier - other_brier) if other_brier is not None else None,
            "mean_probability_error": float((group[PREDICTION] - group[LABEL]).mean()),
            "mean_realized_return": float(group[RETURN].mean()) if RETURN in group else None}


def _available_security_columns(frame: pd.DataFrame) -> dict[str, list[str]]:
    industries = [name for name in INDUSTRY_PIT_COLUMNS if name in frame.columns]
    traits = [name for name in STOCK_TRAIT_PIT_COLUMNS if name in frame.columns]
    return {"industry": industries, "stock_characteristics": traits}


def _group_specs(frame: pd.DataFrame) -> tuple[dict[str, pd.Series], dict]:
    groups = {"forecast_market_state": _market_state(frame)}
    available = _available_security_columns(frame)
    for dimension, columns in available.items():
        for column in columns:
            values = frame[column].astype("string").str.strip()
            groups[f"{dimension}:{column}"] = values
    missing = [name for name, columns in available.items() if not columns]
    return groups, {"available": available, "missing": missing}


def _group_table(frame: pd.DataFrame, groups: dict[str, pd.Series]) -> list[dict]:
    rows = []
    midpoint = len(frame) // 2
    cohorts = (frame.iloc[:midpoint], frame.iloc[midpoint:])
    for dimension, values in groups.items():
        normalized = values.reindex(frame.index).astype("string").fillna("").str.strip()
        for value in sorted(v for v in normalized.unique() if v and v.casefold() not in {"nan", "none", "<na>"}):
            mask = normalized.eq(value)
            sample = frame.loc[mask]
            complement = frame.loc[~mask]
            row = {"dimension": dimension, "group": str(value)}
            row.update(_loss_metrics(sample, complement))
            halves = []
            for cohort in cohorts:
                half_mask = mask.reindex(cohort.index).fillna(False)
                half_sample = cohort.loc[half_mask]
                half_other = cohort.loc[~half_mask]
                halves.append(_loss_metrics(half_sample, half_other))
            row["early"], row["late"] = halves
            row["persistent_error_candidate"] = bool(
                row["n"] >= MIN_GROUP_N
                and min(row["early"]["n"], row["late"]["n"]) >= MIN_HALF_N
                and row["early"]["brier_excess"] is not None
                and row["late"]["brier_excess"] is not None
                and row["early"]["brier_excess"] > 0
                and row["late"]["brier_excess"] > 0
            )
            rows.append(row)
    return sorted(rows, key=lambda item: (
        not item["persistent_error_candidate"],
        -(min(item["early"]["brier_excess"], item["late"]["brier_excess"])
          if item["persistent_error_candidate"] else (item["brier_excess"] or 0)),
        item["dimension"], item["group"],
    ))


def analyze_errors(frame: pd.DataFrame) -> dict:
    """Summarize matured forecast errors and create conservative research hypotheses.

    A hypothesis is queued only with 40+ group observations, 20+ per chronological
    half, and positive Brier excess in both halves. This is exploratory persistence
    screening, not validation; overlapping 20-session targets require block/non-
    overlap treatment in the follow-up.
    """
    valid = matured_rows(frame).dropna(subset=[PREDICTION, LABEL]).sort_index()
    available = _available_security_columns(valid)
    missing = [name for name, columns in available.items() if not columns]
    if valid.empty:
        return {"status": "insufficient_data", "matured_n": 0, "as_of": None,
                "dimensions_available": {"forecast_market_state": True, **available},
                "dimensions_missing": missing, "groups": [], "hypotheses": [],
                "limitations": ["No matured rows with both forecast probability and realized label."]}
    group_series, _ = _group_specs(valid)
    table = _group_table(valid, group_series)
    selected = [row for row in table if row["persistent_error_candidate"]][:MAX_HYPOTHESES]
    hypotheses = []
    for row in selected:
        key = f"{row['dimension']}={row['group']}"
        claim = (f"Within {key}, matured 20-session up-probability Brier loss exceeds its "
                 "same-period complement in both chronological halves.")
        hypotheses.append({
            "hypothesis_id": key, "dimension": row["dimension"], "group": row["group"],
            "claim": claim,
            "diagnostic": {
                "n": row["n"], "brier": row["brier"],
                "complement_brier": row["complement_brier"],
                "early_n": row["early"]["n"], "early_excess": row["early"]["brier_excess"],
                "late_n": row["late"]["n"], "late_excess": row["late"]["brier_excess"],
            },
            "exploratory_only": True,
        })
    limitations = [
        "Market state is a forecast-time proxy computed from saved probabilities/volatility, not a subsequently observed bull/bear label.",
        "Current repository archive is SPY-only; no industry or security identifiers are present.",
        "Overlapping 20-session outcomes are dependent; this screen does not report significance or validate a trading edge.",
    ]
    if missing:
        limitations.append("Industry and/or stock-characteristic dimensions require point-in-time columns; absent dimensions are not imputed.")
    return {
        "status": "ok", "as_of": str(valid.index.max().date()), "horizon_sessions": 20,
        "maturity_rule": "reuse matured_rows: exclude trailing H+1 and require realized labels",
        "matured_n": int(len(valid)),
        "dimensions_available": {"forecast_market_state": True, **available},
        "dimensions_missing": missing,
        "grouping_rule": {
            "stress_forecast": f"predicted crash probability >= {MARKET_STRESS_CRASH_PROB:.2f} OR predicted volatility >= {MARKET_STRESS_VOL:.2f}",
            "correction_forecast": f"not stress and predicted up probability < {MARKET_CORRECTION_UP_PROB:.2f}",
            "uptrend_forecast": f"not stress, predicted up probability >= {MARKET_UPTREND_UP_PROB:.2f}, and predicted crash probability < 0.30",
            "other": "mixed forecast state",
            "security_fields": "only explicit *_pit or *_asof fields; never current metadata",
        },
        "minimum_screen": {"group_n": MIN_GROUP_N, "each_chronological_half_n": MIN_HALF_N,
                           "positive_brier_excess_in_both_halves": True},
        "groups": table, "hypotheses": hypotheses, "limitations": limitations,
    }


def _hypothesis_task(hypothesis: dict) -> dict:
    title = f"Test SEE forecast error concentration: {hypothesis['dimension']}={hypothesis['group']}"
    core = {
        "schema_version": "1.0", "title": title[:160],
        "kind": "forecast_error_hypothesis", "priority": 2,
        "required_capabilities": ["quant_research", "independent_review"],
        "created_by": "see", "exclude_agents": [], "independent_review_required": True,
        "depends_on": [], "preregistration_ref": "shared/待检验.md#see-成熟预测错误分层",
        "expected_artifacts": [
            "non-overlapping or 20-session block-aware out-of-sample test",
            "reproducible data, leakage, and multiple-testing audit",
        ],
        "budget": {"external_api_usd": 0, "max_attempts": 3},
        "description": {"hypothesis": hypothesis["claim"], "diagnostic_only": True,
                        "do_not_change_weights": True},
    }
    core["task_id"] = stable_task_id(core)
    core["description"]["latest_screen"] = hypothesis["diagnostic"]
    return validate_task(core)


def _coverage_task(missing: Iterable[str]) -> dict:
    title = "Add point-in-time per-security forecast and classification fields for SEE error analysis"
    core = {
        "schema_version": "1.0", "title": title, "kind": "forecast_data_coverage", "priority": 2,
        "required_capabilities": ["quant_research", "data_engineering", "independent_review"],
        "created_by": "see", "exclude_agents": [], "independent_review_required": True,
        "depends_on": [], "preregistration_ref": "shared/待检验.md#see-成熟预测错误分层",
        "expected_artifacts": [
            "point-in-time forecast panel schema and provenance",
            "coverage audit for industry and stock characteristics",
            "leakage-safe tests proving no present-day metadata is backfilled",
        ],
        "budget": {"external_api_usd": 0, "max_attempts": 3},
        "description": {
            "hypothesis": "Industry and security-characteristic error differences cannot be reliably measured until the forecast archive stores those attributes as of each forecast date.",
            "missing_dimensions": sorted(set(missing)), "no_new_data_subscription": True,
        },
    }
    core["task_id"] = stable_task_id(core)
    return validate_task(core)


def build_error_tasks(analysis: dict) -> list[dict]:
    """Build bounded, stable AOE tasks from persistent error clusters and data gaps."""
    if analysis.get("status") != "ok":
        return []
    tasks = [_hypothesis_task(item) for item in analysis.get("hypotheses", [])]
    missing = analysis.get("dimensions_missing", [])
    if missing and analysis.get("matured_n", 0) >= 60:
        tasks.append(_coverage_task(missing))
    return tasks


def render_error_markdown(analysis: dict) -> str:
    lines = ["## SEE 成熟预测错误分层", ""]
    if analysis.get("status") != "ok":
        lines += ["成熟样本不足；不生成错误分层假设。", ""]
        return "\n".join(lines)
    lines += [
        f"- 成熟样本：{analysis['matured_n']}（截至 {analysis['as_of']}）",
        f"- 维度可用性：{analysis['dimensions_available']}",
        "- 市场分组是预测时状态代理；行业/个股属性仅允许显式点时字段。",
        "- 下表为探索性 Brier 误差分组，不是显著性结果，也不构成模型或交易判断。",
        "",
        "| 维度 | 分组 | n | Brier | 对照 Brier | 误差差值 | 前半差值 | 后半差值 | 持续候选 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in analysis["groups"]:
        value = lambda x: "—" if x is None else f"{x:+.4f}"
        lines.append(
            f"| {row['dimension']} | {row['group']} | {row['n']} | {value(row['brier'])} | "
            f"{value(row['complement_brier'])} | {value(row['brier_excess'])} | "
            f"{value(row['early']['brier_excess'])} | {value(row['late']['brier_excess'])} | "
            f"{'是' if row['persistent_error_candidate'] else '否'} |"
        )
    lines += ["", "### 自动生成的可检验假设", ""]
    if analysis["hypotheses"]:
        lines += [f"- {item['claim']}（待 AOE 独立复核；非正式因子）" for item in analysis["hypotheses"]]
    else:
        lines.append("- 无分组在预设样本量与两个时间子期持续性筛选中入选。")
    if analysis["dimensions_missing"]:
        lines += ["", f"缺失维度：{', '.join(analysis['dimensions_missing'])}；SEE 会排入点时数据覆盖任务。"]
    lines += ["", "限制：20 日标签重叠，筛选仅用于提出研究假设。后续检验须预注册，采用非重叠样本或 20 日区块方法，并校正多重比较；任何候选在独立样本验证前权重为零。", ""]
    return "\n".join(lines)
