"""AQMRE & SEE Research, Independent Validation, and Champion-vs-Challenger Bridge.

Requirement 5:
- Reuses existing AQMRE (`quant_lab.mre`, `quant_lab.research_protocol`) for sealed-period
  enforcement (`SEAL_START`), Newey–West t-statistics, Holm/BH-FDR multiple testing,
  Deflated Sharpe Ratio (DSR), and walk-forward / same-sample champion vs challenger comparison.
- Reuses SEE feedback semantics to emit structured error-diagnosis / research-hypothesis
  entries for DME (data mining) and AME (algorithm mining) without mutating production
  weights or production registry files unless explicitly directed.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np
import pandas as pd

from quant_lab.mre import deflated_sharpe, holm, newey_west_t
from quant_lab.research_protocol import ALPHA, MIN_N, SEAL_START, check_window, p_from_t, truncate


@dataclass(frozen=True)
class ModelPerformanceSummary:
    model_id: str
    n_obs: int
    start_date: str | None
    end_date: str | None
    mean_return: float | None
    std_return: float | None
    annualized_sharpe: float | None
    nw_t: float | None
    p_value: float | None
    hit_rate: float | None
    max_drawdown: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SEEFeedbackEntry:
    source: str
    target_engine: str  # "DME" (data) or "AME" (algorithm)
    domain: str
    diagnosis: str
    suggested_action: str
    evidence_summary: dict[str, Any]
    can_auto_upgrade_weights: bool = False

    def __post_init__(self) -> None:
        if self.can_auto_upgrade_weights:
            raise ValueError("SEE feedback can NEVER auto-upgrade production SQM weights")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ResearchComparisonReport:
    family: str
    champion_id: str
    challenger_id: str
    n_trials: int
    final_review: bool
    sealed_cutoff: str
    champion: ModelPerformanceSummary
    challenger: ModelPerformanceSummary
    spread_mean: float | None
    spread_nw_t: float | None
    spread_p_raw: float | None
    spread_p_holm: float | None
    challenger_dsr: float | None
    promotion_eligible: bool
    promotion_gate_reasons: tuple[str, ...]
    see_feedback: tuple[SEEFeedbackEntry, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "champion_id": self.champion_id,
            "challenger_id": self.challenger_id,
            "n_trials": self.n_trials,
            "final_review": self.final_review,
            "sealed_cutoff": self.sealed_cutoff,
            "champion": self.champion.to_dict(),
            "challenger": self.challenger.to_dict(),
            "spread_mean": self.spread_mean,
            "spread_nw_t": self.spread_nw_t,
            "spread_p_raw": self.spread_p_raw,
            "spread_p_holm": self.spread_p_holm,
            "challenger_dsr": self.challenger_dsr,
            "promotion_eligible": self.promotion_eligible,
            "promotion_gate_reasons": list(self.promotion_gate_reasons),
            "see_feedback": [item.to_dict() for item in self.see_feedback],
        }


def _finite_round(val: Any, digits: int = 6) -> float | None:
    try:
        x = float(val)
        return round(x, digits) if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def summarize_return_series(
    model_id: str,
    returns: pd.Series,
    *,
    periods_per_year: int = 252,
) -> ModelPerformanceSummary:
    clean = pd.to_numeric(returns, errors="coerce").dropna()
    n = int(len(clean))
    if n == 0:
        return ModelPerformanceSummary(model_id, 0, None, None, None, None, None, None, None, None, None)
    idx = pd.DatetimeIndex(clean.index)
    mean_v = float(clean.mean())
    std_v = float(clean.std(ddof=1)) if n > 1 else float("nan")
    sharpe = (mean_v / std_v) * math.sqrt(periods_per_year) if (n > 1 and std_v > 0) else float("nan")
    t_val = float(newey_west_t(clean)) if n >= 3 else float("nan")
    p_val = p_from_t(t_val) if math.isfinite(t_val) else float("nan")
    hit = float((clean > 0).mean())
    equity = (1.0 + clean).cumprod()
    dd = (equity / equity.cummax() - 1.0).min()
    return ModelPerformanceSummary(
        model_id=model_id,
        n_obs=n,
        start_date=idx.min().date().isoformat(),
        end_date=idx.max().date().isoformat(),
        mean_return=_finite_round(mean_v),
        std_return=_finite_round(std_v),
        annualized_sharpe=_finite_round(sharpe, 4),
        nw_t=_finite_round(t_val, 4),
        p_value=_finite_round(p_val, 6),
        hit_rate=_finite_round(hit, 4),
        max_drawdown=_finite_round(dd, 4),
    )


def compare_champion_vs_challenger(
    *,
    family: str,
    champion_returns: pd.Series,
    challenger_returns: pd.Series,
    champion_id: str = "SQM_Champion",
    challenger_id: str = "V3_Challenger",
    domain: str = "trend",
    n_trials: int = 1,
    final_review: bool = False,
    auto_truncate_sealed: bool = False,
    periods_per_year: int = 252,
) -> ResearchComparisonReport:
    """Independent AQMRE same-sample comparison enforcing sealed-period & multiple-testing gates.

    - Unless `final_review=True` (explicit promotion review) or `auto_truncate_sealed=True`,
      passing any observation on or after `SEAL_START` raises `SealedDataError`.
    - Computes aligned champion/challenger spread Newey–West t-stat, Holm-adjusted p-value,
      Deflated Sharpe Ratio (DSR), and SEE feedback items.
    - Never writes production weights or overrides SQM.
    """
    champ = pd.to_numeric(champion_returns, errors="coerce").dropna()
    chall = pd.to_numeric(challenger_returns, errors="coerce").dropna()
    champ.index = pd.DatetimeIndex(champ.index)
    chall.index = pd.DatetimeIndex(chall.index)

    if auto_truncate_sealed and not final_review:
        champ = truncate(champ, final_review=False)
        chall = truncate(chall, final_review=False)
    else:
        if not champ.empty:
            check_window(champ.index.max(), final_review=final_review)
        if not chall.empty:
            check_window(chall.index.max(), final_review=final_review)

    aligned = pd.concat({"champion": champ, "challenger": chall}, axis=1, join="inner").dropna()
    champ_sum = summarize_return_series(champion_id, aligned["champion"], periods_per_year=periods_per_year)
    chall_sum = summarize_return_series(challenger_id, aligned["challenger"], periods_per_year=periods_per_year)
    spread = aligned["challenger"] - aligned["champion"]
    n = int(len(spread))

    spread_mean = _finite_round(spread.mean()) if n > 0 else None
    spread_t = _finite_round(newey_west_t(spread), 4) if n >= 3 else None
    spread_p_raw = _finite_round(p_from_t(spread_t), 6) if spread_t is not None else None

    trials = max(1, int(n_trials))
    if spread_p_raw is not None:
        # Conservative family Holm adjustment across `trials` variants
        p_vec = [spread_p_raw] + [1.0] * (trials - 1)
        spread_p_holm = _finite_round(holm(p_vec)[0], 6)
    else:
        spread_p_holm = None

    dsr_val: float | None = None
    if n >= 5 and chall_sum.annualized_sharpe is not None:
        try:
            dsr_res = deflated_sharpe(aligned["challenger"], n_trials=trials, periods_per_year=periods_per_year)
            dsr_val = _finite_round(dsr_res.get("dsr") if isinstance(dsr_res, dict) else dsr_res, 4)
        except Exception:  # noqa: BLE001
            dsr_val = None

    reasons: list[str] = []
    if n < MIN_N:
        reasons.append(f"样本不足（n={n} < MIN_N={MIN_N}）")
    if spread_mean is None or spread_mean <= 0:
        reasons.append("挑战模型相对 Champion 平均超额收益未大于 0")
    if spread_p_holm is None or spread_p_holm >= ALPHA:
        reasons.append(f"Holm 多重检验未达显著门槛（p_holm={spread_p_holm}, alpha={ALPHA}）")
    if chall_sum.max_drawdown is not None and champ_sum.max_drawdown is not None:
        if chall_sum.max_drawdown < champ_sum.max_drawdown - 0.10:
            reasons.append("挑战模型最大回撤显著劣于 Champion（超出 10pct 容忍）")

    eligible = len(reasons) == 0
    if eligible:
        reasons.append("通过研究期统计门槛；仍须封存段独立复核与用户批准，禁止自动改权重")

    feedback: list[SEEFeedbackEntry] = []
    if n < MIN_N:
        feedback.append(SEEFeedbackEntry(
            source="SEE.research_bridge",
            target_engine="DME",
            domain=domain,
            diagnosis=f"{challenger_id} 对照样本仅 {n} 期，低于 {MIN_N} 期门槛",
            suggested_action="优先补充长历史 PIT 数据覆盖或扩大无幸存者偏差样本池，暂不进入晋级评审",
            evidence_summary={"n_obs": n, "min_n": MIN_N},
        ))
    elif not eligible:
        feedback.append(SEEFeedbackEntry(
            source="SEE.research_bridge",
            target_engine="AME",
            domain=domain,
            diagnosis=f"{challenger_id} 未显著战胜 {champion_id}（spread_nw_t={spread_t}, p_holm={spread_p_holm}）",
            suggested_action="保持观察（0 权重），在预算内登记失败原因并复盘信号衰减或过拟合来源",
            evidence_summary={"spread_mean": spread_mean, "spread_nw_t": spread_t, "spread_p_holm": spread_p_holm, "n_trials": trials},
        ))
    else:
        feedback.append(SEEFeedbackEntry(
            source="SEE.research_bridge",
            target_engine="AME",
            domain=domain,
            diagnosis=f"{challenger_id} 研究期通过 Holm 显著性门槛（p_holm={spread_p_holm}），待封存段独立复核",
            suggested_action="提交独立审核并在封存段（>=2025-07-01）单次验证；未获用户批准前严禁修改 SQM 正式权重",
            evidence_summary={"spread_mean": spread_mean, "spread_nw_t": spread_t, "spread_p_holm": spread_p_holm, "dsr": dsr_val},
        ))

    return ResearchComparisonReport(
        family=family,
        champion_id=champion_id,
        challenger_id=challenger_id,
        n_trials=trials,
        final_review=final_review,
        sealed_cutoff=SEAL_START.date().isoformat(),
        champion=champ_sum,
        challenger=chall_sum,
        spread_mean=spread_mean,
        spread_nw_t=spread_t,
        spread_p_raw=spread_p_raw,
        spread_p_holm=spread_p_holm,
        challenger_dsr=dsr_val,
        promotion_eligible=eligible,
        promotion_gate_reasons=tuple(reasons),
        see_feedback=tuple(feedback),
    )
