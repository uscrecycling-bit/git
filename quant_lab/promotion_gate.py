"""SQRC V3.1 统一独立验证与晋级门禁（Independent Validation & Promotion Gate）。

只做研究和审批辅助：
- 任何结论都不会改变正式权重，`PRODUCTION_WEIGHT` 恒为 0.0，晋级必须再经用户人工批准。
- 不下载数据、不做历史回测、不接任何付费数据、不包含任何真实交易逻辑。
- 只用 Python 标准库（math / statistics），可在本机、Colab、GitHub Actions 零额度运行。

红线与 `shared/设计/SQRC-V3.1-目标架构与晋级红线.md` 一致，见 `PromotionRedlines`。

Deflated Sharpe Ratio 采用 Bailey & López de Prado (2014)：
  SR0 = sqrt(V[SR_n]) * ((1-γ) Φ^-1(1 - 1/N) + γ Φ^-1(1 - 1/(N e)))
  DSR = Φ( (SR - SR0) sqrt(T-1) / sqrt(1 - skew·SR + (kurt-1)/4 · SR^2) )
其中 SR 为每期（非年化）夏普，T 为样本期数，N 为试验次数 n_trials。
与仓库 `quant_lab/overfit.py` 的定义一致，但这里不依赖 numpy / scipy。
"""
from __future__ import annotations

import math
import statistics
from dataclasses import asdict, dataclass, field
from typing import Iterable, Sequence

PRODUCTION_WEIGHT = 0.0
GATE_VERSION = "sqrc.promotion_gate.v1"
TRADING_DAYS_PER_YEAR = 252
EULER_MASCHERONI = 0.5772156649015329


# ---------------------------------------------------------------------------
# 红线
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PromotionRedlines:
    min_oos_days: int = 60                 # 最少样本外交易日
    min_trades: int = 30                   # 最少独立交易 / 信号笔数
    min_excess_return: float = 0.0         # 扣成本后相对 SPY 的超额收益须 > 0
    max_dd_ratio_vs_spy: float = 0.50      # 最大回撤 <= 0.50 × SPY 最大回撤
    spy_tiny_dd_threshold: float = 0.05    # SPY 最大回撤 < 5% 视为“很小”
    hard_dd_cap_when_spy_tiny: float = 0.15 # 此时改用硬上限：最大回撤 <= 15%
    min_sharpe: float = 1.0                # 扣成本后年化 Sharpe >= 1.0
    min_dsr: float = 0.95                  # Deflated Sharpe Ratio >= 0.95
    n_trials: int = 1                      # 试验次数（含失败与参数变体），可配置
    max_abs_corr_with_production: float = 0.65  # 与现有正式收益流的 |相关系数| <= 0.65
    # SEE 自动降权回 0 的触发条件
    see_dd_breach_vs_oos: float = 1.2      # 滚动 60 日最大回撤 > 1.2 × 样本外最大回撤
    see_dd_breach_vs_spy: float = 0.6      # 或 > 0.6 × 同期 SPY 最大回撤
    see_rolling_window: int = 60
    see_min_rolling_excess: float = -0.02  # 滚动 60 日扣成本净超额 < -2% 触发


DEFAULT_REDLINES = PromotionRedlines()


@dataclass
class GateVerdict:
    status: str                      # "PASS" | "REJECT"
    production_weight: float         # 永远 0.0，直到人工批准
    failed_rules: list[str]
    metrics: dict
    skb_record: dict
    human_approval_required: bool = True
    production_upgrade_allowed: bool = False

    def as_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# 基础统计
# ---------------------------------------------------------------------------
def _clean(xs: Iterable[float]) -> list[float]:
    out = []
    for x in xs:
        v = float(x)
        if math.isfinite(v):
            out.append(v)
    return out


def equity_curve(returns: Sequence[float], start: float = 1.0) -> list[float]:
    eq, v = [], start
    for r in returns:
        v *= 1.0 + r
        eq.append(v)
    return eq


def cumulative_return(returns: Sequence[float]) -> float:
    v = 1.0
    for r in returns:
        v *= 1.0 + r
    return v - 1.0


def annualized_return(returns: Sequence[float], periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    n = len(returns)
    if n == 0:
        return float("nan")
    total = 1.0 + cumulative_return(returns)
    if total <= 0:
        return -1.0
    return total ** (periods_per_year / n) - 1.0


def max_drawdown(returns: Sequence[float]) -> float:
    """最大回撤，返回正数（0.12 表示 -12%）。"""
    peak, mdd = 1.0, 0.0
    v = 1.0
    for r in returns:
        v *= 1.0 + r
        peak = max(peak, v)
        if peak > 0:
            mdd = max(mdd, 1.0 - v / peak)
    return mdd


def annualized_volatility(returns: Sequence[float], periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    if len(returns) < 2:
        return float("nan")
    return statistics.stdev(returns) * math.sqrt(periods_per_year)


def sharpe_per_period(returns: Sequence[float], rf_per_period: float = 0.0) -> float:
    if len(returns) < 2:
        return float("nan")
    sd = statistics.stdev(returns)
    if sd == 0:
        return float("nan")
    return (statistics.fmean(returns) - rf_per_period) / sd


def sharpe_ratio(returns: Sequence[float], rf_annual: float = 0.0,
                 periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    sr = sharpe_per_period(returns, rf_annual / periods_per_year)
    return sr * math.sqrt(periods_per_year) if math.isfinite(sr) else sr


def excess_return(candidate: Sequence[float], benchmark: Sequence[float]) -> float:
    """同一窗口内，候选累计收益 − 基准累计收益。"""
    return cumulative_return(candidate) - cumulative_return(benchmark)


def drawdown_ratio(candidate: Sequence[float], benchmark: Sequence[float]) -> float:
    b = max_drawdown(benchmark)
    c = max_drawdown(candidate)
    if b == 0:
        return 0.0 if c == 0 else float("inf")
    return c / b


def pearson_correlation(a: Sequence[float], b: Sequence[float]) -> float:
    n = min(len(a), len(b))
    if n < 3:
        return float("nan")
    a, b = list(a[:n]), list(b[:n])
    ma, mb = statistics.fmean(a), statistics.fmean(b)
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    if va == 0 or vb == 0:
        return float("nan")
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    return cov / math.sqrt(va * vb)


def _skew_kurt(xs: Sequence[float]) -> tuple[float, float]:
    """偏度与普通峰度（正态 = 3），按总体矩计算。"""
    n = len(xs)
    m = statistics.fmean(xs)
    m2 = sum((x - m) ** 2 for x in xs) / n
    if m2 == 0:
        return 0.0, 3.0
    m3 = sum((x - m) ** 3 for x in xs) / n
    m4 = sum((x - m) ** 4 for x in xs) / n
    return m3 / m2 ** 1.5, m4 / m2 ** 2


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    """标准正态分位数（Acklam 有理逼近 + 一步 Halley 修正）。"""
    if not 0.0 < p < 1.0:
        if p == 0.0:
            return -math.inf
        if p == 1.0:
            return math.inf
        raise ValueError("p must be in (0, 1)")
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    elif p <= phigh:
        q = p - 0.5
        r = q * q
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    else:
        q = math.sqrt(-2 * math.log(1 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    # Halley refinement
    e = norm_cdf(x) - p
    u = e * math.sqrt(2 * math.pi) * math.exp(x * x / 2)
    return x - u / (1 + x * u / 2)


def expected_max_sharpe(n_trials: int, sr_var: float) -> float:
    if n_trials <= 1:
        return 0.0
    n = float(n_trials)
    return math.sqrt(max(sr_var, 0.0)) * (
        (1 - EULER_MASCHERONI) * norm_ppf(1 - 1 / n)
        + EULER_MASCHERONI * norm_ppf(1 - 1 / (n * math.e))
    )


def probabilistic_sharpe(sr: float, sr_bench: float, t: int, skew: float = 0.0, kurt: float = 3.0) -> float:
    den = math.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr * sr))
    return norm_cdf((sr - sr_bench) * math.sqrt(max(t - 1, 1)) / den)


def deflated_sharpe_ratio(returns: Sequence[float], n_trials: int = 1, sr_var: float | None = None,
                          trial_sharpes: Sequence[float] | None = None) -> float:
    """DSR：扣除“试了 n_trials 次”的运气后，真实每期夏普 > 0 的概率。"""
    r = _clean(returns)
    t = len(r)
    if t < 3:
        return float("nan")
    sd = statistics.stdev(r)
    if sd == 0:
        return float("nan")
    sr = statistics.fmean(r) / sd
    if sr_var is None:
        if trial_sharpes is not None and len(trial_sharpes) > 1:
            sr_var = statistics.variance(trial_sharpes)
        else:
            sr_var = 1.0 / t
    sr0 = expected_max_sharpe(int(n_trials), sr_var)
    skew, kurt = _skew_kurt(r)
    return probabilistic_sharpe(sr, sr0, t, skew, kurt)


# ---------------------------------------------------------------------------
# SMC 市场门控示例
# ---------------------------------------------------------------------------
REGIME_EXPOSURE = {
    "risk_on": 1.0, "确认上升": 1.0, "up": 1.0,
    "stress": 0.5, "承压": 0.5, "neutral": 0.5,
    "risk_off": 0.0, "调整中": 0.0, "down": 0.0,
}


def apply_smc_gate(returns: Sequence[float], regimes: Sequence, exposures: dict | None = None) -> dict:
    """按市场状态缩放敞口（1.0 / 0.5 / 0.0），演示 SMC 门控对回撤的影响。

    regimes 每一项可以是状态名（见 REGIME_EXPOSURE）或直接给 0.0–1.0 的敞口数值。
    状态应在当日收益发生前已知（例如用前一日收盘判断），否则会引入未来数据。
    仅用于研究演示，不是交易指令。
    """
    table = dict(REGIME_EXPOSURE)
    if exposures:
        table.update(exposures)
    n = min(len(returns), len(regimes))
    gated, used = [], []
    for i in range(n):
        g = regimes[i]
        if isinstance(g, (int, float)) and not isinstance(g, bool):
            e = float(g)
        else:
            key = str(g).strip()
            if key not in table:
                raise ValueError(f"未知市场状态: {g}")
            e = table[key]
        e = min(max(e, 0.0), 1.0)
        used.append(e)
        gated.append(float(returns[i]) * e)
    return {
        "gated_returns": gated,
        "exposures": used,
        "avg_exposure": statistics.fmean(used) if used else float("nan"),
        "raw_max_drawdown": max_drawdown(list(returns[:n])),
        "gated_max_drawdown": max_drawdown(gated),
        "raw_cumulative_return": cumulative_return(list(returns[:n])),
        "gated_cumulative_return": cumulative_return(gated),
        "production_weight": PRODUCTION_WEIGHT,
    }


# ---------------------------------------------------------------------------
# 晋级门禁
# ---------------------------------------------------------------------------
def _align(candidate: Sequence[float], other: Sequence[float] | None) -> tuple[list[float], list[float]]:
    if other is None:
        return list(candidate), []
    n = min(len(candidate), len(other))
    return list(candidate[:n]), list(other[:n])


def evaluate_promotion_gate(
    candidate_returns: Sequence[float],
    spy_returns: Sequence[float],
    production_returns: Sequence[float] | None = None,
    *,
    trade_count: int | None = None,
    oos_days: int | None = None,
    n_trials: int | None = None,
    no_lookahead: bool = False,
    costs_included: bool = False,
    candidate_id: str = "unnamed_candidate",
    redlines: PromotionRedlines = DEFAULT_REDLINES,
    sr_var: float | None = None,
    trial_sharpes: Sequence[float] | None = None,
) -> GateVerdict:
    """按硬红线给出 PASS / REJECT。PASS 也只代表“可进入人工审批”，权重仍为 0.0。

    no_lookahead / costs_included 默认 False：调用方必须显式声明已完成泄漏审计和成本计入。
    """
    cand = _clean(candidate_returns)
    spy = _clean(spy_returns)
    n = min(len(cand), len(spy))
    cand, spy = cand[:n], spy[:n]
    trials = int(n_trials if n_trials is not None else redlines.n_trials)
    days = int(oos_days if oos_days is not None else n)

    m: dict = {"oos_observations": n, "oos_days": days, "trade_count": trade_count, "n_trials": trials}
    failed: list[str] = []
    reasons: list[str] = []

    def fail(rule: str, why: str) -> None:
        failed.append(rule)
        reasons.append(why)

    if n < 3:
        fail("insufficient_data", f"对齐后只有 {n} 个样本，无法计算指标")

    m["candidate_cumulative_return"] = cumulative_return(cand)
    m["spy_cumulative_return"] = cumulative_return(spy)
    m["candidate_annualized_return"] = annualized_return(cand)
    m["spy_annualized_return"] = annualized_return(spy)
    m["candidate_max_drawdown"] = max_drawdown(cand)
    m["spy_max_drawdown"] = max_drawdown(spy)
    m["candidate_annualized_volatility"] = annualized_volatility(cand)
    m["candidate_sharpe"] = sharpe_ratio(cand)
    m["spy_sharpe"] = sharpe_ratio(spy)
    m["excess_return"] = excess_return(cand, spy)
    m["drawdown_ratio_vs_spy"] = drawdown_ratio(cand, spy)
    m["deflated_sharpe_ratio"] = deflated_sharpe_ratio(cand, trials, sr_var, trial_sharpes)

    if production_returns is not None:
        prod = _clean(production_returns)
        k = min(len(cand), len(prod))
        corr = pearson_correlation(cand[:k], prod[:k])
        m["correlation_with_production"] = corr
        m["production_overlap"] = k
    else:
        corr = None
        m["correlation_with_production"] = None

    # 1 样本外天数
    if days < redlines.min_oos_days:
        fail("min_oos_days", f"样本外交易日 {days} < {redlines.min_oos_days}")
    # 2 独立交易 / 信号数
    if trade_count is None:
        fail("min_trades", "未提供独立交易 / 信号笔数 trade_count")
    elif trade_count < redlines.min_trades:
        fail("min_trades", f"独立交易 / 信号笔数 {trade_count} < {redlines.min_trades}")
    # 3 扣成本超额
    if not m["excess_return"] > redlines.min_excess_return:
        fail("excess_return", f"扣成本后相对 SPY 超额 {m['excess_return']:.4f} 未 > {redlines.min_excess_return}")
    # 4 回撤
    cdd, sdd = m["candidate_max_drawdown"], m["spy_max_drawdown"]
    if sdd < redlines.spy_tiny_dd_threshold:
        m["drawdown_rule"] = f"SPY 回撤 {sdd:.4f} < {redlines.spy_tiny_dd_threshold}，改用硬上限 <= {redlines.hard_dd_cap_when_spy_tiny}"
        if cdd > redlines.hard_dd_cap_when_spy_tiny:
            fail("max_drawdown", f"最大回撤 {cdd:.4f} > 硬上限 {redlines.hard_dd_cap_when_spy_tiny}（SPY 回撤很小）")
    else:
        limit = redlines.max_dd_ratio_vs_spy * sdd
        m["drawdown_rule"] = f"最大回撤须 <= {redlines.max_dd_ratio_vs_spy} × SPY 回撤 = {limit:.4f}"
        if cdd > limit + 1e-12:
            fail("max_drawdown", f"最大回撤 {cdd:.4f} > {redlines.max_dd_ratio_vs_spy} × SPY 回撤 {sdd:.4f} = {limit:.4f}")
    # 5 Sharpe + DSR
    sh = m["candidate_sharpe"]
    if not (math.isfinite(sh) and sh >= redlines.min_sharpe):
        fail("min_sharpe", f"扣成本年化 Sharpe {sh:.4f} < {redlines.min_sharpe}")
    dsr = m["deflated_sharpe_ratio"]
    if not (math.isfinite(dsr) and dsr >= redlines.min_dsr):
        fail("deflated_sharpe", f"Deflated Sharpe Ratio {dsr:.4f} < {redlines.min_dsr}（n_trials={trials}）")
    # 6 与正式收益流相关性
    if production_returns is None:
        fail("correlation_with_production", "未提供现有正式模型收益流，无法证明增量信息")
    elif corr is None or not math.isfinite(corr):
        fail("correlation_with_production", "相关系数无法计算（样本不足或方差为 0）")
    elif abs(corr) > redlines.max_abs_corr_with_production:
        fail("correlation_with_production", f"与正式收益流 |相关系数| {abs(corr):.4f} > {redlines.max_abs_corr_with_production}")
    # 7 泄漏与成本
    m["no_lookahead"] = bool(no_lookahead)
    m["costs_included"] = bool(costs_included)
    if no_lookahead is not True:
        fail("no_lookahead", "未通过未来数据泄漏审计（no_lookahead != True）")
    if costs_included is not True:
        fail("costs_included", "收益未计入佣金与滑点（costs_included != True）")

    status = "PASS" if not failed else "REJECT"
    skb = {
        "schema_version": "sqrc.skb.promotion_record.v1",
        "gate_version": GATE_VERSION,
        "candidate_id": candidate_id,
        "status": status,
        "production_weight": PRODUCTION_WEIGHT,
        "production_upgrade_allowed": False,
        "human_approval_required": True,
        "failed_rules": list(failed),
        "failure_reasons": list(reasons),
        "metrics": {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in m.items()},
        "redlines": asdict(redlines) | {"n_trials": trials},
        "note": ("通过门禁仅表示可提交独立复核与用户审批，不代表晋级；正式权重保持 0.0。"
                 if status == "PASS" else
                 "未通过门禁，保持观察、权重 0.0；失败原因归档进 SKB 失败记录。"),
    }
    metrics = {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in m.items()}
    return GateVerdict(status=status, production_weight=PRODUCTION_WEIGHT, failed_rules=failed,
                       metrics=metrics, skb_record=skb)


# ---------------------------------------------------------------------------
# SEE 自动降权
# ---------------------------------------------------------------------------
def check_see_demotion(
    live_returns: Sequence[float],
    *,
    oos_max_drawdown: float | None = None,
    spy_returns: Sequence[float] | None = None,
    spy_rolling_max_drawdown: float | None = None,
    rolling_excess_return: float | None = None,
    ssd_critical_failure: bool = False,
    current_weight: float = 0.0,
    redlines: PromotionRedlines = DEFAULT_REDLINES,
    candidate_id: str = "unnamed_candidate",
) -> dict:
    """检查模拟 / 前向运行是否触发 SEE 自动降权回 0。

    触发条件（任一）：
      1. 最近 60 个交易日最大回撤 > 1.2 × 样本外最大回撤
      2. 最近 60 个交易日最大回撤 > 0.6 × 同期 SPY 最大回撤
      3. 最近 60 个交易日扣成本净超额 < see_min_rolling_excess（默认 -2%）
      4. SSD 关键数据故障
    本函数只给出建议，不修改任何权重文件。
    """
    w = redlines.see_rolling_window
    live = _clean(live_returns)[-w:]
    triggers: list[str] = []
    reasons: list[str] = []
    info: dict = {"rolling_window": w, "rolling_observations": len(live)}
    rdd = max_drawdown(live) if live else 0.0
    info["rolling_max_drawdown"] = rdd

    if oos_max_drawdown is not None and oos_max_drawdown > 0:
        lim = redlines.see_dd_breach_vs_oos * oos_max_drawdown
        info["dd_limit_vs_oos"] = lim
        if rdd > lim:
            triggers.append("rolling_dd_vs_oos")
            reasons.append(f"滚动 {w} 日最大回撤 {rdd:.4f} > {redlines.see_dd_breach_vs_oos} × 样本外最大回撤 {oos_max_drawdown:.4f}")

    spy_dd = spy_rolling_max_drawdown
    if spy_dd is None and spy_returns is not None:
        spy_dd = max_drawdown(_clean(spy_returns)[-w:])
    if spy_dd is not None and spy_dd > 0:
        lim = redlines.see_dd_breach_vs_spy * spy_dd
        info["spy_rolling_max_drawdown"] = spy_dd
        info["dd_limit_vs_spy"] = lim
        if rdd > lim:
            triggers.append("rolling_dd_vs_spy")
            reasons.append(f"滚动 {w} 日最大回撤 {rdd:.4f} > {redlines.see_dd_breach_vs_spy} × SPY 同期最大回撤 {spy_dd:.4f}")

    if rolling_excess_return is not None:
        info["rolling_excess_return"] = rolling_excess_return
        if rolling_excess_return < redlines.see_min_rolling_excess:
            triggers.append("rolling_negative_alpha")
            reasons.append(f"滚动 {w} 日扣成本净超额 {rolling_excess_return:.4f} < {redlines.see_min_rolling_excess}")

    if ssd_critical_failure:
        triggers.append("ssd_critical_failure")
        reasons.append("SSD 关键数据故障（数据不可用或质检 FAIL）")

    demote = bool(triggers)
    return {
        "candidate_id": candidate_id,
        "demote": demote,
        "triggers": triggers,
        "reasons": reasons,
        "current_weight": current_weight,
        "recommended_weight": 0.0 if demote else current_weight,
        "production_weight": PRODUCTION_WEIGHT,
        "metrics": info,
        "skb_record": {
            "schema_version": "sqrc.skb.see_demotion_record.v1",
            "candidate_id": candidate_id,
            "demote": demote,
            "triggers": triggers,
            "failure_reasons": reasons,
            "production_weight": PRODUCTION_WEIGHT,
        },
    }
