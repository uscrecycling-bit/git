"""M01 Historical Backtest, Strict Non-Overlapping Statistics, Pre-Registration Protocol,
Rolling OOS Validation, and Simple Trend Baseline Benchmark.

PR #169 Review Fixes:
- Fix #5: State forward return statistics use strictly non-overlapping trading-day spacing
  (`pos - last_pos >= horizon`) for `nw_t` / `p_value`, separating independent `n_non_overlap`
  from raw descriptive `days`.
- Fix #7: Explicit `M01_PREREGISTRATION_LEDGER` marking inspected OOS intervals (`consumed_oos_windows`)
  so already-viewed OOS periods can NEVER be reused as independent validation for v2 tuning.
- Fix #8: `compare_m01_vs_simple_trend_baseline` benchmarks M01 regime exposure against a
  simple SPY > SMA200 trend filter and SPY Buy-and-Hold on identical next-day execution and
  transaction costs (10 bps), reporting Newey–West t-stat on incremental spread honestly.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from quant_lab.mre.timeseries import newey_west_t
from quant_lab.research_protocol import SEAL_START, p_from_t

from .states import STATE_DEFINITIONS, classify_market_states, compute_risk_warnings, evaluate_warning_signals

HISTORICAL_PERIODS: tuple[tuple[str, str, str, str], ...] = (
    ("2008_gfc", "2008年金融危机", "2007-10-01", "2009-06-30"),
    ("2020_covid", "2020年疫情暴跌与复苏", "2020-01-02", "2020-12-31"),
    ("2022_bear", "2022年熊市", "2021-11-01", "2023-03-31"),
    ("2023_plus", "2023年以来的市场周期", "2023-01-03", "2099-12-31"),
)

# Pre-registration & Consumed-OOS Ledger (Fix #7 & Item #2)
M01_PREREGISTRATION_LEDGER: dict[str, Any] = {
    "current_version": "m01_v1_preregistered",
    "consumed_oos_windows": [
        {
            "window_id": "v1_research_oos_2017_2025h1",
            "start": "2017-01-03",
            "end": "2025-06-30",
            "status": "consumed_by_v1_audit",
            "rule": "该区间已被 V1 复盘查看，任何后续 V2 参数/规则改动严禁将其再次作为独立样本外验证区间",
        },
        {
            "window_id": "v1_prior_pr169_sealed_exposure_2025h2_2026",
            "start": "2025-07-01",
            "end": "2026-12-21",
            "status": "consumed_by_prior_pr169_revision_e0d073a5",
            "rule": "PR #169 早期修订曾在默认报告中输出过该区间汇总，现已永久禁止默认研究流程输出封存段结果，并将此区间诚实登记为已消费样本（M01 V2 不得再宣称其为未触碰独立样本）",
        },
    ],
    "reserved_sealed_window": {
        "start": SEAL_START.date().isoformat(),
        "status": "sealed_blocked_in_default_research",
        "rule": "默认研究流程（allow_sealed=False）强制截断 < SEAL_START 且不输出任何封存段指标；仅在全新未来前瞻样本或单次晋级审计（allow_sealed=True）允许开启",
    },
    "v2_preregistered_plan": {
        "max_variant_budget": 5,
        "planned_hypotheses": [
            "H1: 接入真实 ALFRED/H.4.1 首次发布版本（data/macro/vintage/*.csv）替代修订后 FRED 快照",
            "H2: 接入 data-prices Release 全量 500 股 PIT 成分与退市拼接价格，补齐 2008 完整广度回测",
            "H3: 接入真实 MOVE 债券波动率序列，比较替代 TLT 20日代理后 W4 的误报率变化",
            "H4: 任何 V2 变更仅在未来新增实盘交易日或完全未消费的独立市场资产样本上验证，并采用次日真实开盘价执行口径",
        ],
        "validation_requirement": "V2 优化方案严禁复用 consumed_oos_windows，必须使用次日真实开盘价执行并通过 Holm 多重检验与简单 SMA200 基准增量对照",
    },
}

# Fixed pre-registered defensive exposure mapping for baseline comparison (NO post-hoc optimization)
M01_REGIME_EXPOSURE: dict[str, float] = {
    "strong_bull": 1.0,
    "recovery_confirmed": 1.0,
    "weak_bull": 0.75,
    "top_risk": 0.50,
    "bottom_building": 0.50,
    "unknown": 0.50,
    "bear": 0.0,
}


def _restrict_research_scope(
    macro_panel: pd.DataFrame,
    breadth_df: pd.DataFrame | None,
    *,
    allow_sealed: bool,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Strictly truncate `< SEAL_START` during default research runs (`allow_sealed=False`)."""
    if allow_sealed:
        return macro_panel, breadth_df
    m_sub = macro_panel.loc[macro_panel.index < SEAL_START]
    b_sub = breadth_df.loc[breadth_df.index < SEAL_START] if (breadth_df is not None and not breadth_df.empty) else breadth_df
    return m_sub, b_sub


def _summarize_state_returns(
    spy_close: pd.Series,
    states: pd.Series,
    *,
    horizon: int = 20,
) -> dict[str, dict[str, Any]]:
    """Summarize per-state forward returns using STRICT non-overlapping trading-day spacing."""
    spy = pd.to_numeric(spy_close, errors="coerce").reindex(states.index)
    fwd = spy.shift(-horizon) / spy - 1.0
    n = len(states)
    summary: dict[str, dict[str, Any]] = {}
    for st_id, meta in STATE_DEFINITIONS.items():
        positions = [i for i, val in enumerate(states.tolist()) if val == st_id]
        n_days = len(positions)
        if n_days == 0:
            continue
        non_ov_rets: list[float] = []
        last_pos = -horizon - 1
        for pos in positions:
            if pos - last_pos >= horizon and pos + horizon < n:
                r = fwd.iloc[pos]
                if pd.notna(r) and math.isfinite(float(r)):
                    non_ov_rets.append(float(r))
                    last_pos = pos
        s_non_ov = pd.Series(non_ov_rets, dtype=float)
        mean_r = float(s_non_ov.mean()) if len(s_non_ov) else float("nan")
        hit = float((s_non_ov > 0).mean()) if len(s_non_ov) else float("nan")
        nw_t = float(newey_west_t(s_non_ov)) if len(s_non_ov) >= 3 else float("nan")
        p_val = p_from_t(nw_t) if math.isfinite(nw_t) else float("nan")
        summary[st_id] = {
            "state_zh": meta["zh"],
            "raw_state_days": n_days,
            "share": round(n_days / max(n, 1), 4),
            "n_non_overlap": int(len(s_non_ov)),
            "mean_fwd_return_non_overlap": round(mean_r, 4) if math.isfinite(mean_r) else None,
            "positive_rate_non_overlap": round(hit, 4) if math.isfinite(hit) else None,
            "nw_t_non_overlap": round(nw_t, 3) if math.isfinite(nw_t) else None,
            "p_value_non_overlap": round(p_val, 5) if math.isfinite(p_val) else None,
        }
    return summary


def compare_m01_vs_simple_trend_baseline(
    macro_panel: pd.DataFrame,
    states_df: pd.DataFrame,
    *,
    cost_bps: float = 10.0,
    allow_sealed: bool = False,
) -> dict[str, Any]:
    """Fair same-sample comparison: M01 regime exposure vs Simple SPY>SMA200 vs Buy-and-Hold.

    - Strictly respects sealed-period guard (`allow_sealed=False` truncates `< SEAL_START`).
    - Executable next-trading-day pricing: when `SPY_OPEN` is available, a target weight decided
      after close `t-1` (`w[t-1]`) executes at real market open `Open[t]` and earns the executable
      open-to-open return `Open[t+1] / Open[t] - 1`, minus `cost_bps / 10000 * |w[t-1] - w[t-2]|`.
      Falls back to close-to-close ONLY when `SPY_OPEN` is unavailable, and explicitly tags the
      degraded execution model.
    """
    if macro_panel is None or macro_panel.empty or "SPY" not in macro_panel:
        return {"status": "missing"}
    mp = macro_panel if allow_sealed else macro_panel.loc[macro_panel.index < SEAL_START]
    if mp.empty:
        return {"status": "insufficient_history"}

    spy = pd.to_numeric(mp["SPY"], errors="coerce")
    sma200 = mp.get("spy_sma200", spy.rolling(200, min_periods=150).mean())
    st = states_df["state"].reindex(mp.index)

    use_next_open = "SPY_OPEN" in mp.columns and pd.to_numeric(mp["SPY_OPEN"], errors="coerce").notna().sum() >= 60
    if use_next_open:
        spy_open = pd.to_numeric(mp["SPY_OPEN"], errors="coerce")
        valid = spy.notna() & spy_open.notna() & sma200.notna() & st.notna()
    else:
        spy_open = None
        valid = spy.notna() & sma200.notna() & st.notna()

    if int(valid.sum()) < 60:
        return {"status": "insufficient_history"}

    spy_v = spy.loc[valid]
    sma200_v = sma200.loc[valid]
    st_v = st.loc[valid]
    cost_rate = float(cost_bps) / 10_000.0

    w_m01 = st_v.map(lambda s: M01_REGIME_EXPOSURE.get(str(s), 0.50)).astype(float)
    w_sma200 = (spy_v > sma200_v).astype(float)
    w_bh = pd.Series(1.0, index=spy_v.index, dtype=float)

    if use_next_open and spy_open is not None:
        open_v = spy_open.loc[valid]
        # Signal decided at close t-1 executes at Open[t], earning Open[t+1] / Open[t] - 1
        exec_ret = (open_v.shift(-1) / open_v - 1.0)
        execution_model = "next_trading_day_open_to_open"
        valid_exec_slice = slice(1, -1)
    else:
        exec_ret = spy_v.pct_change()
        execution_model = "degraded_close_to_close_missing_open"
        valid_exec_slice = slice(1, None)

    def _eval_weights(w: pd.Series) -> tuple[pd.Series, dict[str, Any]]:
        w_exec = w.shift(1).fillna(0.0)
        turnover = w_exec.diff().abs().fillna(0.0)
        net_ret = (w_exec * exec_ret - turnover * cost_rate).iloc[valid_exec_slice].dropna()
        to_slice = turnover.reindex(net_ret.index).fillna(0.0)
        n_d = len(net_ret)
        eq = (1.0 + net_ret).cumprod()
        ann_ret = float(eq.iloc[-1] ** (252.0 / max(n_d, 1)) - 1.0) if n_d > 0 else 0.0
        ann_vol = float(net_ret.std(ddof=1) * math.sqrt(252.0)) if n_d > 1 else float("nan")
        sharpe = (float(net_ret.mean()) / float(net_ret.std(ddof=1)) * math.sqrt(252.0)) if (n_d > 1 and net_ret.std(ddof=1) > 0) else float("nan")
        mdd = float((eq / eq.cummax() - 1.0).min()) if n_d > 0 else 0.0
        ann_to = float(to_slice.sum() * (252.0 / max(n_d, 1)))
        return net_ret, {
            "sessions": int(n_d),
            "annualized_return": round(ann_ret, 4),
            "annualized_vol": round(ann_vol, 4) if math.isfinite(ann_vol) else None,
            "sharpe": round(sharpe, 3) if math.isfinite(sharpe) else None,
            "max_drawdown": round(mdd, 4),
            "annualized_turnover": round(ann_to, 2),
        }

    ret_m01, stats_m01 = _eval_weights(w_m01)
    ret_sma, stats_sma = _eval_weights(w_sma200)
    ret_bh, stats_bh = _eval_weights(w_bh)

    diff_vs_sma = ret_m01 - ret_sma
    nw_t = float(newey_west_t(diff_vs_sma)) if len(diff_vs_sma) >= 10 else float("nan")
    p_val = p_from_t(nw_t) if math.isfinite(nw_t) else float("nan")
    sharpe_delta = (
        round(stats_m01["sharpe"] - stats_sma["sharpe"], 3)
        if (stats_m01["sharpe"] is not None and stats_sma["sharpe"] is not None) else None
    )
    mdd_delta = round(stats_m01["max_drawdown"] - stats_sma["max_drawdown"], 4)
    statistically_significant = bool(math.isfinite(p_val) and p_val < 0.05 and float(diff_vs_sma.mean()) > 0)

    return {
        "status": "completed",
        "execution_model": execution_model,
        "sealed_included": bool(allow_sealed),
        "cost_bps_per_turnover": cost_bps,
        "date_range": [ret_m01.index.min().date().isoformat(), ret_m01.index.max().date().isoformat()] if len(ret_m01) else [],
        "m01_regime_filter": stats_m01,
        "simple_sma200_baseline": stats_sma,
        "spy_buy_and_hold": stats_bh,
        "incremental_vs_sma200": {
            "mean_daily_spread": round(float(diff_vs_sma.mean()), 6),
            "nw_t": round(nw_t, 3) if math.isfinite(nw_t) else None,
            "p_value": round(p_val, 5) if math.isfinite(p_val) else None,
            "sharpe_delta": sharpe_delta,
            "max_drawdown_improvement": mdd_delta,
            "beats_sma200_statistically_at_5pct": statistically_significant,
        },
        "honest_conclusion": (
            "M01 在次日开盘价可执行口径下相对简单 SMA200 统计显著占优（仍需全新独立样本复核）"
            if statistically_significant
            else "M01 在次日开盘价可执行口径下相对简单 SMA200 趋势模型未达到 5% 统计显著超额收益，必须保持 observation（0 权重），不得升为正式评分"
        ),
    }


def run_historical_backtest(
    macro_panel: pd.DataFrame,
    breadth_df: pd.DataFrame | None = None,
    *,
    horizon_days: int = 20,
    allow_sealed: bool = False,
) -> dict[str, Any]:
    """Run causal fixed-rule backtest across historical regimes (strictly `< SEAL_START` by default)."""
    if macro_panel is None or macro_panel.empty:
        return {"status": "missing", "periods": {}, "warnings_eval": {}, "baseline_comparison": {"status": "missing"}}
    mp, bf = _restrict_research_scope(macro_panel, breadth_df, allow_sealed=allow_sealed)
    if mp.empty:
        return {"status": "insufficient_pre_seal_history", "periods": {}, "warnings_eval": {}, "baseline_comparison": {"status": "missing"}}

    warnings_df = compute_risk_warnings(mp, bf)
    states_df = classify_market_states(mp, bf, warnings_df)
    spy = mp.get("SPY", pd.Series(np.nan, index=mp.index))

    periods_out: dict[str, Any] = {}
    for pid, zh, start_s, end_s in HISTORICAL_PERIODS:
        sub_macro = mp.loc[start_s:end_s]
        if sub_macro.empty:
            periods_out[pid] = {
                "name_zh": zh, "start": start_s, "end": end_s,
                "coverage_status": "missing_in_dataset", "sessions": 0,
                "note": "当前加载数据集未覆盖该历史区间（如需 2008 完整股票广度，请配合 data-prices Release 的 prices_spliced + sp500_members）",
            }
            continue
        sub_spy = spy.reindex(sub_macro.index)
        has_spy = bool(sub_spy.notna().sum() >= 20)
        sub_states = states_df.reindex(sub_macro.index)
        sub_warnings = warnings_df.reindex(sub_macro.index)
        vix_max = float(sub_macro["VIX"].max()) if "VIX" in sub_macro and sub_macro["VIX"].notna().any() else None
        spy_dd = spy_ret = None
        if has_spy:
            clean_spy = sub_spy.dropna()
            spy_ret = round(float(clean_spy.iloc[-1] / clean_spy.iloc[0] - 1.0), 4)
            spy_dd = round(float((clean_spy / clean_spy.cummax() - 1.0).min()), 4)
        periods_out[pid] = {
            "name_zh": zh,
            "start": sub_macro.index.min().date().isoformat(),
            "end": sub_macro.index.max().date().isoformat(),
            "sessions": int(len(sub_macro)),
            "coverage_status": "full_equity_and_macro" if has_spy else "macro_only_no_equity_spy",
            "spy_period_return": spy_ret,
            "spy_max_drawdown": spy_dd,
            "vix_peak": round(vix_max, 2) if vix_max is not None else None,
            "state_day_counts": {k: int(v) for k, v in sub_states["state"].value_counts().to_dict().items()},
            "warning_fire_days": {col: int(sub_warnings[col].sum()) for col in sub_warnings.columns},
            "per_state_forward": _summarize_state_returns(sub_spy, sub_states["state"], horizon=horizon_days) if has_spy else {},
        }

    warnings_eval = evaluate_warning_signals(spy, warnings_df, horizon_days=horizon_days) if spy.notna().sum() >= 60 else {}
    baseline_cmp = compare_m01_vs_simple_trend_baseline(mp, states_df, allow_sealed=allow_sealed)
    return {
        "status": "observation_backtest",
        "sealed_included": bool(allow_sealed),
        "horizon_days": horizon_days,
        "date_range": [mp.index.min().date().isoformat(), mp.index.max().date().isoformat()],
        "total_sessions": int(len(mp)),
        "sealed_cutoff": SEAL_START.date().isoformat(),
        "preregistration": M01_PREREGISTRATION_LEDGER,
        "periods": periods_out,
        "overall_per_state_forward": _summarize_state_returns(spy, states_df["state"], horizon=horizon_days) if spy.notna().sum() >= 60 else {},
        "warnings_eval": warnings_eval,
        "baseline_comparison": baseline_cmp,
        "note": "默认研究流程严格截断于 SEAL_START 之前且不输出封存段结果；基准对比采用次日真实开盘价执行口径；未经校准的风险分不得表述为真实概率。",
    }


def rolling_oos_validation(
    macro_panel: pd.DataFrame,
    breadth_df: pd.DataFrame | None = None,
    *,
    min_train_sessions: int = 252,
    oos_step_sessions: int = 63,
    horizon_days: int = 20,
    allow_sealed: bool = False,
) -> dict[str, Any]:
    """Strict causal rolling OOS validation.

    Default research mode (`allow_sealed=False`) STRICTLY truncates `< SEAL_START` and redacts
    all sealed-period outputs (`sealed_summary.metrics_redacted=True`) so sealed data can NEVER
    be inspected during research or iteration.
    """
    if macro_panel is None or macro_panel.empty:
        return {"status": "insufficient_history", "folds": [], "pre_seal_summary": {}, "sealed_summary": {"status": "sealed_redacted_in_default_research", "metrics_redacted": True}}
    mp, bf = _restrict_research_scope(macro_panel, breadth_df, allow_sealed=allow_sealed)
    if len(mp) < min_train_sessions + horizon_days + 5:
        return {"status": "insufficient_history", "folds": [], "pre_seal_summary": {}, "sealed_summary": {"status": "sealed_redacted_in_default_research", "metrics_redacted": True}}

    spy = pd.to_numeric(mp.get("SPY"), errors="coerce")
    if spy.notna().sum() < min_train_sessions + horizon_days:
        return {"status": "insufficient_spy_history", "folds": [], "pre_seal_summary": {}, "sealed_summary": {"status": "sealed_redacted_in_default_research", "metrics_redacted": True}}

    idx = mp.index
    n = len(idx)
    oos_states_parts: list[pd.Series] = []
    oos_warnings_parts: list[pd.DataFrame] = []
    folds: list[dict[str, Any]] = []

    t = min_train_sessions
    fold_id = 0
    while t < n - horizon_days:
        fold_id += 1
        end_i = min(n, t + oos_step_sessions)
        prefix_macro = mp.iloc[:end_i]
        prefix_breadth = bf.reindex(prefix_macro.index) if bf is not None else None
        w_prefix = compute_risk_warnings(prefix_macro, prefix_breadth)
        st_prefix = classify_market_states(prefix_macro, prefix_breadth, w_prefix)

        oos_st = st_prefix["state"].iloc[t:end_i]
        oos_w = w_prefix.iloc[t:end_i]
        oos_states_parts.append(oos_st)
        oos_warnings_parts.append(oos_w)

        block_start = idx[t].date().isoformat()
        block_end = idx[end_i - 1].date().isoformat()
        touches_seal = bool(idx[end_i - 1] >= SEAL_START)
        sub_spy = spy.iloc[t:end_i].dropna()
        block_ret = round(float(sub_spy.iloc[-1] / sub_spy.iloc[0] - 1.0), 4) if len(sub_spy) >= 2 else None
        dominant_state = oos_st.value_counts().index[0] if not oos_st.empty else "unknown"
        folds.append({
            "fold": fold_id,
            "train_end": idx[t - 1].date().isoformat(),
            "oos_start": block_start,
            "oos_end": block_end,
            "oos_sessions": int(end_i - t),
            "touches_seal": touches_seal,
            "spy_oos_return": block_ret,
            "dominant_state": dominant_state,
            "unknown_share": round(float(oos_st.eq("unknown").mean()), 4),
            "defensive_share": round(float(oos_st.isin(["top_risk", "bear"]).mean()), 4),
        })
        t = end_i

    if not oos_states_parts:
        return {"status": "no_oos_folds", "folds": [], "pre_seal_summary": {}, "sealed_summary": {"status": "sealed_redacted_in_default_research", "metrics_redacted": True}}

    all_oos_states = pd.concat(oos_states_parts)
    all_oos_warnings = pd.concat(oos_warnings_parts)

    pre_mask = all_oos_states.index < SEAL_START
    pre_states_df = pd.DataFrame({"state": all_oos_states[pre_mask]}, index=all_oos_states[pre_mask].index)
    pre_baseline = (
        compare_m01_vs_simple_trend_baseline(mp.reindex(pre_states_df.index), pre_states_df, allow_sealed=False)
        if len(pre_states_df) >= 60 else {"status": "insufficient_history"}
    )

    pre_summary = {
        "sessions": int(pre_mask.sum()),
        "per_state_non_overlap": _summarize_state_returns(spy, all_oos_states[pre_mask], horizon=horizon_days) if pre_mask.any() else {},
        "warnings_non_overlap": evaluate_warning_signals(spy, all_oos_warnings[pre_mask], horizon_days=horizon_days) if pre_mask.sum() >= 40 else {},
        "baseline_comparison_vs_sma200": pre_baseline,
    }

    if not allow_sealed:
        seal_summary: dict[str, Any] = {
            "status": "sealed_redacted_in_default_research",
            "sealed_cutoff": SEAL_START.date().isoformat(),
            "metrics_redacted": True,
            "reason": "默认研究流程（allow_sealed=False）严禁输出封存段结果",
        }
    else:
        seal_mask = all_oos_states.index >= SEAL_START
        seal_summary = {
            "status": "explicit_final_review_unlocked",
            "metrics_redacted": False,
            "sessions": int(seal_mask.sum()),
            "per_state_non_overlap": _summarize_state_returns(spy, all_oos_states[seal_mask], horizon=horizon_days) if seal_mask.any() else {},
            "warnings_non_overlap": evaluate_warning_signals(spy, all_oos_warnings[seal_mask], horizon_days=horizon_days) if seal_mask.sum() >= 40 else {},
        }
    return {
        "status": "completed_rolling_oos",
        "sealed_included": bool(allow_sealed),
        "min_train_sessions": min_train_sessions,
        "oos_step_sessions": oos_step_sessions,
        "horizon_days": horizon_days,
        "sealed_cutoff": SEAL_START.date().isoformat(),
        "preregistration": M01_PREREGISTRATION_LEDGER,
        "total_folds": len(folds),
        "folds": folds,
        "pre_seal_summary": pre_summary,
        "sealed_summary": seal_summary,
        "anti_leakage_guarantee": "默认研究模式严格截断 < SEAL_START 且不输出封存段指标；采用次日真实开盘价执行口径与严格非重叠窗口；所有已查看区间均登记于 consumed_oos_windows。",
    }
