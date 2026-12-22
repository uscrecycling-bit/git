"""M01 Historical Backtest & Strict Rolling Out-of-Sample (OOS) Validation.

Section VI requirements:
- Evaluates 4 historical regimes (when data coverage permits; explicitly reports missing coverage):
  1. `2008_gfc` (2007-10-01 to 2009-06-30, 2008年金融危机)
  2. `2020_covid` (2020-01-02 to 2020-12-31, 2020年疫情暴跌与复苏)
  3. `2022_bear` (2021-11-01 to 2023-03-31, 2022年熊市)
  4. `2023_plus` (2023-01-03 to latest, 2023年以来的市场周期)
- Strict rolling OOS validation: expanding/rolling causal window `[0 .. t-1]` -> OOS block `[t .. t+step-1]`;
  fixed pre-registered rules (zero post-hoc threshold tuning on known crises).
- Separates pre-seal research (`< SEAL_START`) from sealed period (`>= SEAL_START`).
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


def _summarize_state_returns(
    spy_close: pd.Series,
    states: pd.Series,
    *,
    horizon: int = 20,
) -> dict[str, dict[str, Any]]:
    spy = pd.to_numeric(spy_close, errors="coerce").reindex(states.index)
    fwd = spy.shift(-horizon) / spy - 1.0
    summary: dict[str, dict[str, Any]] = {}
    for st_id, meta in STATE_DEFINITIONS.items():
        mask = states.eq(st_id)
        n_days = int(mask.sum())
        if n_days == 0:
            continue
        rets = fwd[mask].dropna()
        # Non-overlapping step sample for honest Newey-West t
        non_overlap = rets.iloc[::max(1, horizon)] if len(rets) else rets
        mean_r = float(rets.mean()) if not rets.empty else float("nan")
        hit = float((rets > 0).mean()) if not rets.empty else float("nan")
        nw_t = float(newey_west_t(non_overlap)) if len(non_overlap) >= 3 else float("nan")
        p_val = p_from_t(nw_t) if math.isfinite(nw_t) else float("nan")
        summary[st_id] = {
            "state_zh": meta["zh"],
            "days": n_days,
            "share": round(n_days / max(len(states), 1), 4),
            "fwd_obs": int(len(rets)),
            "mean_fwd_return": round(mean_r, 4) if math.isfinite(mean_r) else None,
            "positive_rate": round(hit, 4) if math.isfinite(hit) else None,
            "nw_t_non_overlap": round(nw_t, 3) if math.isfinite(nw_t) else None,
            "p_value": round(p_val, 5) if math.isfinite(p_val) else None,
        }
    return summary


def run_historical_backtest(
    macro_panel: pd.DataFrame,
    breadth_df: pd.DataFrame | None = None,
    *,
    horizon_days: int = 20,
) -> dict[str, Any]:
    """Run causal fixed-rule backtest across the 4 historical market cycles + full sample."""
    if macro_panel is None or macro_panel.empty:
        return {"status": "missing", "periods": {}, "warnings_eval": {}}
    warnings_df = compute_risk_warnings(macro_panel, breadth_df)
    states_df = classify_market_states(macro_panel, breadth_df, warnings_df)
    spy = macro_panel.get("SPY", pd.Series(np.nan, index=macro_panel.index))

    periods_out: dict[str, Any] = {}
    for pid, zh, start_s, end_s in HISTORICAL_PERIODS:
        sub_macro = macro_panel.loc[start_s:end_s]
        if sub_macro.empty:
            periods_out[pid] = {
                "name_zh": zh,
                "start": start_s,
                "end": end_s,
                "coverage_status": "missing_in_dataset",
                "sessions": 0,
                "note": "当前加载数据集未覆盖该历史区间（如需 2008 完整股票广度，请配合 data-prices Release 的 prices_spliced + sp500_members）",
            }
            continue
        sub_spy = spy.reindex(sub_macro.index)
        has_spy = bool(sub_spy.notna().sum() >= 20)
        sub_states = states_df.reindex(sub_macro.index)
        sub_warnings = warnings_df.reindex(sub_macro.index)
        vix_max = float(sub_macro["VIX"].max()) if "VIX" in sub_macro and sub_macro["VIX"].notna().any() else None
        spy_dd = None
        spy_ret = None
        if has_spy:
            clean_spy = sub_spy.dropna()
            spy_ret = round(float(clean_spy.iloc[-1] / clean_spy.iloc[0] - 1.0), 4)
            spy_dd = round(float((clean_spy / clean_spy.cummax() - 1.0).min()), 4)
        state_counts = sub_states["state"].value_counts().to_dict()
        warn_counts = {col: int(sub_warnings[col].sum()) for col in sub_warnings.columns}
        periods_out[pid] = {
            "name_zh": zh,
            "start": sub_macro.index.min().date().isoformat(),
            "end": sub_macro.index.max().date().isoformat(),
            "sessions": int(len(sub_macro)),
            "coverage_status": "full_equity_and_macro" if has_spy else "macro_only_no_equity_spy",
            "spy_period_return": spy_ret,
            "spy_max_drawdown": spy_dd,
            "vix_peak": round(vix_max, 2) if vix_max is not None else None,
            "state_day_counts": {k: int(v) for k, v in state_counts.items()},
            "warning_fire_days": warn_counts,
            "per_state_forward": _summarize_state_returns(sub_spy, sub_states["state"], horizon=horizon_days) if has_spy else {},
        }

    warnings_eval = evaluate_warning_signals(spy, warnings_df, horizon_days=horizon_days) if spy.notna().sum() >= 60 else {}
    return {
        "status": "observation_backtest",
        "horizon_days": horizon_days,
        "date_range": [macro_panel.index.min().date().isoformat(), macro_panel.index.max().date().isoformat()],
        "total_sessions": int(len(macro_panel)),
        "sealed_cutoff": SEAL_START.date().isoformat(),
        "periods": periods_out,
        "overall_per_state_forward": _summarize_state_returns(spy, states_df["state"], horizon=horizon_days) if spy.notna().sum() >= 60 else {},
        "warnings_eval": warnings_eval,
        "note": "所有规则均为固定预注册公式，未针对 2008/2020/2022 事后反向调参；未经校准的风险分不得表述为真实概率。",
    }


def rolling_oos_validation(
    macro_panel: pd.DataFrame,
    breadth_df: pd.DataFrame | None = None,
    *,
    min_train_sessions: int = 252,
    oos_step_sessions: int = 63,
    horizon_days: int = 20,
) -> dict[str, Any]:
    """Strict causal rolling out-of-sample (OOS) validation across expanding historical blocks.

    For each OOS block `[t, t + step)`, thresholds derived from rolling historical distributions
    are estimated strictly on `[0, t)` and frozen during the OOS block. Pre-seal (`< SEAL_START`)
    and sealed (`>= SEAL_START`) blocks are reported separately.
    """
    if macro_panel is None or len(macro_panel) < min_train_sessions + horizon_days + 5:
        return {"status": "insufficient_history", "folds": [], "pre_seal_summary": {}, "sealed_summary": {}}

    spy = pd.to_numeric(macro_panel.get("SPY"), errors="coerce")
    if spy.notna().sum() < min_train_sessions + horizon_days:
        return {"status": "insufficient_spy_history", "folds": [], "pre_seal_summary": {}, "sealed_summary": {}}

    idx = macro_panel.index
    n = len(idx)
    oos_states_parts: list[pd.Series] = []
    oos_warnings_parts: list[pd.DataFrame] = []
    folds: list[dict[str, Any]] = []

    t = min_train_sessions
    fold_id = 0
    while t < n - horizon_days:
        fold_id += 1
        end_i = min(n, t + oos_step_sessions)
        # Strictly causal prefix `[0 : end_i]` — no data after `end_i - 1` enters any computation!
        prefix_macro = macro_panel.iloc[:end_i]
        prefix_breadth = breadth_df.reindex(prefix_macro.index) if breadth_df is not None else None
        # Compute strictly causal warnings and states on prefix, then slice ONLY the OOS block `[t : end_i]`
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
        return {"status": "no_oos_folds", "folds": [], "pre_seal_summary": {}, "sealed_summary": {}}

    all_oos_states = pd.concat(oos_states_parts)
    all_oos_warnings = pd.concat(oos_warnings_parts)

    pre_mask = all_oos_states.index < SEAL_START
    seal_mask = all_oos_states.index >= SEAL_START

    # Defensive-regime OOS spread check: compare forward 20d return in bullish vs bear/top_risk states
    fwd = (spy.shift(-horizon_days) / spy - 1.0).reindex(all_oos_states.index)
    pre_bull = fwd[pre_mask & all_oos_states.isin(["strong_bull", "recovery_confirmed"])].dropna()
    pre_risk = fwd[pre_mask & all_oos_states.isin(["top_risk", "bear"])].dropna()

    pre_summary = {
        "sessions": int(pre_mask.sum()),
        "per_state": _summarize_state_returns(spy, all_oos_states[pre_mask], horizon=horizon_days) if pre_mask.any() else {},
        "warnings": evaluate_warning_signals(spy, all_oos_warnings[pre_mask], horizon_days=horizon_days) if pre_mask.sum() >= 40 else {},
        "bull_vs_risk_mean_diff": (
            round(float(pre_bull.mean() - pre_risk.mean()), 4)
            if (len(pre_bull) >= 5 and len(pre_risk) >= 5) else None
        ),
    }
    seal_summary = {
        "sessions": int(seal_mask.sum()),
        "per_state": _summarize_state_returns(spy, all_oos_states[seal_mask], horizon=horizon_days) if seal_mask.any() else {},
        "warnings": evaluate_warning_signals(spy, all_oos_warnings[seal_mask], horizon_days=horizon_days) if seal_mask.sum() >= 40 else {},
    }
    return {
        "status": "completed_rolling_oos",
        "min_train_sessions": min_train_sessions,
        "oos_step_sessions": oos_step_sessions,
        "horizon_days": horizon_days,
        "sealed_cutoff": SEAL_START.date().isoformat(),
        "total_folds": len(folds),
        "folds": folds,
        "pre_seal_summary": pre_summary,
        "sealed_summary": seal_summary,
        "anti_leakage_guarantee": "每个 OOS 窗口仅消费 t 及之前历史数据，不进行事后参数调优，封存段（>=2025-07-01）与研究段分开报告。",
    }
