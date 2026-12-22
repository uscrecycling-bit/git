"""M01 Six Candidate Market States (+ Unknown) and Six Causal Market Risk Warnings.

PR #169 Review Fixes:
- Fix #5: Strict non-overlapping forward evaluation (`min_spacing >= horizon_days`) so overlapping
  forward windows NEVER inflate Newey–West t-statistics or p-values.
- Fix #6: Re-evaluates all 6 risk warnings with explicit `confirmation_delay_days`,
  `net_effective_lead_days`, `baseline_hit_rate`, `lift_over_baseline`, `hit_rate`,
  `false_alarm_rate`, and strictly non-overlapping `nw_t` / `p_value`.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from quant_lab.mre.timeseries import newey_west_t
from quant_lab.research_protocol import p_from_t

STATE_DEFINITIONS: dict[str, dict[str, Any]] = {
    "strong_bull": {
        "zh": "强势牛市",
        "math_definition": "SPY > SMA50 > SMA200 ∧ Δ20(SMA200) > 0 ∧ above_200d ≥ 0.60 ∧ VIX < 20 ∧ VIX/VIX3M < 0.98 ∧ top_warnings = 0",
        "trigger": "指数多头排列、长期均线向上、广度 ≥60% 且波动率平静无顶部预警",
        "confirm_sessions": 3,
        "invalidation": "SPY 收盘跌破 SMA50，或 above_200d < 0.50，或 VIX ≥ 25",
    },
    "weak_bull": {
        "zh": "弱势牛市",
        "math_definition": "SPY > SMA200 ∧ ¬strong_bull ∧ ¬top_risk ∧ (0.40 ≤ above_200d < 0.60 ∨ SPY ≤ SMA50 ∨ RSP/SPY_63d < -0.02)",
        "trigger": "指数仍在 200 日线上方，但广度偏窄、中小盘落后或短线回踩 50 日线",
        "confirm_sessions": 3,
        "invalidation": "SPY 连续 3 日跌破 SMA200 转弱，或广度重回 ≥60% 且 VIX < 20 晋级强势牛市",
    },
    "top_risk": {
        "zh": "顶部风险",
        "math_definition": "SPY > SMA200 ∧ SPY ≥ 0.95·max_63(SPY) ∧ (W1 ∨ W2 ∨ (W3 ∧ W4) ∨ (W5 ∧ above_50d < 0.50))",
        "trigger": "指数处于近 63 日高位区，但触发广度背离、窄参与度、科技/小盘撕裂或新低扩散预警",
        "confirm_sessions": 2,
        "invalidation": "广度修复至 above_50d ≥ 0.60 且 new_low_52w_pct < 0.03 且背离预警全部解除",
    },
    "bear": {
        "zh": "熊市",
        "math_definition": "SPY < SMA200 ∧ SPY < SMA50 ∧ (above_200d < 0.40 ∨ VIX ≥ 25 ∨ HY_SPREAD > MA60(HY)) ∧ ¬bottom_building ∧ ¬recovery_confirmed",
        "trigger": "指数跌破 50/200 日均线，叠加广度低于 40% 或高波动/信用走阔",
        "confirm_sessions": 3,
        "invalidation": "SPY 收复 SMA50 且广度修复，或触发底部构筑 / 复苏确认条件",
    },
    "bottom_building": {
        "zh": "底部构筑",
        "math_definition": "SPY < SMA200 ∧ (min_20(above_200d) ≤ 0.25 ∨ max_20(VIX) ≥ 28) ∧ (W6 ∨ (VIX/VIX3M < 0.98 ∧ max_10(VIX/VIX3M) > 1.05))",
        "trigger": "经历极弱广度或高恐慌冲击后，出现恐慌退潮、新低收敛或 20 日广度反弹修复",
        "confirm_sessions": 2,
        "invalidation": "SPY 跌破近 20 日低点且 52 周新低比例重新扩大",
    },
    "recovery_confirmed": {
        "zh": "复苏确认",
        "math_definition": "recent_60d(bear ∨ bottom_building) ∧ SPY > SMA50 ∧ above_50d ≥ 0.55 ∧ VIX/VIX3M < 1.0 ∧ (mcclellan > 0 ∨ Δ20(ad_line) > 0)",
        "trigger": "熊市或底部构筑后 60 个交易日内，指数站稳 SMA50 且 50 日广度 ≥55%、波动期限恢复正常",
        "confirm_sessions": 3,
        "invalidation": "SPY 重新跌破 SMA50 且 above_50d < 0.40",
    },
    "unknown": {
        "zh": "未知状态",
        "math_definition": "coverage < min_coverage ∨ missing(SPY/VIX) ∨ unconfirmed_transition",
        "trigger": "核心行情/广度/波动率覆盖不足，或处于状态切换未满确认交易日区间",
        "confirm_sessions": 1,
        "invalidation": "数据覆盖达标且满足任一候选状态连续确认天数",
    },
}

# Explicit confirmation delay (sessions required before each warning is actionable)
WARNING_CONFIRMATION_DELAY: dict[str, int] = {
    "W1_index_up_breadth_down": 2,          # 2-session confirmation to suppress 1-day breadth noise
    "W2_new_high_narrow_participation": 1,  # confirmed on close of new 63d high session
    "W3_tech_smallcap_divergence": 2,       # 2-session confirmation of QQQ>SMA50 & IWM<SMA50 split
    "W4_vix_bond_vol_stress": 1,            # immediate close confirmation on simultaneous vol stress
    "W5_expanding_new_lows": 3,             # 3-session persistence requirement
    "W6_breadth_repair_from_extreme": 2,    # 2-session repair confirmation
}


def compute_risk_warnings(
    macro_panel: pd.DataFrame,
    breadth_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute all 6 causal market risk warning boolean indicators with explicit confirmation persistence."""
    idx = macro_panel.index
    b = breadth_df.reindex(idx) if (breadth_df is not None and not breadth_df.empty) else pd.DataFrame(index=idx)

    spy = macro_panel["SPY"] if "SPY" in macro_panel else pd.Series(np.nan, index=idx)
    spy_ret_20 = spy / spy.shift(20) - 1.0
    spy_prior_hi63 = spy.shift(1).rolling(63, min_periods=45).max()

    above_200 = b["above_200d"] if "above_200d" in b else pd.Series(np.nan, index=idx)
    above_50 = b["above_50d"] if "above_50d" in b else pd.Series(np.nan, index=idx)
    above_20 = b["above_20d"] if "above_20d" in b else pd.Series(np.nan, index=idx)
    ad_line = b["ad_line"] if "ad_line" in b else pd.Series(np.nan, index=idx)
    mcc = b["mcclellan_oscillator"] if "mcclellan_oscillator" in b else pd.Series(np.nan, index=idx)
    nl_pct = b["new_low_52w_pct"] if "new_low_52w_pct" in b else pd.Series(np.nan, index=idx)
    div_63 = b["index_breadth_divergence_63d"].fillna(False).astype(bool) if "index_breadth_divergence_63d" in b else pd.Series(False, index=idx)

    rsp_spy_63 = (
        b["rsp_spy_rel_63d"] if ("rsp_spy_rel_63d" in b and b["rsp_spy_rel_63d"].notna().any())
        else macro_panel.get("rsp_spy_rel_63d", pd.Series(np.nan, index=idx))
    )

    def _confirm(raw_bool: pd.Series, k: int) -> pd.Series:
        s = raw_bool.fillna(False).astype(int)
        return s.rolling(k, min_periods=k).sum().eq(k).fillna(False)

    out = pd.DataFrame(index=idx)

    # W1: 指数上涨但市场广度下降 (2-session confirmation)
    breadth_falling = (above_50.diff(20) < -0.08) | (ad_line.diff(20) < 0)
    proxy_w1 = rsp_spy_63.lt(-0.03) & above_50.isna()
    w1_raw = (spy_ret_20 > 0.02) & (breadth_falling.fillna(False) | proxy_w1.fillna(False))
    out["W1_index_up_breadth_down"] = _confirm(w1_raw, WARNING_CONFIRMATION_DELAY["W1_index_up_breadth_down"])

    # W2: 指数创新高但参与股票减少 (1-session confirmation)
    new_hi = spy.gt(spy_prior_hi63)
    narrow = div_63 | (rsp_spy_63.lt(-0.03).fillna(False))
    out["W2_new_high_narrow_participation"] = _confirm(new_hi.fillna(False) & narrow, WARNING_CONFIRMATION_DELAY["W2_new_high_narrow_participation"])

    # W3: 科技股与小盘股趋势背离 (2-session confirmation)
    if {"QQQ", "IWM", "qqq_sma50", "iwm_sma50", "qqq_iwm_ret_diff_63d"} <= set(macro_panel.columns):
        w3_raw = (
            macro_panel["QQQ"].gt(macro_panel["qqq_sma50"])
            & macro_panel["IWM"].lt(macro_panel["iwm_sma50"])
            & macro_panel["qqq_iwm_ret_diff_63d"].gt(0.06)
        )
        out["W3_tech_smallcap_divergence"] = _confirm(w3_raw, WARNING_CONFIRMATION_DELAY["W3_tech_smallcap_divergence"])
    else:
        out["W3_tech_smallcap_divergence"] = False

    # W4: VIX 与债券波动率异常 (non-expired VIX/VIX3M + MOVE or TLT vol proxy)
    vix = macro_panel.get("VIX", pd.Series(np.nan, index=idx))
    vix_ratio = macro_panel.get("vix_term_ratio", pd.Series(np.nan, index=idx))
    move = macro_panel.get("MOVE", pd.Series(np.nan, index=idx))
    tlt_vol = macro_panel.get("tlt_vol_20d", pd.Series(np.nan, index=idx))
    vix_stress = (vix_ratio > 1.0) | (vix >= 25.0)
    bond_stress = np.where(move.notna(), move >= 110.0, tlt_vol >= 0.18)
    out["W4_vix_bond_vol_stress"] = _confirm(
        vix_stress.fillna(False) & pd.Series(bond_stress, index=idx).fillna(False),
        WARNING_CONFIRMATION_DELAY["W4_vix_bond_vol_stress"],
    )

    # W5: 市场新低数量持续扩大 (3-session persistence)
    nl_high_3d = (nl_pct >= 0.05).rolling(3, min_periods=3).sum().eq(3)
    nl_expanding = nl_pct.rolling(5, min_periods=3).mean() > (1.5 * nl_pct.rolling(20, min_periods=10).mean()).clip(lower=0.03)
    out["W5_expanding_new_lows"] = _confirm(nl_high_3d | nl_expanding, WARNING_CONFIRMATION_DELAY["W5_expanding_new_lows"])

    # W6: 市场广度由极弱转向修复 (2-session confirmation)
    extreme_weak = (above_200.rolling(20, min_periods=10).min() <= 0.25) | (above_50.rolling(20, min_periods=10).min() <= 0.15)
    repairing = (above_20 - above_20.rolling(10, min_periods=5).min() >= 0.15) & (mcc.fillna(0.0) > 0)
    vix_panic_peak = vix_ratio.shift(1).rolling(10, min_periods=5).max() > 1.05
    vix_relief = vix_panic_peak & (vix_ratio < 0.96) & above_200.isna()
    w6_raw = (extreme_weak.fillna(False) & repairing.fillna(False)) | vix_relief.fillna(False)
    out["W6_breadth_repair_from_extreme"] = _confirm(w6_raw, WARNING_CONFIRMATION_DELAY["W6_breadth_repair_from_extreme"])

    return out.astype(bool)


def classify_market_states(
    macro_panel: pd.DataFrame,
    breadth_df: pd.DataFrame | None = None,
    warnings_df: pd.DataFrame | None = None,
    *,
    min_breadth_coverage: float = 0.70,
) -> pd.DataFrame:
    """Classify each trading session into one of 6 candidate states or `unknown` with confirmation lags."""
    idx = macro_panel.index
    if warnings_df is None:
        warnings_df = compute_risk_warnings(macro_panel, breadth_df)
    b = breadth_df.reindex(idx) if (breadth_df is not None and not breadth_df.empty) else pd.DataFrame(index=idx)

    spy = macro_panel.get("SPY", pd.Series(np.nan, index=idx))
    sma50 = macro_panel.get("spy_sma50", spy.rolling(50, min_periods=40).mean())
    sma200 = macro_panel.get("spy_sma200", spy.rolling(200, min_periods=150).mean())
    sma200_slope = sma200.diff(20)
    spy_hi63 = spy.rolling(63, min_periods=45).max()

    vix = macro_panel.get("VIX", pd.Series(np.nan, index=idx))
    vix_ratio = macro_panel.get("vix_term_ratio", pd.Series(np.nan, index=idx))
    vix_peak20 = vix.rolling(20, min_periods=10).max()
    vix_ratio_peak10 = vix_ratio.shift(1).rolling(10, min_periods=5).max()
    credit_widen = macro_panel.get("credit_widening", pd.Series(False, index=idx)).fillna(False)
    rsp_spy_63 = macro_panel.get("rsp_spy_rel_63d", pd.Series(np.nan, index=idx))

    has_breadth = "above_200d" in b.columns and b["above_200d"].notna().any()
    a200 = b["above_200d"] if has_breadth else pd.Series(np.nan, index=idx)
    a50 = b["above_50d"] if "above_50d" in b else pd.Series(np.nan, index=idx)
    a200_min20 = a200.rolling(20, min_periods=10).min()
    mcc = b["mcclellan_oscillator"] if "mcclellan_oscillator" in b else pd.Series(np.nan, index=idx)
    adl_chg20 = b["ad_line"].diff(20) if "ad_line" in b else pd.Series(np.nan, index=idx)
    b_cov = b["coverage"] if "coverage" in b else pd.Series(0.0, index=idx)

    raw_states: list[str] = []
    confirmed_states: list[str] = []
    confirm_counts: list[int] = []
    trend_strengths: list[float | None] = []

    current_confirmed = "unknown"
    pending_state = "unknown"
    pending_streak = 0
    recent_bear_history: list[bool] = []

    for i in range(len(idx)):
        p = spy.iloc[i]
        m50 = sma50.iloc[i]
        m200 = sma200.iloc[i]
        v = vix.iloc[i]
        vr = vix_ratio.iloc[i]

        if pd.notna(p) and pd.notna(m50) and pd.notna(m200) and m200 > 0:
            dist200 = (p / m200 - 1.0)
            dist50 = (p / m50 - 1.0)
            ts = 50.0 + np.clip(dist200 * 250.0, -30.0, 30.0) + np.clip(dist50 * 200.0, -20.0, 20.0)
            trend_strengths.append(round(float(np.clip(ts, 0.0, 100.0)), 2))
        else:
            trend_strengths.append(None)

        if pd.isna(p) or pd.isna(m50) or pd.isna(m200) or pd.isna(v):
            raw = "unknown"
        else:
            w1 = bool(warnings_df["W1_index_up_breadth_down"].iloc[i])
            w2 = bool(warnings_df["W2_new_high_narrow_participation"].iloc[i])
            w3 = bool(warnings_df["W3_tech_smallcap_divergence"].iloc[i])
            w4 = bool(warnings_df["W4_vix_bond_vol_stress"].iloc[i])
            w5 = bool(warnings_df["W5_expanding_new_lows"].iloc[i])
            w6 = bool(warnings_df["W6_breadth_repair_from_extreme"].iloc[i])

            cov_ok = bool(has_breadth and pd.notna(b_cov.iloc[i]) and b_cov.iloc[i] >= min_breadth_coverage and pd.notna(a200.iloc[i]))
            a200_v = float(a200.iloc[i]) if cov_ok else None
            a50_v = float(a50.iloc[i]) if (cov_ok and pd.notna(a50.iloc[i])) else None
            vr_ok = bool(pd.notna(vr) and vr < 0.98)
            panic_sub = bool(pd.notna(vr) and pd.notna(vix_ratio_peak10.iloc[i]) and vix_ratio_peak10.iloc[i] > 1.05 and vr < 0.98)
            had_recent_bear = any(recent_bear_history[-60:])

            near_high = bool(pd.notna(spy_hi63.iloc[i]) and spy_hi63.iloc[i] > 0 and p >= 0.95 * spy_hi63.iloc[i])
            top_warn = w1 or w2 or (w3 and w4) or (w5 and (a50_v is None or a50_v < 0.50))

            if p < m200:
                prior_stress = bool(
                    (pd.notna(a200_min20.iloc[i]) and a200_min20.iloc[i] <= 0.25)
                    or (pd.notna(vix_peak20.iloc[i]) and vix_peak20.iloc[i] >= 28.0)
                )
                if prior_stress and (w6 or panic_sub):
                    raw = "bottom_building"
                elif had_recent_bear and p > m50 and (a50_v is None or a50_v >= 0.55) and (pd.isna(vr) or vr < 1.0):
                    raw = "recovery_confirmed"
                elif p < m50 and ((a200_v is not None and a200_v < 0.40) or v >= 25.0 or bool(credit_widen.iloc[i])):
                    raw = "bear"
                else:
                    raw = "unknown"
            else:
                breadth_strong = (a200_v is not None and a200_v >= 0.60) if cov_ok else (pd.isna(rsp_spy_63.iloc[i]) or rsp_spy_63.iloc[i] >= -0.02)
                if near_high and top_warn:
                    raw = "top_risk"
                elif had_recent_bear and p > m50 and (a50_v is None or a50_v >= 0.55) and (pd.isna(vr) or vr < 1.0) and (
                    (pd.notna(mcc.iloc[i]) and mcc.iloc[i] > 0) or (pd.notna(adl_chg20.iloc[i]) and adl_chg20.iloc[i] > 0) or not cov_ok
                ):
                    raw = "recovery_confirmed"
                elif p > m50 and m50 > m200 and (pd.isna(sma200_slope.iloc[i]) or sma200_slope.iloc[i] > 0) and breadth_strong and v < 20.0 and (pd.isna(vr) or vr_ok) and not top_warn:
                    raw = "strong_bull"
                else:
                    raw = "weak_bull"

        raw_states.append(raw)
        if raw == pending_state:
            pending_streak += 1
        else:
            pending_state = raw
            pending_streak = 1

        req_confirm = int(STATE_DEFINITIONS[raw]["confirm_sessions"])
        if raw == "unknown":
            current_confirmed = "unknown"
        elif pending_streak >= req_confirm:
            current_confirmed = raw

        confirmed_states.append(current_confirmed)
        confirm_counts.append(pending_streak)
        recent_bear_history.append(current_confirmed in {"bear", "bottom_building"})

    return pd.DataFrame({
        "raw_state": raw_states,
        "state": confirmed_states,
        "state_zh": [STATE_DEFINITIONS[s]["zh"] for s in confirmed_states],
        "confirmation_streak": confirm_counts,
        "trend_strength": trend_strengths,
    }, index=idx)


def evaluate_warning_signals(
    spy_close: pd.Series,
    warnings_df: pd.DataFrame,
    *,
    horizon_days: int = 20,
    drawdown_threshold: float = -0.05,
    rebound_threshold: float = 0.05,
    cooldown_days: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate W1-W6 with STRICT non-overlapping windows (`spacing >= horizon_days`),
    explicit confirmation delay, unconditional baseline hit rate, lift, FPR, and NW-t.
    """
    # Fix #5: enforce min spacing >= horizon_days so consecutive forward windows NEVER overlap!
    effective_spacing = max(int(horizon_days), int(cooldown_days or horizon_days))
    spy = pd.to_numeric(spy_close, errors="coerce").reindex(warnings_df.index).dropna()
    wdf = warnings_df.reindex(spy.index).fillna(False).astype(bool)
    fwd_ret = spy.shift(-horizon_days) / spy - 1.0

    spy_vals = spy.to_numpy()
    n = len(spy_vals)
    fwd_min_ret = np.full(n, np.nan)
    fwd_max_ret = np.full(n, np.nan)
    days_to_trough = np.full(n, np.nan)
    days_to_rebound = np.full(n, np.nan)
    for i in range(n - 1):
        end_i = min(n, i + 1 + horizon_days)
        fut = spy_vals[i + 1:end_i]
        if len(fut) == 0 or not np.isfinite(spy_vals[i]) or spy_vals[i] <= 0:
            continue
        rels = fut / spy_vals[i] - 1.0
        fwd_min_ret[i] = float(np.nanmin(rels))
        fwd_max_ret[i] = float(np.nanmax(rels))
        below = np.where(rels <= drawdown_threshold)[0]
        if len(below):
            days_to_trough[i] = float(below[0] + 1)
        above = np.where(rels >= rebound_threshold)[0]
        if len(above):
            days_to_rebound[i] = float(above[0] + 1)

    # Unconditional non-overlapping baseline hit rates for honest lift comparison
    base_idx = list(range(0, max(0, n - horizon_days), horizon_days))
    base_dd_hit = float(np.mean([fwd_min_ret[i] <= drawdown_threshold for i in base_idx if np.isfinite(fwd_min_ret[i])])) if base_idx else float("nan")
    base_reb_hit = float(np.mean([fwd_max_ret[i] >= rebound_threshold for i in base_idx if np.isfinite(fwd_max_ret[i])])) if base_idx else float("nan")

    results: dict[str, dict[str, Any]] = {}
    for col in wdf.columns:
        is_positive_signal = col == "W6_breadth_repair_from_extreme"
        confirm_delay = int(WARNING_CONFIRMATION_DELAY.get(col, 1))
        sig = wdf[col].to_numpy()
        event_indices: list[int] = []
        last_i = -effective_spacing - 1
        for i, fired in enumerate(sig):
            if fired and (i - last_i) >= effective_spacing and i + horizon_days < n:
                event_indices.append(i)
                last_i = i
        count = len(event_indices)
        base_hr = base_reb_hit if is_positive_signal else base_dd_hit
        if count == 0:
            results[col] = {
                "signal_polarity": "bullish_repair" if is_positive_signal else "risk_warning",
                "non_overlap_events": 0,
                "min_spacing_days": effective_spacing,
                "horizon_days": horizon_days,
                "confirmation_delay_days": confirm_delay,
                "mean_fwd_return": None,
                "nw_t": None,
                "p_value": None,
                "hit_rate": None,
                "baseline_hit_rate": round(base_hr, 4) if math.isfinite(base_hr) else None,
                "lift_over_baseline": None,
                "false_alarm_rate": None,
                "median_lead_days": None,
                "net_effective_lead_days": None,
            }
            continue
        ev_rets = pd.Series([fwd_ret.iloc[i] for i in event_indices]).dropna()
        mean_r = float(ev_rets.mean()) if not ev_rets.empty else float("nan")
        t_val = float(newey_west_t(ev_rets)) if len(ev_rets) >= 3 else float("nan")
        p_val = p_from_t(t_val) if math.isfinite(t_val) else float("nan")
        if is_positive_signal:
            hits = [bool(np.isfinite(fwd_max_ret[i]) and fwd_max_ret[i] >= rebound_threshold) for i in event_indices]
            leads = [days_to_rebound[i] for i in event_indices if np.isfinite(days_to_rebound[i])]
        else:
            hits = [bool(np.isfinite(fwd_min_ret[i]) and fwd_min_ret[i] <= drawdown_threshold) for i in event_indices]
            leads = [days_to_trough[i] for i in event_indices if np.isfinite(days_to_trough[i])]
        hit_rate = float(np.mean(hits)) if hits else float("nan")
        med_lead = float(np.median(leads)) if leads else float("nan")
        results[col] = {
            "signal_polarity": "bullish_repair" if is_positive_signal else "risk_warning",
            "non_overlap_events": count,
            "min_spacing_days": effective_spacing,
            "horizon_days": horizon_days,
            "confirmation_delay_days": confirm_delay,
            "mean_fwd_return": round(mean_r, 4) if math.isfinite(mean_r) else None,
            "nw_t": round(t_val, 3) if math.isfinite(t_val) else None,
            "p_value": round(p_val, 5) if math.isfinite(p_val) else None,
            "hit_rate": round(hit_rate, 4) if math.isfinite(hit_rate) else None,
            "baseline_hit_rate": round(base_hr, 4) if math.isfinite(base_hr) else None,
            "lift_over_baseline": round(hit_rate - base_hr, 4) if (math.isfinite(hit_rate) and math.isfinite(base_hr)) else None,
            "false_alarm_rate": round(1.0 - hit_rate, 4) if math.isfinite(hit_rate) else None,
            "median_lead_days": round(med_lead, 1) if math.isfinite(med_lead) else None,
            "net_effective_lead_days": round(med_lead - confirm_delay, 1) if math.isfinite(med_lead) else None,
        }
    return results
