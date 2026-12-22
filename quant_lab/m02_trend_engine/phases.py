"""M02 Trend Lifecycle State Machine: Early Trend, Trend Continuation, Trend Exhaustion, and Trend Reversal.

Strict scientific rules:
- All 4 core trend lifecycle phases (+ `range_consolidation` and `unknown`) have exact mathematical
  definitions, trigger conditions, confirmation sessions, and explicit invalidation conditions.
- Strictly causal: phase at day `t` depends ONLY on bars `<= t` (zero lookahead).
- Uncalibrated fusion score (0–100) is NEVER presented as a real probability.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

PHASE_DEFINITIONS: dict[str, dict[str, Any]] = {
    "early_trend": {
        "zh": "趋势初期",
        "math_definition": "(Weinstein=2A_breakout ∨ (Close>SMA50>SMA150 ∧ Turtle_S1_breakout)) ∧ Elliott∈{early_impulse,mid_impulse,unknown} ∧ ¬Reversal ∧ Murphy>-50",
        "trigger": "温斯坦第二阶段初期（2A 放量/站稳 30 周线）或海龟 20 日首次突破，叠加波浪处于上升初期且无严重跨市场逆风",
        "confirm_sessions": 2,
        "invalidation": "收盘跌破 max(SMA150, Close - 2N) 或跌破海龟 10 日低点",
    },
    "trend_continuation": {
        "zh": "趋势延续",
        "math_definition": "Weinstein=2B_uptrend ∧ Close>SMA50>SMA150 ∧ slope150>0.002 ∧ (Turtle_S2_active ∨ Close>lo20) ∧ ExhaustionFlags<2 ∧ ¬Reversal",
        "trigger": "价格与均线呈健康多头排列、30 周均线持续上行、海龟通道保持多头且未出现多重衰竭特征",
        "confirm_sessions": 2,
        "invalidation": "收盘跌破 SMA50 且跌破海龟 20 日低点，或触发趋势衰竭/反转条件",
    },
    "trend_exhaustion": {
        "zh": "趋势衰竭",
        "math_definition": "(Close>SMA150 ∨ recent_stage2) ∧ (ExtFlag + Wave5Flag + MomDivFlag + Stage3OrHeadwindFlag ≥ 2) ∧ ¬Reversal",
        "trigger": "上升趋势末端同时满足至少两项衰竭证据：远离均线（≥3.5N 或 >25% 偏离 150 日线）、波浪第 5 浪/提前反转预警、高位动量背离、温斯坦第 3 阶段走平或墨菲跨市场逆风",
        "confirm_sessions": 2,
        "invalidation": "重新放量创海龟 55 日新高且动量背离解除回归趋势延续，或跌破支撑转为趋势反转",
    },
    "trend_reversal": {
        "zh": "趋势反转",
        "math_definition": "(Weinstein=stage_4_declining ∧ Close<SMA50) ∨ (Turtle_S2_exit ∧ Close<SMA50 ∧ (Elliott=corrective_down ∨ slope150<0))",
        "trigger": "温斯坦跌入第 4 阶段空头，或海龟 20 日破位叠加跌破 50 日线及波浪转空/长期均线拐头向下",
        "confirm_sessions": 2,
        "invalidation": "重新收复 SMA50 与 SMA150 且 150 日均线拐头向上并触发海龟 20 日突破",
    },
    "range_consolidation": {
        "zh": "区间震荡",
        "math_definition": "SMA150 valid ∧ ¬early_trend ∧ ¬trend_continuation ∧ ¬trend_exhaustion ∧ ¬trend_reversal",
        "trigger": "长期均线走平、价格在通道内拉锯，尚未形成有效突破或空头反转",
        "confirm_sessions": 2,
        "invalidation": "向上突破进入趋势初期，或向下破位转入趋势反转",
    },
    "unknown": {
        "zh": "未知状态",
        "math_definition": "SMA150 is NaN ∨ insufficient_bars(<150)",
        "trigger": "历史行情不足 150 个交易日或核心 OHLC 数据缺失，拒绝强行分类",
        "confirm_sessions": 1,
        "invalidation": "补齐至少 150 个有效交易日 OHLCV 数据",
    },
}


def classify_trend_phases(
    ohlcv: pd.DataFrame,
    weinstein_df: pd.DataFrame,
    elliott_df: pd.DataFrame,
    turtle_df: pd.DataFrame,
    murphy_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Classify each trading session into M02's 4 core lifecycle phases (+ range_consolidation, unknown).

    Returns causal DataFrame with:
    - `phase`, `raw_phase`, `confirmation_streak`, `exhaustion_flags_count`, `exhaustion_reasons`
    - `trend_fusion_score` (0–100 uncalibrated diagnostic, higher = healthier uptrend)
    - `invalidation_price` (causal stop/invalidation reference level)
    """
    idx = ohlcv.index
    n = len(idx)
    close = pd.to_numeric(ohlcv["Close"], errors="coerce")
    m_df = murphy_df.reindex(idx) if (murphy_df is not None and not murphy_df.empty) else pd.DataFrame(index=idx)

    # Causal rolling highs for momentum divergence check (exhaustion flag)
    c_max63 = close.rolling(63, min_periods=40).max()
    rsi14 = weinstein_df["rsi14"]
    rsi_max20 = rsi14.rolling(20, min_periods=10).max()
    roc20 = weinstein_df["roc20"]
    roc20_prev10 = roc20.shift(10)

    raw_phases: list[str] = []
    confirmed_phases: list[str] = []
    streaks: list[int] = []
    ex_counts: list[int] = []
    ex_reasons_list: list[str] = []
    fusion_scores: list[float] = []
    inval_prices: list[float] = []

    cur_phase = "unknown"
    pending_phase: str | None = None
    pending_cnt = 0
    cur_streak = 0
    recent_uptrend = 0

    for i in range(n):
        c = float(close.iloc[i]) if pd.notna(close.iloc[i]) else np.nan
        s50 = float(weinstein_df["sma50"].iloc[i]) if pd.notna(weinstein_df["sma50"].iloc[i]) else np.nan
        s150 = float(weinstein_df["sma150"].iloc[i]) if pd.notna(weinstein_df["sma150"].iloc[i]) else np.nan
        sl150 = float(weinstein_df["sma150_slope_20d"].iloc[i]) if pd.notna(weinstein_df["sma150_slope_20d"].iloc[i]) else np.nan
        ext150 = float(weinstein_df["ext_vs_sma150"].iloc[i]) if pd.notna(weinstein_df["ext_vs_sma150"].iloc[i]) else np.nan
        w_stage = str(weinstein_df["weinstein_stage"].iloc[i])
        w_sub = str(weinstein_df["weinstein_substage"].iloc[i])

        e_reg = str(elliott_df["elliott_regime"].iloc[i])
        e_weak = bool(elliott_df["elliott_weak"].iloc[i])
        e_early = bool(elliott_df["elliott_early_rev"].iloc[i])

        n_atr = float(turtle_df["turtle_n_atr"].iloc[i]) if pd.notna(turtle_df["turtle_n_atr"].iloc[i]) else np.nan
        lo10 = float(turtle_df["donchian_lo10"].iloc[i]) if pd.notna(turtle_df["donchian_lo10"].iloc[i]) else np.nan
        lo20 = float(turtle_df["donchian_lo20"].iloc[i]) if pd.notna(turtle_df["donchian_lo20"].iloc[i]) else np.nan
        hi20 = float(turtle_df["donchian_hi20"].iloc[i]) if pd.notna(turtle_df["donchian_hi20"].iloc[i]) else np.nan
        s1_brk = bool(turtle_df["turtle_s1_breakout"].iloc[i])
        s2_act = bool(turtle_df["turtle_s2_active"].iloc[i])
        s2_ex = bool(turtle_df["turtle_s2_exit"].iloc[i])
        atr_ext = float(turtle_df["atr_ext_from_sma50"].iloc[i]) if pd.notna(turtle_df["atr_ext_from_sma50"].iloc[i]) else np.nan

        m_score = float(m_df["murphy_score"].iloc[i]) if ("murphy_score" in m_df.columns and pd.notna(m_df["murphy_score"].iloc[i])) else np.nan

        if not (np.isfinite(c) and np.isfinite(s150) and np.isfinite(s50)):
            cand = "unknown"
            ex_cnt = 0
            ex_tags: list[str] = []
            f_score = np.nan
            inv_px = np.nan
        else:
            # Count causal exhaustion evidences
            ex_tags = []
            if (np.isfinite(atr_ext) and atr_ext >= 3.5) or (np.isfinite(ext150) and ext150 > 0.25):
                ex_tags.append("overextended_from_ma")
            if e_reg == "late_exhaustion" or (e_reg in {"mid_impulse", "late_exhaustion"} and (e_early or e_weak)):
                ex_tags.append("elliott_late_or_weak_wave")
            near_hi63 = np.isfinite(c_max63.iloc[i]) and c >= 0.96 * float(c_max63.iloc[i])
            rsi_div = np.isfinite(rsi14.iloc[i]) and np.isfinite(rsi_max20.iloc[i]) and (float(rsi14.iloc[i]) <= float(rsi_max20.iloc[i]) - 8.0)
            roc_fade = np.isfinite(roc20.iloc[i]) and np.isfinite(roc20_prev10.iloc[i]) and (float(roc20.iloc[i]) < float(roc20_prev10.iloc[i]) - 0.04)
            if near_hi63 and (rsi_div or roc_fade):
                ex_tags.append("momentum_divergence")
            if w_stage == "stage_3_topping" or (np.isfinite(m_score) and m_score <= -35.0):
                ex_tags.append("stage3_or_intermarket_headwind")
            ex_cnt = len(ex_tags)

            # 1) Reversal check (highest priority risk protection)
            is_reversal = (
                (w_stage == "stage_4_declining" and c < s50)
                or (s2_ex and c < s50 and (e_reg == "corrective_down" or (np.isfinite(sl150) and sl150 < 0)))
                or (c < s150 and c < s50 and e_reg == "corrective_down")
            )
            # 2) Exhaustion check (uptrend showing >=2 exhaustion warnings)
            in_or_recent_up = (c > s150) or (recent_uptrend > 0)
            is_exhaustion = (not is_reversal) and in_or_recent_up and (ex_cnt >= 2)
            # 3) Early trend check (Stage 2A onset or fresh Turtle S1 breakout above MAs)
            not_severe_headwind = (not np.isfinite(m_score)) or (m_score > -50.0)
            is_early = (
                (not is_reversal) and (not is_exhaustion) and not_severe_headwind
                and (
                    w_sub == "2A_breakout"
                    or (c > s50 > s150 and s1_brk and e_reg in {"early_impulse", "unknown"})
                )
            )
            # 4) Trend continuation check (sustained Stage 2B with healthy structure)
            is_cont = (
                (not is_reversal) and (not is_exhaustion) and (not is_early)
                and (c > s50 > s150) and (np.isfinite(sl150) and sl150 > 0.002)
                and (s2_act or (np.isfinite(lo20) and c > lo20))
            )

            if is_reversal:
                cand = "trend_reversal"
            elif is_exhaustion:
                cand = "trend_exhaustion"
            elif is_early:
                cand = "early_trend"
            elif is_cont:
                cand = "trend_continuation"
            else:
                cand = "range_consolidation"

            # Uncalibrated 4-pillar fusion score (0-100): Weinstein 35%, Turtle 30%, Elliott 20%, Murphy 15%
            w_pts = {"stage_2_advancing": 1.0, "stage_1_basing": 0.5, "stage_3_topping": 0.35, "stage_4_declining": 0.0}.get(w_stage, 0.5)
            if w_sub == "2C_extended":
                w_pts = 0.70
            t_pts = 1.0 if (s2_act and c > s50) else (0.75 if s1_brk else (0.15 if s2_ex else (0.55 if c > s150 else 0.2)))
            e_pts = {"early_impulse": 0.85, "mid_impulse": 1.0, "late_exhaustion": 0.45, "corrective_down": 0.10}.get(e_reg, 0.5)
            if np.isfinite(m_score):
                m_pts = (np.clip(m_score, -100.0, 100.0) + 100.0) / 200.0
                f_score = round(100.0 * (0.35 * w_pts + 0.30 * t_pts + 0.20 * e_pts + 0.15 * m_pts), 2)
            else:
                f_score = round(100.0 * (0.35 * w_pts + 0.30 * t_pts + 0.20 * e_pts) / 0.85, 2)

            # Dynamic invalidation level
            if cand in {"early_trend", "trend_continuation", "trend_exhaustion"}:
                stop_2n = c - 2.0 * n_atr if np.isfinite(n_atr) else np.nan
                cands_stop = [x for x in (lo20, stop_2n, s150) if np.isfinite(x) and x < c]
                inv_px = round(max(cands_stop), 4) if cands_stop else round(s150, 4)
            elif cand == "trend_reversal":
                cands_res = [x for x in (hi20, s50, s150) if np.isfinite(x) and x > c]
                inv_px = round(min(cands_res), 4) if cands_res else round(s150, 4)
            else:
                inv_px = round(lo20, 4) if np.isfinite(lo20) else round(s150, 4)

        raw_phases.append(cand)
        if cand == "unknown":
            cur_phase = "unknown"
            pending_phase = None
            pending_cnt = 0
            cur_streak = 1
        elif cand == cur_phase:
            pending_phase = None
            pending_cnt = 0
            cur_streak += 1
        else:
            if cand == pending_phase:
                pending_cnt += 1
            else:
                pending_phase = cand
                pending_cnt = 1
            req = int(PHASE_DEFINITIONS[cand]["confirm_sessions"])
            if pending_cnt >= req:
                cur_phase = cand
                cur_streak = pending_cnt
                pending_phase = None
                pending_cnt = 0
            else:
                cur_streak += 1

        if cur_phase in {"early_trend", "trend_continuation"}:
            recent_uptrend = 20
        elif recent_uptrend > 0:
            recent_uptrend -= 1

        confirmed_phases.append(cur_phase)
        streaks.append(cur_streak)
        ex_counts.append(ex_cnt)
        ex_reasons_list.append(",".join(ex_tags))
        fusion_scores.append(f_score)
        inval_prices.append(inv_px)

    return pd.DataFrame({
        "phase": confirmed_phases,
        "raw_phase": raw_phases,
        "confirmation_streak": streaks,
        "exhaustion_flags_count": ex_counts,
        "exhaustion_reasons": ex_reasons_list,
        "trend_fusion_score": fusion_scores,
        "invalidation_price": inval_prices,
    }, index=idx)
