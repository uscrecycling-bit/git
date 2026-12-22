"""M02 Independent Multi-Asset Validation, Next-Day Open Execution, and Sealed-Period Redaction.

Scientific discipline:
- Default research runs (`allow_sealed=False`) STRICTLY truncate `< SEAL_START` (`2025-07-01`) and
  NEVER output sealed-period metrics (`sealed_summary.metrics_redacted=True`).
- Does NOT reuse M01's consumed SPY single-series validation ledger: evaluates M02 on an
  independent 12-asset non-SPY multi-asset/equity panel (`M02_INDEPENDENT_UNIVERSE`) split into
  `dev_reference` (`2016-01-04..2021-12-31`, fixed pre-registered classical rules) and
  `independent_oos` (`2022-01-03..2025-06-30`, completely unconsumed before M02).
- Strictly executable next-trading-day Open-to-Open pricing (`Open[t] -> Open[t+1]`) with 10 bps
  one-way transaction cost, compared fairly against Simple `Close > SMA200`, Pure Weinstein
  (`Close > SMA150 & slope150 > 0`), Pure Turtle S2, and Equal-Weight Buy-and-Hold.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from quant_lab.mre.timeseries import newey_west_t
from quant_lab.research_protocol import SEAL_START, p_from_t

from .components import (
    compute_elliott_signals,
    compute_murphy_intermarket,
    compute_turtle_signals,
    compute_weinstein_stage,
)
from .phases import PHASE_DEFINITIONS, classify_trend_phases

# 12 liquid non-SPY assets (explicitly excluding M01's consumed SPY evaluation series!)
M02_INDEPENDENT_UNIVERSE: tuple[str, ...] = (
    "QQQ", "IWM", "GLD", "TLT",
    "AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "GOOGL", "META", "AMD",
)

M02_DEV_END = pd.Timestamp("2021-12-31")
M02_OOS_START = pd.Timestamp("2022-01-03")

M02_PHASE_EXPOSURE: dict[str, float] = {
    "early_trend": 1.0,
    "trend_continuation": 1.0,
    "trend_exhaustion": 0.50,
    "range_consolidation": 0.25,
    "trend_reversal": 0.0,
    "unknown": 0.0,
}

M02_PREREGISTRATION_LEDGER: dict[str, Any] = {
    "model_id": "sqrc.v3.m02_trend_engine",
    "version": "m02_v1_preregistered",
    "excluded_m01_consumed_benchmark": "SPY (2017-01-03..2026-12-21 consumed by M01 PR #169)",
    "independent_universe": list(M02_INDEPENDENT_UNIVERSE),
    "dev_reference_window": {"start": "2016-01-04", "end": "2021-12-31", "note": "固定经典规则对照段，无网格调参"},
    "independent_oos_window": {
        "start": "2022-01-03",
        "end": "2025-06-30",
        "status": "consumed_by_m02_v1_independent_eval",
        "rule": "M02 V1 独立评估完成后登记为已消费样本；未来 M02 V2 若改动规则不得复用该区间作为独立样本外验证",
    },
    "reserved_sealed_window": {
        "start": SEAL_START.date().isoformat(),
        "status": "sealed_blocked_in_default_research",
        "rule": "默认研究流程（allow_sealed=False）强制截断 < 2025-07-01 且零封存段指标输出",
    },
}


def summarize_phase_forward_non_overlap(
    close: pd.Series,
    phases: pd.Series,
    *,
    horizon: int = 20,
) -> dict[str, dict[str, Any]]:
    """Per-phase forward return statistics with STRICT non-overlapping spacing (`>= horizon`)."""
    px = pd.to_numeric(close, errors="coerce").reindex(phases.index)
    fwd = px.shift(-horizon) / px - 1.0
    n = len(phases)
    out: dict[str, dict[str, Any]] = {}
    for pid, meta in PHASE_DEFINITIONS.items():
        pos_list = [i for i, v in enumerate(phases.tolist()) if v == pid]
        if not pos_list:
            continue
        rets: list[float] = []
        last_p = -horizon - 1
        for p in pos_list:
            if p - last_p >= horizon and p + horizon < n:
                r = fwd.iloc[p]
                if pd.notna(r) and math.isfinite(float(r)):
                    rets.append(float(r))
                    last_p = p
        s = pd.Series(rets, dtype=float)
        t_val = float(newey_west_t(s)) if len(s) >= 3 else float("nan")
        p_val = p_from_t(t_val) if math.isfinite(t_val) else float("nan")
        out[pid] = {
            "phase_zh": meta["zh"],
            "raw_days": len(pos_list),
            "share": round(len(pos_list) / max(n, 1), 4),
            "n_non_overlap": int(len(s)),
            "mean_fwd_return_non_overlap": round(float(s.mean()), 4) if len(s) else None,
            "positive_rate_non_overlap": round(float((s > 0).mean()), 4) if len(s) else None,
            "nw_t_non_overlap": round(t_val, 3) if math.isfinite(t_val) else None,
            "p_value_non_overlap": round(p_val, 5) if math.isfinite(p_val) else None,
        }
    return out


def _eval_open_to_open_strategy(
    open_s: pd.Series,
    weights: pd.Series,
    *,
    cost_bps: float = 10.0,
) -> pd.Series:
    """Strictly executable next-trading-day Open-to-Open net return stream.

    Signal `w[t-1]` decided after close `t-1` executes at `Open[t]` and earns `Open[t+1] / Open[t] - 1`.
    """
    o = pd.to_numeric(open_s, errors="coerce")
    w_exec = pd.to_numeric(weights, errors="coerce").reindex(o.index).shift(1).fillna(0.0)
    to = w_exec.diff().abs().fillna(0.0)
    exec_ret = o.shift(-1) / o - 1.0
    net = (w_exec * exec_ret - to * (float(cost_bps) / 10_000.0)).iloc[1:-1].dropna()
    return net


def _portfolio_stats(net_ret: pd.Series, turnover_daily: pd.Series | None = None) -> dict[str, Any]:
    s = net_ret.dropna()
    n = len(s)
    if n < 5:
        return {"sessions": n, "annualized_return": None, "annualized_vol": None, "sharpe": None, "max_drawdown": None, "annualized_turnover": None}
    eq = (1.0 + s).cumprod()
    ann_ret = float(eq.iloc[-1] ** (252.0 / n) - 1.0)
    sd = float(s.std(ddof=1))
    ann_vol = sd * math.sqrt(252.0)
    sharpe = (float(s.mean()) / sd * math.sqrt(252.0)) if sd > 0 else float("nan")
    mdd = float((eq / eq.cummax() - 1.0).min())
    ann_to = float(turnover_daily.reindex(s.index).fillna(0.0).sum() * (252.0 / n)) if turnover_daily is not None else None
    return {
        "sessions": int(n),
        "annualized_return": round(ann_ret, 4),
        "annualized_vol": round(ann_vol, 4),
        "sharpe": round(sharpe, 3) if math.isfinite(sharpe) else None,
        "max_drawdown": round(mdd, 4),
        "annualized_turnover": round(ann_to, 2) if ann_to is not None else None,
    }


def evaluate_single_asset_m02_vs_baselines(
    ohlcv: pd.DataFrame,
    *,
    spy_close: pd.Series | None = None,
    murphy_df: pd.DataFrame | None = None,
    cost_bps: float = 10.0,
    allow_sealed: bool = False,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, Any]:
    """Run causal M02 vs SMA200, Pure Weinstein, Pure Turtle S2, and Buy-and-Hold on next-day Open."""
    df = ohlcv.sort_index()
    if not allow_sealed:
        df = df.loc[df.index < SEAL_START]
    if len(df) < 220:
        return {"status": "insufficient_history"}

    w_df = compute_weinstein_stage(df, spy_close=spy_close)
    e_df = compute_elliott_signals(df)
    t_df, _ = compute_turtle_signals(df)
    m_df = murphy_df.reindex(df.index) if murphy_df is not None else None
    p_df = classify_trend_phases(df, w_df, e_df, t_df, m_df)

    # Evaluation window (compute indicators on full causal prefix first, then score ONLY inside window!)
    eval_mask = pd.Series(True, index=df.index)
    if start_date:
        eval_mask &= df.index >= pd.Timestamp(start_date)
    if end_date:
        eval_mask &= df.index <= pd.Timestamp(end_date)
    eval_mask &= w_df["sma200"].notna()
    if int(eval_mask.sum()) < 40:
        return {"status": "insufficient_window_history"}

    o_eval = df.loc[eval_mask, "Open"]
    c_eval = df.loc[eval_mask, "Close"]
    w_m02 = p_df.loc[eval_mask, "phase"].map(lambda s: M02_PHASE_EXPOSURE.get(str(s), 0.0)).astype(float)
    w_sma200 = (c_eval > w_df.loc[eval_mask, "sma200"]).astype(float)
    w_wein = ((c_eval > w_df.loc[eval_mask, "sma150"]) & (w_df.loc[eval_mask, "sma150_slope_20d"] > 0)).astype(float)
    w_turtle = t_df.loc[eval_mask, "turtle_s2_active"].astype(float)
    w_bh = pd.Series(1.0, index=o_eval.index, dtype=float)

    rets = {
        "m02_fusion": _eval_open_to_open_strategy(o_eval, w_m02, cost_bps=cost_bps),
        "simple_sma200": _eval_open_to_open_strategy(o_eval, w_sma200, cost_bps=cost_bps),
        "pure_weinstein": _eval_open_to_open_strategy(o_eval, w_wein, cost_bps=cost_bps),
        "pure_turtle_s2": _eval_open_to_open_strategy(o_eval, w_turtle, cost_bps=cost_bps),
        "buy_and_hold": _eval_open_to_open_strategy(o_eval, w_bh, cost_bps=0.0),
    }
    turns = {
        "m02_fusion": w_m02.shift(1).diff().abs(),
        "simple_sma200": w_sma200.shift(1).diff().abs(),
        "pure_weinstein": w_wein.shift(1).diff().abs(),
        "pure_turtle_s2": w_turtle.shift(1).diff().abs(),
        "buy_and_hold": pd.Series(0.0, index=o_eval.index),
    }
    phase_fwd = summarize_phase_forward_non_overlap(c_eval, p_df.loc[eval_mask, "phase"], horizon=20)
    return {
        "status": "completed",
        "sealed_included": bool(allow_sealed),
        "execution_model": "next_trading_day_open_to_open",
        "cost_bps": cost_bps,
        "date_range": [o_eval.index.min().date().isoformat(), o_eval.index.max().date().isoformat()],
        "returns": rets,
        "stats": {k: _portfolio_stats(v, turns[k]) for k, v in rets.items()},
        "per_phase_non_overlap": phase_fwd,
    }


def run_independent_multi_asset_validation(
    asset_frames: dict[str, pd.DataFrame],
    *,
    spy_close: pd.Series | None = None,
    tlt_close: pd.Series | None = None,
    hyg_close: pd.Series | None = None,
    gld_close: pd.Series | None = None,
    uso_close: pd.Series | None = None,
    usd_index: pd.Series | None = None,
    cost_bps: float = 10.0,
    allow_sealed: bool = False,
) -> dict[str, Any]:
    """Validate M02 on an independent non-SPY multi-asset portfolio (equal-weight across assets).

    Strictly enforces:
    - Excludes `SPY` from portfolio return aggregation (avoiding M01's consumed SPY benchmark!).
    - Default `allow_sealed=False` strictly truncates `< SEAL_START` and redacts sealed outputs.
    - Reports both `dev_reference` (`<= 2021-12-31`) and `independent_oos` (`2022-01-03..2025-06-30`).
    """
    filtered_assets = {
        sym.upper(): df for sym, df in asset_frames.items()
        if sym.upper() != "SPY" and df is not None and len(df) >= 220
    }
    if not filtered_assets:
        return {"status": "no_independent_assets", "sealed_included": bool(allow_sealed)}

    # Build shared causal Murphy intermarket panel over union index (truncated < SEAL_START if allow_sealed=False)
    all_idx = sorted({ts for df in filtered_assets.values() for ts in df.index})
    union_idx = pd.DatetimeIndex(all_idx)
    if not allow_sealed:
        union_idx = union_idx[union_idx < SEAL_START]
    murphy_df = compute_murphy_intermarket(
        union_idx,
        spy_close=spy_close.loc[spy_close.index < SEAL_START] if (spy_close is not None and not allow_sealed) else spy_close,
        tlt_close=tlt_close.loc[tlt_close.index < SEAL_START] if (tlt_close is not None and not allow_sealed) else tlt_close,
        hyg_close=hyg_close.loc[hyg_close.index < SEAL_START] if (hyg_close is not None and not allow_sealed) else hyg_close,
        gld_close=gld_close.loc[gld_close.index < SEAL_START] if (gld_close is not None and not allow_sealed) else gld_close,
        uso_close=uso_close.loc[uso_close.index < SEAL_START] if (uso_close is not None and not allow_sealed) else uso_close,
        usd_index=usd_index.loc[usd_index.index < SEAL_START] if (usd_index is not None and not allow_sealed) else usd_index,
    )

    def _run_split(start_s: str, end_s: str) -> dict[str, Any]:
        strat_cols: dict[str, dict[str, pd.Series]] = {
            k: {} for k in ("m02_fusion", "simple_sma200", "pure_weinstein", "pure_turtle_s2", "buy_and_hold")
        }
        per_asset: dict[str, Any] = {}
        for sym, df in sorted(filtered_assets.items()):
            res = evaluate_single_asset_m02_vs_baselines(
                df, spy_close=spy_close, murphy_df=murphy_df, cost_bps=cost_bps,
                allow_sealed=allow_sealed, start_date=start_s, end_date=end_s,
            )
            if res.get("status") != "completed":
                continue
            per_asset[sym] = res["stats"]
            for k in strat_cols:
                strat_cols[k][sym] = res["returns"][k]

        if not per_asset:
            return {"status": "insufficient_history", "assets_evaluated": 0}

        port_rets = {k: pd.DataFrame(v).mean(axis=1).dropna() for k, v in strat_cols.items()}
        port_stats = {k: _portfolio_stats(r) for k, r in port_rets.items()}

        incremental: dict[str, Any] = {}
        for base_k in ("simple_sma200", "pure_weinstein", "pure_turtle_s2", "buy_and_hold"):
            common = port_rets["m02_fusion"].index.intersection(port_rets[base_k].index)
            diff = port_rets["m02_fusion"].reindex(common) - port_rets[base_k].reindex(common)
            tv = float(newey_west_t(diff)) if len(diff) >= 10 else float("nan")
            pv = p_from_t(tv) if math.isfinite(tv) else float("nan")
            incremental[f"m02_minus_{base_k}"] = {
                "ann_excess_return": round(float(diff.mean()) * 252.0, 4) if len(diff) else None,
                "sharpe_delta": (
                    round(port_stats["m02_fusion"]["sharpe"] - port_stats[base_k]["sharpe"], 3)
                    if (port_stats["m02_fusion"]["sharpe"] is not None and port_stats[base_k]["sharpe"] is not None) else None
                ),
                "max_drawdown_delta": (
                    round(port_stats["m02_fusion"]["max_drawdown"] - port_stats[base_k]["max_drawdown"], 4)
                    if (port_stats["m02_fusion"]["max_drawdown"] is not None and port_stats[base_k]["max_drawdown"] is not None) else None
                ),
                "nw_t": round(tv, 3) if math.isfinite(tv) else None,
                "p_value": round(pv, 5) if math.isfinite(pv) else None,
            }

        return {
            "status": "completed",
            "window": [start_s, end_s],
            "assets_evaluated": len(per_asset),
            "symbols": sorted(per_asset.keys()),
            "execution_model": "next_trading_day_open_to_open",
            "cost_bps": cost_bps,
            "portfolio_stats": port_stats,
            "incremental_vs_baselines": incremental,
            "per_asset_stats": per_asset,
        }

    dev_res = _run_split("2016-01-04", "2021-12-31")
    oos_res = _run_split("2022-01-03", "2025-06-30")

    sealed_summary: dict[str, Any] = (
        {
            "status": "sealed_redacted_in_default_research",
            "sealed_cutoff": SEAL_START.date().isoformat(),
            "metrics_redacted": True,
            "reason": "默认研究流程（allow_sealed=False）严禁输出封存段结果",
        }
        if not allow_sealed
        else _run_split(SEAL_START.date().isoformat(), "2099-12-31")
    )

    return {
        "status": "completed_independent_validation",
        "sealed_included": bool(allow_sealed),
        "sealed_cutoff": SEAL_START.date().isoformat(),
        "preregistration": M02_PREREGISTRATION_LEDGER,
        "dev_reference": dev_res,
        "independent_oos": oos_res,
        "sealed_summary": sealed_summary,
        "observation_rule": "所有新增 M02 算法维持 status=observation、vote_weight=0.0，未通过独立增量与封存段审计前严禁进入正式权重。",
    }
