"""Unit, PIT, Anti-Leakage, Backtest/OOS, Chart, and Safety Tests for SQRC V3.0 M01 (G02)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from apps.sqrc_quant_bot.charting import validate_chart_png
from quant_lab.m01_market_regime import (
    M01MarketRegimeEngine,
    STATE_DEFINITIONS,
    build_pit_membership_matrix,
    classify_market_states,
    compute_pit_breadth,
    compute_risk_warnings,
    compute_sector_rotation,
    evaluate_warning_signals,
    load_macro_and_cross_market_panel,
    render_m01_overview_png,
    resolve_murphy_intermarket,
    rolling_oos_validation,
    run_historical_backtest,
)
from quant_lab.sp500_members import parse_snapshots

ROOT = Path(__file__).resolve().parents[1]


def _synthetic_pit_panel(n_days: int = 320, n_stocks: int = 20, seed: int = 7):
    dates = pd.bdate_range("2023-01-03", periods=n_days)
    rng = np.random.default_rng(seed)
    cols = [f"S{i:02d}" for i in range(n_stocks)]
    rets = rng.normal(0.0005, 0.012, size=(n_days, n_stocks))
    # Inject a 30-day crash in the middle, followed by recovery
    rets[140:165, :] -= 0.012
    rets[170:210, :] += 0.008
    close = pd.DataFrame(100.0 * np.exp(np.cumsum(rets, axis=0)), index=dates, columns=cols)
    high = close * 1.01
    low = close * 0.99
    # PIT membership changes midway: S18, S19 replace S00, S01 on day 120 (no lookahead!)
    snap_csv = (
        "date,tickers\n"
        f"{dates[0].date().isoformat()},{','.join(cols[:18])}\n"
        f"{dates[120].date().isoformat()},{','.join(cols[2:])}\n"
    )
    snaps = parse_snapshots(snap_csv)
    members = build_pit_membership_matrix(dates, snaps, universe_columns=cols)
    spy = pd.Series(400.0 * np.exp(np.cumsum(rets.mean(axis=1))), index=dates, name="SPY")
    rsp = pd.Series(150.0 * np.exp(np.cumsum(rets.mean(axis=1) - 0.0001)), index=dates, name="RSP")
    return dates, close, high, low, members, spy, rsp


def test_pit_membership_has_zero_survivorship_or_lookahead():
    dates, close, high, low, members, spy, rsp = _synthetic_pit_panel()
    # Before day 120, newly added S18/S19 must be False and delisted S00/S01 must be True
    assert bool(members.loc[dates[119], "S00"]) is True
    assert bool(members.loc[dates[119], "S18"]) is False
    # From day 120 onward, S18/S19 enter and S00/S01 exit
    assert bool(members.loc[dates[120], "S00"]) is False
    assert bool(members.loc[dates[120], "S18"]) is True

    breadth = compute_pit_breadth(close, members, high=high, low=low, spy_close=spy, rsp_close=rsp, min_coverage=0.80)
    required = {
        "above_20d", "above_50d", "above_200d",
        "new_high_52w_count", "new_low_52w_count", "new_high_52w_pct", "new_low_52w_pct",
        "ad_ratio", "ad_line", "mcclellan_oscillator",
        "rsp_spy_ratio", "rsp_spy_rel_20d", "rsp_spy_rel_63d",
        "index_breadth_divergence_63d", "breadth_score", "coverage",
    }
    assert required <= set(breadth.columns)
    assert breadth["coverage"].iloc[-1] == pytest.approx(1.0)
    assert breadth["above_200d"].dropna().between(0.0, 1.0).all()
    assert breadth["breadth_score"].dropna().between(0.0, 100.0).all()

    # Low coverage (< min_coverage) must yield NaN, never silent 0
    sparse = close.copy()
    sparse.iloc[-5:, :10] = np.nan
    b_sparse = compute_pit_breadth(sparse, members, min_coverage=0.80)
    assert b_sparse["above_20d"].iloc[-1:].isna().all()
    assert b_sparse["mcclellan_oscillator"].iloc[-1:].isna().all()


def test_six_states_and_unknown_never_force_classification():
    assert set(STATE_DEFINITIONS.keys()) == {
        "strong_bull", "weak_bull", "top_risk", "bear", "bottom_building", "recovery_confirmed", "unknown"
    }
    for sid, meta in STATE_DEFINITIONS.items():
        assert meta["math_definition"] and meta["trigger"] and meta["invalidation"] and meta["confirm_sessions"] >= 1

    # Missing VIX/SPY -> MUST output `unknown`, never forced bull/bear
    dates = pd.bdate_range("2024-01-02", periods=30)
    empty_macro = pd.DataFrame({"SPY": np.nan, "VIX": np.nan}, index=dates)
    st = classify_market_states(empty_macro)
    assert (st["state"] == "unknown").all()

    # Construct clear strong bull -> bear -> bottom_building transitions
    n = 300
    idx = pd.bdate_range("2023-01-03", periods=n)
    spy_vals = np.concatenate([
        np.linspace(400.0, 520.0, 220),   # strong uptrend
        np.linspace(515.0, 410.0, 50),    # sharp bear drop below SMA200
        np.linspace(410.0, 430.0, 30),    # stabilization / bottom building
    ])
    vix_vals = np.concatenate([np.full(220, 14.0), np.full(50, 32.0), np.full(30, 20.0)])
    vix3m_vals = np.concatenate([np.full(220, 17.5), np.full(50, 28.0), np.full(30, 23.0)])
    macro = pd.DataFrame({
        "SPY": spy_vals,
        "spy_sma50": pd.Series(spy_vals, index=idx).rolling(50, min_periods=40).mean(),
        "spy_sma200": pd.Series(spy_vals, index=idx).rolling(200, min_periods=150).mean(),
        "VIX": vix_vals,
        "VIX3M": vix3m_vals,
        "vix_term_ratio": vix_vals / vix3m_vals,
        "credit_widening": [False] * 220 + [True] * 50 + [False] * 30,
    }, index=idx)
    breadth = pd.DataFrame({
        "coverage": np.ones(n),
        "above_200d": np.concatenate([np.full(220, 0.72), np.full(50, 0.20), np.full(30, 0.30)]),
        "above_50d": np.concatenate([np.full(220, 0.75), np.full(50, 0.12), np.full(30, 0.45)]),
        "above_20d": np.concatenate([np.full(220, 0.70), np.full(50, 0.10), np.full(30, 0.55)]),
        "ad_line": np.cumsum(np.concatenate([np.full(220, 10.0), np.full(50, -30.0), np.full(30, 15.0)])),
        "mcclellan_oscillator": np.concatenate([np.full(220, 0.03), np.full(50, -0.06), np.full(30, 0.04)]),
        "new_low_52w_pct": np.concatenate([np.full(220, 0.01), np.full(50, 0.12), np.full(30, 0.02)]),
        "index_breadth_divergence_63d": np.zeros(n, dtype=bool),
    }, index=idx)

    warns = compute_risk_warnings(macro, breadth)
    assert set(warns.columns) == {
        "W1_index_up_breadth_down", "W2_new_high_narrow_participation",
        "W3_tech_smallcap_divergence", "W4_vix_bond_vol_stress",
        "W5_expanding_new_lows", "W6_breadth_repair_from_extreme",
    }
    states = classify_market_states(macro, breadth, warns)
    assert states["state"].iloc[215] == "strong_bull"
    assert states["state"].iloc[265] == "bear"
    assert "bottom_building" in set(states["state"].iloc[270:])

    # Strict causality / anti-lookahead check: truncating at day 230 gives identical states up to 230
    states_prefix = classify_market_states(macro.iloc[:231], breadth.iloc[:231], warns.iloc[:231])
    assert list(states_prefix["state"]) == list(states["state"].iloc[:231])


def test_real_repo_m01_engine_backtest_oos_and_png_chart(tmp_path: Path):
    """End-to-end verification on real repository data (zero weight edits, valid PNG, honest MOVE)."""
    if not (ROOT / "data" / "kline" / "SPY.csv").is_file():
        pytest.skip("real SPY.csv unavailable in checkout")

    # Verify SQM production weights remain strictly frozen
    weights_before = json.loads((ROOT / "data" / "simons" / "weights.json").read_text(encoding="utf-8"))
    assert weights_before == {"价值因子": 1.0}

    engine = M01MarketRegimeEngine(root=ROOT)
    report, macro_panel, breadth_df, states_df = engine.evaluate()

    assert report.as_of is not None
    assert report.current_state in STATE_DEFINITIONS
    assert report.status == "observation"
    assert report.vote_weight == 0.0
    assert report.is_calibrated_probability is False
    assert report.provenance["move_status"] == "missing"  # honest disclosure when MOVE not in repo
    assert len(report.sector_rotation_ranking) >= 10
    assert report.intermarket_adapter["adapter_mode"].startswith(("reused_g01:", "fallback_until_g01_merged"))

    # V3 AnalysisResult adapter contract
    v3_res = report.to_v3_analysis_result()
    assert v3_res["domain"] == "market_regime"
    assert v3_res["vote_weight"] == 0.0
    assert v3_res["probability"] is None and v3_res["probability_calibrated"] is False

    # Markdown report rendering
    md = report.render_markdown_report()
    assert "不得表述为真实概率" in md and "vote_weight=0" in md and "行业板块轮动排名" in md

    # Historical backtest covers 2020/2022/2023+ and honestly discloses 2008 coverage when equity starts 2016
    bt = run_historical_backtest(macro_panel, breadth_df)
    assert set(bt["periods"].keys()) == {"2008_gfc", "2020_covid", "2022_bear", "2023_plus"}
    assert bt["periods"]["2020_covid"]["coverage_status"] == "full_equity_and_macro"
    assert bt["periods"]["2022_bear"]["coverage_status"] == "full_equity_and_macro"
    assert bt["periods"]["2023_plus"]["coverage_status"] == "full_equity_and_macro"
    assert "warnings_eval" in bt

    # Strict rolling OOS validation
    oos = rolling_oos_validation(macro_panel, breadth_df, min_train_sessions=252, oos_step_sessions=126)
    assert oos["status"] == "completed_rolling_oos"
    assert oos["total_folds"] >= 10
    assert oos["pre_seal_summary"]["sessions"] > 0

    # Multi-panel PNG visualization passes strict PNG header & dimension check
    chart_path, ok, msg = render_m01_overview_png(
        macro_panel, states_df, tmp_path / "m01_overview.png",
        breadth_df=breadth_df, sector_rotation={"rows": report.sector_rotation_ranking, "as_of": report.as_of},
    )
    assert ok, msg
    assert validate_chart_png(chart_path)[0]

    # Production SQM weights unchanged
    assert json.loads((ROOT / "data" / "simons" / "weights.json").read_text(encoding="utf-8")) == weights_before
