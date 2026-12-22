"""Unit, PIT, Vintage, Anti-Leakage, Staleness, Non-Overlapping, Baseline, Chart, and Safety Tests for SQRC V3.0 M01 (G02)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from apps.sqrc_quant_bot.charting import validate_chart_png
from quant_lab.m01_market_regime import (
    MACRO_SERIES_METADATA,
    M01_PREREGISTRATION_LEDGER,
    M01MarketRegimeEngine,
    STATE_DEFINITIONS,
    WARNING_CONFIRMATION_DELAY,
    align_bounded_causal_series,
    align_vintage_series,
    build_pit_membership_matrix,
    classify_market_states,
    compare_m01_vs_simple_trend_baseline,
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
    rets[140:165, :] -= 0.012
    rets[170:210, :] += 0.008
    close = pd.DataFrame(100.0 * np.exp(np.cumsum(rets, axis=0)), index=dates, columns=cols)
    high = close * 1.01
    low = close * 0.99
    # Properly RFC-4180 quoted CSV matching sp500_members.parse_snapshots contract!
    snap_csv = (
        "date,tickers\n"
        f'{dates[0].date().isoformat()},"{",".join(cols[:18])}"\n'
        f'{dates[120].date().isoformat()},"{",".join(cols[2:])}"\n'
    )
    snaps = parse_snapshots(snap_csv)
    members = build_pit_membership_matrix(dates, snaps, universe_columns=cols)
    spy = pd.Series(400.0 * np.exp(np.cumsum(rets.mean(axis=1))), index=dates, name="SPY")
    rsp = pd.Series(150.0 * np.exp(np.cumsum(rets.mean(axis=1) - 0.0001)), index=dates, name="RSP")
    return dates, close, high, low, members, spy, rsp


def test_pit_membership_has_zero_survivorship_or_lookahead():
    dates, close, high, low, members, spy, rsp = _synthetic_pit_panel()
    assert bool(members.loc[dates[119], "S00"]) is True
    assert bool(members.loc[dates[119], "S18"]) is False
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

    sparse = close.copy()
    sparse.iloc[-5:, :10] = np.nan
    b_sparse = compute_pit_breadth(sparse, members, min_coverage=0.80)
    assert b_sparse["above_20d"].iloc[-1:].isna().all()
    assert b_sparse["mcclellan_oscillator"].iloc[-1:].isna().all()


def test_macro_vintage_pit_revisions_prevent_future_leakage():
    """Fix #1: True (obs_date, release_date, value) vintage alignment never leaks future revisions."""
    idx = pd.DatetimeIndex(["2024-01-10", "2024-01-11", "2024-01-12", "2024-01-18", "2024-01-25"])
    # Observation for 2024-01-10 is initially released 2024-01-11 as 7_000_000 (millions),
    # then revised on 2024-01-18 to 7_250_000 (millions).
    vintage_df = pd.DataFrame([
        {"obs_date": "2024-01-10", "release_date": "2024-01-11", "value": 7_000_000.0},
        {"obs_date": "2024-01-10", "release_date": "2024-01-18", "value": 7_250_000.0},
    ])
    vals, stale = align_vintage_series(vintage_df, idx, max_staleness_days=14, multiplier=0.001)
    assert pd.isna(vals.loc["2024-01-10"]) and bool(stale.loc["2024-01-10"]) is True  # not released yet!
    assert vals.loc["2024-01-11"] == pytest.approx(7000.0)  # initial release ONLY
    assert vals.loc["2024-01-12"] == pytest.approx(7000.0)  # still initial release (no future revision leak!)
    assert vals.loc["2024-01-18"] == pytest.approx(7250.0)  # revision visible on release_date
    # 2024-01-25 is 15 days after obs_date 2024-01-10 (> max_staleness_days=14) -> MUST expire to NaN!
    assert pd.isna(vals.loc["2024-01-25"]) and bool(stale.loc["2024-01-25"]) is True


def test_macro_fixed_units_no_median_inference_no_rrp_zero_fill_and_staleness_masking(tmp_path: Path):
    """Fixes #2, #3, #4: Fixed unit multipliers (never median), missing RRP -> NaN NetLiq, expired macro -> NaN."""
    assert MACRO_SERIES_METADATA["WALCL"]["to_canonical_multiplier"] == pytest.approx(0.001)
    assert MACRO_SERIES_METADATA["TGA"]["to_canonical_multiplier"] == pytest.approx(0.001)
    assert MACRO_SERIES_METADATA["RRP"]["to_canonical_multiplier"] == pytest.approx(1.0)

    idx = pd.bdate_range("2024-01-02", periods=40)
    spy = pd.Series(np.linspace(470.0, 500.0, len(idx)), index=idx, name="SPY")
    tlt = pd.Series(np.linspace(95.0, 96.0, len(idx)), index=idx, name="TLT")
    vol_df = pd.DataFrame({"VIX": 16.0, "VIX3M": 19.0}, index=idx)

    # Deliberately give small WALCL/TGA in millions (e.g., 5000M = 5B) where a median heuristic would break!
    # Also stop FRED updates after day 10 so days 25..39 MUST expire (>5d/7d/14d staleness caps),
    # and make RRP missing on days 5..9 so Net Liquidity MUST be NaN (never zero-filled!).
    fred_idx = idx[:10]
    fred_df = pd.DataFrame({
        "美联储资产_周三_次日发布": np.full(10, 5_000.0),   # 5,000 millions = 5.0 billions via fixed 0.001
        "TGA_周三_次日发布": np.full(10, 1_000.0),          # 1,000 millions = 1.0 billions via fixed 0.001
        "逆回购": [0.5, 0.5, 0.5, 0.5, 0.5, np.nan, np.nan, np.nan, np.nan, np.nan],
        "高收益债利差": np.full(10, 3.5),
        "10年美债": np.full(10, 4.1),
        "2年美债": np.full(10, 4.3),
        "10Y减2Y利差": np.full(10, -0.2),
    }, index=fred_idx)

    panel, meta = load_macro_and_cross_market_panel(
        tmp_path, etf_closes={"SPY": spy, "TLT": tlt}, fred_df=fred_df, vol_df=vol_df,
    )
    # Fixed unit conversion (5000M -> 5.0B, 1000M -> 1.0B, RRP=0.5B -> NetLiq=3.5B)
    assert panel["WALCL"].iloc[3] == pytest.approx(5.0)
    assert panel["TGA"].iloc[3] == pytest.approx(1.0)
    assert panel["net_liquidity_b"].iloc[3] == pytest.approx(3.5)

    # Fix #3: Once RRP expires (>7d after last non-NaN at idx[4]), net_liquidity_b MUST be NaN (never RRP=0!)
    assert pd.isna(panel["RRP"].iloc[15])
    assert pd.isna(panel["net_liquidity_b"].iloc[15])

    # Fix #4: By final session (30+ bdays after last FRED row), expired daily/weekly FRED series MUST be NaN
    assert pd.isna(panel["HY_SPREAD"].iloc[-1])
    assert pd.isna(panel["DGS10"].iloc[-1])
    assert pd.isna(panel["WALCL"].iloc[-1])
    assert bool(panel["credit_widening"].iloc[-1]) is False
    assert meta["staleness_audit"]["HY_SPREAD"]["latest_expired_or_missing"] is True
    assert meta["vintage_verified_all"] is False  # honest disclosure when no ALFRED vintage supplied


def test_non_overlapping_warning_evaluation_and_confirmation_delays():
    """Fixes #5 & #6: Strict non-overlapping event spacing >= horizon_days, baseline hit rate, lift, and delay."""
    assert set(WARNING_CONFIRMATION_DELAY.keys()) == {
        "W1_index_up_breadth_down", "W2_new_high_narrow_participation",
        "W3_tech_smallcap_divergence", "W4_vix_bond_vol_stress",
        "W5_expanding_new_lows", "W6_breadth_repair_from_extreme",
    }
    idx = pd.bdate_range("2023-01-03", periods=140)
    spy = pd.Series(400.0 * np.exp(np.linspace(0, 0.1, 140)), index=idx)
    # Fire W1 continuously on every single day [20..80] (61 raw days)
    w_df = pd.DataFrame({col: False for col in WARNING_CONFIRMATION_DELAY}, index=idx)
    w_df.iloc[20:81, w_df.columns.get_loc("W1_index_up_breadth_down")] = True

    ev = evaluate_warning_signals(spy, w_df, horizon_days=20, cooldown_days=10)
    w1 = ev["W1_index_up_breadth_down"]
    # Over 61 consecutive days with horizon=20, strict non-overlapping count is 4 (20, 40, 60, 80)
    assert w1["min_spacing_days"] == 20
    assert w1["non_overlap_events"] == 4
    assert w1["confirmation_delay_days"] == WARNING_CONFIRMATION_DELAY["W1_index_up_breadth_down"]
    assert "baseline_hit_rate" in w1 and "lift_over_baseline" in w1 and "net_effective_lead_days" in w1


def test_six_states_and_unknown_never_force_classification():
    assert set(STATE_DEFINITIONS.keys()) == {
        "strong_bull", "weak_bull", "top_risk", "bear", "bottom_building", "recovery_confirmed", "unknown"
    }
    for sid, meta in STATE_DEFINITIONS.items():
        assert meta["math_definition"] and meta["trigger"] and meta["invalidation"] and meta["confirm_sessions"] >= 1

    dates = pd.bdate_range("2024-01-02", periods=30)
    empty_macro = pd.DataFrame({"SPY": np.nan, "VIX": np.nan}, index=dates)
    st = classify_market_states(empty_macro)
    assert (st["state"] == "unknown").all()

    n = 300
    idx = pd.bdate_range("2023-01-03", periods=n)
    spy_vals = np.concatenate([
        np.linspace(400.0, 520.0, 220),
        np.linspace(515.0, 410.0, 50),
        np.linspace(410.0, 430.0, 30),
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
    states = classify_market_states(macro, breadth, warns)
    assert states["state"].iloc[215] == "strong_bull"
    assert states["state"].iloc[265] == "bear"
    assert "bottom_building" in set(states["state"].iloc[270:])

    # Causal prefix check
    states_prefix = classify_market_states(macro.iloc[:231], breadth.iloc[:231], warns.iloc[:231])
    assert list(states_prefix["state"]) == list(states["state"].iloc[:231])

    # Fix #8: Simple SPY > SMA200 trend baseline comparison
    cmp_res = compare_m01_vs_simple_trend_baseline(macro, states, cost_bps=10.0)
    assert cmp_res["status"] == "completed"
    assert {"m01_regime_filter", "simple_sma200_baseline", "spy_buy_and_hold", "incremental_vs_sma200"} <= set(cmp_res.keys())


def test_real_repo_m01_engine_causal_prefix_backtest_oos_and_png_chart(tmp_path: Path):
    """End-to-end & Fix #9 historical PIT causal prefix consistency test on real repository data."""
    if not (ROOT / "data" / "kline" / "SPY.csv").is_file():
        pytest.skip("real SPY.csv unavailable in checkout")

    weights_before = json.loads((ROOT / "data" / "simons" / "weights.json").read_text(encoding="utf-8"))
    assert weights_before == {"价值因子": 1.0}

    engine = M01MarketRegimeEngine(root=ROOT)
    report, macro_panel, breadth_df, states_df = engine.evaluate()

    assert report.as_of is not None
    assert report.current_state in STATE_DEFINITIONS
    assert report.status == "observation"
    assert report.vote_weight == 0.0
    assert report.is_calibrated_probability is False
    assert report.provenance["move_status"] == "missing"
    assert report.provenance["vintage_verified_all"] is False
    assert report.provenance["vintage_degraded"] is True
    assert set(report.provenance["degraded_revisable_series"]) >= {"WALCL", "TGA", "USD_INDEX"}
    assert report.provenance["vintage_degradation_action"] == "revisable_liquidity_excluded_from_macro_risk_score"
    assert "SPY_OPEN" in macro_panel.columns and macro_panel["SPY_OPEN"].notna().sum() >= 2000
    assert "staleness_audit" in report.provenance
    assert report.provenance["preregistration"]["consumed_oos_windows"] == M01_PREREGISTRATION_LEDGER["consumed_oos_windows"]
    assert len(report.sector_rotation_ranking) >= 10

    # Fix #9: Real-repo historical causal prefix consistency across COVID bottom, 2022 bear, and 2024 end!
    full_warns = compute_risk_warnings(macro_panel, breadth_df)
    for cutoff in ("2020-03-23", "2022-06-16", "2024-12-31"):
        ts = pd.Timestamp(cutoff)
        if ts not in macro_panel.index:
            continue
        pref_macro = macro_panel.loc[:ts]
        pref_warns = compute_risk_warnings(pref_macro, None)
        pref_states = classify_market_states(pref_macro, None, pref_warns)
        # Bit-for-bit identical warnings & states on truncated history vs full history!
        assert list(pref_states["state"]) == list(states_df.loc[:ts, "state"])
        for wcol in full_warns.columns:
            assert list(pref_warns[wcol]) == list(full_warns.loc[:ts, wcol])

    v3_res = report.to_v3_analysis_result()
    assert v3_res["domain"] == "market_regime"
    assert v3_res["vote_weight"] == 0.0
    assert v3_res["probability"] is None and v3_res["probability_calibrated"] is False

    md = report.render_markdown_report()
    assert "不得表述为真实概率" in md and "vote_weight=0" in md and "Vintage" in md

    # Default research backtest STRICTLY truncates < SEAL_START & executes on real next-day Open!
    bt = run_historical_backtest(macro_panel, breadth_df)
    assert bt["sealed_included"] is False
    assert bt["date_range"][1] < "2025-07-01"
    assert set(bt["periods"].keys()) == {"2008_gfc", "2020_covid", "2022_bear", "2023_plus"}
    assert "baseline_comparison" in bt and bt["baseline_comparison"]["status"] == "completed"
    assert bt["baseline_comparison"]["execution_model"] == "next_trading_day_open_to_open"
    assert bt["baseline_comparison"]["sealed_included"] is False
    assert "preregistration" in bt

    # Default rolling OOS STRICTLY redacts sealed segment & produces ZERO folds touching >= 2025-07-01!
    oos = rolling_oos_validation(macro_panel, breadth_df, min_train_sessions=252, oos_step_sessions=126)
    assert oos["status"] == "completed_rolling_oos"
    assert oos["sealed_included"] is False
    assert oos["sealed_summary"]["metrics_redacted"] is True
    assert all(not f["touches_seal"] and f["oos_end"] < "2025-07-01" for f in oos["folds"])
    assert oos["total_folds"] >= 10
    assert oos["pre_seal_summary"]["sessions"] > 0
    assert oos["pre_seal_summary"]["baseline_comparison_vs_sma200"]["execution_model"] == "next_trading_day_open_to_open"

    chart_path, ok, msg = render_m01_overview_png(
        macro_panel, states_df, tmp_path / "m01_overview.png",
        breadth_df=breadth_df, sector_rotation={"rows": report.sector_rotation_ranking, "as_of": report.as_of},
    )
    assert ok, msg
    assert validate_chart_png(chart_path)[0]

    assert json.loads((ROOT / "data" / "simons" / "weights.json").read_text(encoding="utf-8")) == weights_before
