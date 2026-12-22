"""Unit, Causality, Anti-Leakage, Sealed-Redaction, Next-Open Execution, Chart, and V3 Safety Tests for M02."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from apps.sqrc_quant_bot.charting import validate_chart_png
from quant_lab.m02_trend_engine import (
    M02_INDEPENDENT_UNIVERSE,
    M02_PREREGISTRATION_LEDGER,
    M02TrendEngine,
    PHASE_DEFINITIONS,
    classify_trend_phases,
    compute_elliott_signals,
    compute_murphy_intermarket,
    compute_turtle_signals,
    compute_weinstein_stage,
    evaluate_single_asset_m02_vs_baselines,
    load_ohlcv_csv,
    render_m02_trend_png,
    run_independent_multi_asset_validation,
    summarize_phase_forward_non_overlap,
)

ROOT = Path(__file__).resolve().parents[1]


def _synthetic_lifecycle_ohlcv(n_days: int = 380) -> pd.DataFrame:
    """Create a deterministic synthetic trend lifecycle: base -> early -> continuation -> blow-off exhaustion -> reversal."""
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    # 160d flat base -> 60d steady climb -> 55d steep parabolic extension -> 25d flat/fade -> 80d sharp bear reversal
    p1 = np.full(160, 100.0) + np.sin(np.linspace(0, 8 * np.pi, 160)) * 1.5
    p2 = np.linspace(101.0, 128.0, 60)
    p3 = np.linspace(129.0, 178.0, 55)
    p4 = np.linspace(177.0, 170.0, 25)
    p5 = np.linspace(168.0, 108.0, 80)
    close = np.concatenate([p1, p2, p3, p4, p5])[:n_days]
    open_px = np.concatenate([[close[0]], close[:-1] * 1.001])
    high = np.maximum(open_px, close) * 1.012
    low = np.minimum(open_px, close) * 0.988
    vol = np.full(n_days, 1_000_000.0)
    if n_days > 160:
        vol[160:min(180, n_days)] = 2_000_000.0  # breakout volume
    return pd.DataFrame({"Open": open_px, "High": high, "Low": low, "Close": close, "Volume": vol}, index=dates)


def test_m02_four_lifecycle_phases_unknown_and_strict_causality():
    assert set(PHASE_DEFINITIONS.keys()) == {
        "early_trend", "trend_continuation", "trend_exhaustion",
        "trend_reversal", "range_consolidation", "unknown",
    }
    for pid, meta in PHASE_DEFINITIONS.items():
        assert meta["math_definition"] and meta["trigger"] and meta["invalidation"] and meta["confirm_sessions"] >= 1

    # Short history (<150 bars) MUST output `unknown`, never force trend classification
    short_df = _synthetic_lifecycle_ohlcv(80)
    short_eng = M02TrendEngine(root=ROOT)
    rep_short, *_ = short_eng.evaluate("SYNTH", ohlcv=short_df)
    assert rep_short.current_phase == "unknown"
    assert rep_short.status == "observation" and rep_short.vote_weight == 0.0
    assert rep_short.is_calibrated_probability is False

    # Full synthetic lifecycle must identify early/continuation, exhaustion, and reversal phases
    df = _synthetic_lifecycle_ohlcv(380)
    w = compute_weinstein_stage(df)
    e = compute_elliott_signals(df)
    t, replay_meta = compute_turtle_signals(df)
    assert replay_meta["status"] == "ok" and replay_meta["system"] == "S2"
    p = classify_trend_phases(df, w, e, t, murphy_df=None)

    seen_phases = set(p["phase"].iloc[160:].unique())
    assert ("early_trend" in seen_phases) or ("trend_continuation" in seen_phases)
    assert "trend_reversal" in seen_phases
    assert p["trend_fusion_score"].dropna().between(0.0, 100.0).all()

    # Strict causality / anti-lookahead check: truncating at day 260 yields bit-for-bit identical phases!
    cut = 260
    df_pre = df.iloc[:cut]
    w_pre = compute_weinstein_stage(df_pre)
    e_pre = compute_elliott_signals(df_pre)
    t_pre, _ = compute_turtle_signals(df_pre)
    p_pre = classify_trend_phases(df_pre, w_pre, e_pre, t_pre, murphy_df=None)
    assert list(p_pre["phase"]) == list(p["phase"].iloc[:cut])
    assert list(p_pre["raw_phase"]) == list(p["raw_phase"].iloc[:cut])

    # Strict non-overlapping forward spacing check (disjoint blocks bound + exact contiguous 61-day test)
    fwd = summarize_phase_forward_non_overlap(df["Close"], p["phase"], horizon=20)
    for meta in fwd.values():
        assert meta["n_non_overlap"] <= min(meta["raw_days"], (len(df) // 20) + 1)
    contig_ph = pd.Series(["unknown"] * 20 + ["early_trend"] * 61 + ["unknown"] * 39, index=df.index[:120])
    fwd_contig = summarize_phase_forward_non_overlap(df["Close"].iloc[:120], contig_ph, horizon=20)
    assert fwd_contig["early_trend"]["raw_days"] == 61
    assert fwd_contig["early_trend"]["n_non_overlap"] == 4


def test_real_repo_m02_engine_independent_validation_sealed_redaction_and_png(tmp_path: Path):
    """End-to-end verification on real repo non-SPY assets: zero sealed leak, next-open execution, valid PNG, frozen SQM."""
    if not (ROOT / "data" / "kline" / "NVDA.csv").is_file():
        pytest.skip("real NVDA.csv unavailable in checkout")

    weights_before = json.loads((ROOT / "data" / "simons" / "weights.json").read_text(encoding="utf-8"))
    assert weights_before == {"价值因子": 1.0}

    engine = M02TrendEngine(root=ROOT)
    report, ohlcv, w_df, e_df, t_df, p_df = engine.evaluate("NVDA")

    assert report.as_of is not None
    assert report.current_phase in PHASE_DEFINITIONS
    assert report.status == "observation" and report.vote_weight == 0.0
    assert report.is_calibrated_probability is False
    assert report.invalidation_price is not None

    # Real-repo causal prefix consistency check on NVDA at 2022-06-16 and 2024-12-31
    for cutoff in ("2022-06-16", "2024-12-31"):
        ts = pd.Timestamp(cutoff)
        if ts not in ohlcv.index:
            continue
        sub_df = ohlcv.loc[:ts]
        _, _, _, _, _, sub_p = engine.evaluate("NVDA", ohlcv=sub_df)
        assert list(sub_p["phase"]) == list(p_df.loc[:ts, "phase"])

    # V3 AnalysisResult adapter compliance
    v3_res = report.to_v3_analysis_result()
    assert v3_res["domain"] == "trend" and v3_res["domain_zh"] == "趋势识别"
    assert v3_res["vote_weight"] == 0.0
    assert v3_res["probability"] is None and v3_res["probability_calibrated"] is False

    # Chinese Markdown report rendering
    md = report.render_markdown_report()
    assert "不得表述为真实概率" in md and "vote_weight=0" in md and "温斯坦" in md and "艾略特波浪" in md and "海龟" in md and "墨菲" in md

    # Independent non-SPY multi-asset validation (strictly allow_sealed=False & next-day Open execution!)
    frames = {}
    for sym in ("QQQ", "IWM", "GLD", "TLT", "NVDA", "AAPL"):
        d = load_ohlcv_csv(ROOT, sym)
        if d is not None:
            frames[sym] = d
    spy_df = load_ohlcv_csv(ROOT, "SPY")
    tlt_df = load_ohlcv_csv(ROOT, "TLT")
    hyg_df = load_ohlcv_csv(ROOT, "HYG")
    gld_df = load_ohlcv_csv(ROOT, "GLD")
    uso_df = load_ohlcv_csv(ROOT, "USO")
    # Deliberately pass SPY inside asset_frames too to prove validator strips SPY from independent portfolio!
    frames_with_spy = {**frames, **({"SPY": spy_df} if spy_df is not None else {})}
    val = run_independent_multi_asset_validation(
        frames_with_spy,
        spy_close=spy_df["Close"] if spy_df is not None else None,
        tlt_close=tlt_df["Close"] if tlt_df is not None else None,
        hyg_close=hyg_df["Close"] if hyg_df is not None else None,
        gld_close=gld_df["Close"] if gld_df is not None else None,
        uso_close=uso_df["Close"] if uso_df is not None else None,
        allow_sealed=False,
    )
    assert val["status"] == "completed_independent_validation"
    assert val["sealed_included"] is False
    assert val["sealed_summary"]["metrics_redacted"] is True
    assert "SPY" not in val["independent_oos"]["symbols"]
    assert val["independent_oos"]["execution_model"] == "next_trading_day_open_to_open"
    assert val["independent_oos"]["window"][1] < "2025-07-01"
    assert {"m02_minus_simple_sma200", "m02_minus_pure_weinstein", "m02_minus_pure_turtle_s2", "m02_minus_buy_and_hold"} <= set(
        val["independent_oos"]["incremental_vs_baselines"].keys()
    )
    assert val["preregistration"] == M02_PREREGISTRATION_LEDGER

    # Multi-panel PNG visualization passes strict PNG check
    murphy_df = compute_murphy_intermarket(
        ohlcv.index,
        spy_close=spy_df["Close"] if spy_df is not None else None,
        tlt_close=tlt_df["Close"] if tlt_df is not None else None,
        hyg_close=hyg_df["Close"] if hyg_df is not None else None,
        gld_close=gld_df["Close"] if gld_df is not None else None,
        uso_close=uso_df["Close"] if uso_df is not None else None,
    )
    chart_path, ok, msg = render_m02_trend_png("NVDA", ohlcv, w_df, t_df, p_df, tmp_path / "m02_nvda.png", murphy_df=murphy_df)
    assert ok, msg
    assert validate_chart_png(chart_path)[0]

    # Production SQM weights unchanged
    assert json.loads((ROOT / "data" / "simons" / "weights.json").read_text(encoding="utf-8")) == weights_before
