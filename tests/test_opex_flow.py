"""Regression & contract tests for G1 (monthly OPEX dual-basis flow) and G2 (unified backtest)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from quant_lab import flow_signals, report_evidence
from quant_lab.opex_calendar import (
    flow_windows_dual,
    is_monthly_opex,
    monthly_opex_dates,
    rolling_flow_dual,
    third_friday,
)


def _nyse_2026_sessions() -> pd.DatetimeIndex:
    """Business days in 2026 minus standard US equity holidays (incl. 2026-06-19 Juneteenth)."""
    holidays = {
        "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03",
        "2026-05-25", "2026-06-19", "2026-07-03", "2026-09-07",
        "2026-11-26", "2026-12-25",
    }
    b = pd.bdate_range("2026-01-02", "2026-12-31")
    return b[~b.isin(pd.to_datetime(sorted(holidays)))]


def test_monthly_opex_2026_june18_and_dec18():
    """Required G1 calendar cases: 2026-06-18 (Thu, Juneteenth shift) and 2026-12-18 (Fri)."""
    sessions = _nyse_2026_sessions()
    opex = monthly_opex_dates(sessions)
    opex_strs = [str(d.date()) for d in opex]

    assert len(opex_strs) == 12
    assert third_friday(2026, 6) == pd.Timestamp("2026-06-19")
    assert third_friday(2026, 12) == pd.Timestamp("2026-12-18")
    assert "2026-06-18" in opex_strs
    assert "2026-06-19" not in opex_strs
    assert "2026-12-18" in opex_strs
    assert opex_strs == [
        "2026-01-16", "2026-02-20", "2026-03-20", "2026-04-17",
        "2026-05-15", "2026-06-18", "2026-07-17", "2026-08-21",
        "2026-09-18", "2026-10-16", "2026-11-20", "2026-12-18",
    ]


def test_monthly_opex_good_friday_and_midweek_truncation():
    """Good Friday shifts OPEX to Thursday; mid-week truncation must NOT mislabel Wednesday."""
    b2025 = pd.bdate_range("2025-04-01", "2025-04-30")
    cal_2025_apr = b2025[b2025 != pd.Timestamp("2025-04-18")]  # Good Friday
    opex_2025 = monthly_opex_dates(cal_2025_apr)
    assert list(opex_2025) == [pd.Timestamp("2025-04-17")]

    # Calendar ends on Wednesday 2026-12-16 before non-holiday 3rd Friday 2026-12-18
    trunc = pd.bdate_range("2026-12-01", "2026-12-16")
    assert list(monthly_opex_dates(trunc)) == []

    # Graceful degradation on synthetic non-date labels
    mask = is_monthly_opex(["d00", "d01", "d02"])
    assert list(mask) == [False, False, False]


def test_flow_windows_dual_non_mutating_and_exact_math():
    """Verify dual-basis 1/5/20/60d math, non-mutation, and missing-value preservation."""
    sessions = _nyse_2026_sessions()
    dates = sessions[:70]  # covers Jan/Feb/Mar 2026 OPEX days
    opex_set = set(monthly_opex_dates(sessions))
    big = [100e6 if d in opex_set else 10e6 for d in dates]
    df = pd.DataFrame({
        "日期": [str(d.date()) for d in dates],
        "收盘": np.linspace(100.0, 110.0, len(dates)),
        "成交额": [1_000e6] * len(dates),
        "大单净买": big,
        "主动净流入": big,
    })
    orig_cols = list(df.columns)
    orig_copy = df.copy(deep=True)

    dual = flow_windows_dual(df, windows=(1, 5, 20, 60), sessions=sessions)
    assert list(df.columns) == orig_cols
    pd.testing.assert_frame_equal(df, orig_copy)

    # Non-OPEX days are always +10M each, so ex_opex 5/20/60d must equal 50M / 200M / 600M
    assert dual["ex_opex"][1]["big"] == pytest.approx(10e6)
    assert dual["ex_opex"][5]["big"] == pytest.approx(50e6)
    assert dual["ex_opex"][20]["big"] == pytest.approx(200e6)
    assert dual["ex_opex"][60]["big"] == pytest.approx(600e6)
    # `all` 60-day window includes OPEX +100M spikes so must strictly exceed 600M
    assert dual["all"][60]["big"] > 600e6

    # Short frame leaves 20/60d as NaN (never fabricated)
    short = flow_windows_dual(df.iloc[:4], windows=(1, 5, 20, 60), sessions=sessions)
    assert np.isfinite(short["all"][1]["big"])
    assert np.isnan(short["all"][5]["big"])
    assert np.isnan(short["ex_opex"][20]["big"])


def test_rolling_flow_dual_strict_causality():
    """Mutating future rows (> t) must not change any dual-basis rolling values on or before t."""
    sessions = _nyse_2026_sessions()[:120]
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "日期": [str(d.date()) for d in sessions],
        "收盘": 100.0 + np.cumsum(rng.normal(0, 1, len(sessions))),
        "成交额": rng.uniform(500e6, 2_000e6, len(sessions)),
        "大单净买": rng.normal(0, 50e6, len(sessions)),
    })
    cut = 80
    base = rolling_flow_dual(df, windows=(1, 5, 20, 60), sessions=sessions)
    mut = df.copy()
    mut.loc[cut + 1 :, "大单净买"] = 999_999e6
    mut.loc[cut + 1 :, "成交额"] = 1_000_000e6
    after = rolling_flow_dual(mut, windows=(1, 5, 20, 60), sessions=sessions)
    pd.testing.assert_frame_equal(base.iloc[: cut + 1], after.iloc[: cut + 1])


def test_real_googl_dual_basis_matches_audit_as_of_20261221():
    """Verify exact GOOGL 5/20/60d ex-OPEX numbers (-1.55 / -0.13 / -2.12 亿) on repo Alpaca data."""
    googl_path = ROOT / "data" / "flow" / "GOOGL.csv"
    spy_path = ROOT / "data" / "kline" / "SPY.csv"
    if not googl_path.is_file() or not spy_path.is_file():
        pytest.skip("repo Alpaca flow/kline data not present")
    df = pd.read_csv(googl_path)
    df = df[df["日期"] <= "2026-12-21"].copy()
    if len(df) < 65:
        pytest.skip("insufficient GOOGL history up to 2026-12-21")
    spy_cal = pd.to_datetime(pd.read_csv(spy_path, usecols=[0]).iloc[:, 0])
    dual = flow_windows_dual(df, windows=(1, 5, 20, 60), sessions=spy_cal)
    assert dual["all"][5]["big"] / 1e8 == pytest.approx(7.35, abs=0.05)
    assert dual["ex_opex"][5]["big"] / 1e8 == pytest.approx(-1.55, abs=0.05)
    assert dual["ex_opex"][20]["big"] / 1e8 == pytest.approx(-0.13, abs=0.05)
    assert dual["ex_opex"][60]["big"] / 1e8 == pytest.approx(-2.12, abs=0.05)


def test_g1_integrations_boards_reports_and_signals(tmp_path):
    """Smoke-test G1 dual-basis integration across flow_signals, boards, split_flow, and full_report."""
    import full_report
    import main_force_board as mfb
    import resonance_board as rb
    import split_flow_signals as sfs

    sessions = _nyse_2026_sessions()[:80]
    df = pd.DataFrame({
        "日期": [str(d.date()) for d in sessions],
        "收盘": np.linspace(100.0, 120.0, len(sessions)),
        "成交额": [1_000e6] * len(sessions),
        "大单净买": [120e6 if d in set(monthly_opex_dates(sessions)) else -10e6 for d in sessions],
        "主动净流入": [5e6] * len(sessions),
        "拆单净买": [2e6] * len(sessions),
        "净流入": [5e6] * len(sessions),
        "买单均笔": [1000.0] * len(sessions),
        "卖单均笔": [900.0] * len(sessions),
    })

    # 1. quant_lab.flow_signals
    sig = flow_signals.flow_opex_dual_signals(df, sessions=sessions)
    for col in ("大单1日_全部", "大单5日_去到期日", "大单20日_去到期日", "大单60日_去到期日"):
        assert col in sig.columns

    # 2. quant_lab.report_evidence
    ev_dual = report_evidence.flow_dual_windows(df, windows=(1, 5, 20, 60), sessions=sessions)
    assert ev_dual["ex_opex"][5]["big"] == pytest.approx(-50e6)

    # 3. scripts/split_flow_signals.py
    sfs_out = sfs.signals(df)
    assert "大单20日_去到期日" in sfs_out.columns and "大单60日_全部" in sfs_out.columns

    # 4. scripts/main_force_board.py
    stats = mfb.flow_stats(df, sessions=sessions)
    assert stats["大单5日_去到期日$M"] == pytest.approx(-50.0)
    assert stats["大单60日_去到期日$M"] == pytest.approx(-600.0)
    row = {"代码": "TEST", "行业": "XLK", "判断": "➖ 中性", "量价": "➖", "阶段": "②上升", "RSI": 55, "离60日低%": 10.0, **stats}
    md = mfb.render(pd.DataFrame([row]), str(sessions[-1].date()), pd.DataFrame(), pd.DataFrame())
    assert "去掉月度期权到期日" in md

    # 5. scripts/resonance_board.py (verify money_dual & zero change to SIGNALS)
    orig_f = rb.F
    try:
        rb.F = tmp_path
        df.to_csv(tmp_path / "TEST.csv", index=False)
        mfd = rb.money_dual("TEST", sessions=sessions)
        assert mfd["大单5日_去到期日$M"] == pytest.approx(-50.0)
        assert mfd["大单60日_去到期日$M"] == pytest.approx(-600.0)
        assert "大单5日_去到期日" not in rb.SIGNALS
    finally:
        rb.F = orig_f

    # 6. scripts/full_report.py money_block
    orig_root, orig_res = full_report.ROOT, full_report.RES
    try:
        (tmp_path / "data" / "flow").mkdir(parents=True)
        df.to_csv(tmp_path / "data" / "flow" / "TEST.csv", index=False)
        full_report.ROOT = tmp_path
        full_report.RES = tmp_path / "res"
        lines, _, mf_dict = full_report.money_block("TEST", 120.0, sessions=sessions, archive=True)
        text = "\n".join(lines)
        assert "3.0.1 大单净买双口径对照" in text
        assert "去掉到期日" in text
        assert mf_dict["dual"]["ex_opex"][60]["big"] == pytest.approx(-600e6)
    finally:
        full_report.ROOT = orig_root
        full_report.RES = orig_res


def test_g2_backtest_engine_and_governance():
    """Smoke-test G2 unified quintile evaluator, report deliverable, and frozen formal weights."""
    import eval_flow_opex_effect as g2

    rng = np.random.default_rng(7)
    dates = _nyse_2026_sessions()[:160]
    rows = []
    for i in range(20):
        t = f"S{i:02d}"
        factor = rng.normal(0, 0.02, len(dates))
        ret5 = 0.01 * np.sign(factor) + rng.normal(0, 0.02, len(dates))
        for j in range(len(dates) - 6):
            rows.append({
                "date": dates[j],
                "ticker": t,
                "ratio20_all": factor[j],
                "ratio20_ex": factor[j],
                "entry_date": dates[j + 1],
                "exit_date_5": dates[j + 6],
                "ret_5": ret5[j],
            })
    panel = pd.DataFrame(rows)
    res = g2.evaluate_quintiles(panel, factor_col="ratio20_ex", horizon=5, split_date="2026-05-01")
    assert res["discovery"]["days"] > 0
    assert res["validation"]["days"] > 0
    assert "Q5_minus_Q1" in res["discovery"]["quintiles"]

    report_path = ROOT / "reports" / "eval" / "资金流到期日效应-2026-12.md"
    assert report_path.is_file()
    report_txt = report_path.read_text(encoding="utf-8")
    assert "无效" in report_txt and "观察" in report_txt and "GOOGL" in report_txt

    weights_path = ROOT / "data" / "simons" / "weights.json"
    if weights_path.is_file():
        weights = json.loads(weights_path.read_text(encoding="utf-8"))
        assert weights == {"价值因子": 1.0}
