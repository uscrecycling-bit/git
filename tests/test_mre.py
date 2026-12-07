"""MRE 统计库（任务 42）：每个函数对照已知答案 / scipy / statsmodels / sklearn，误差 < 1e-8。"""
import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import pearsonr, spearmanr

from quant_lab import mre
from quant_lab import backtest_utils as bu

TOL = 1e-8


def _ar1(n=400, phi=0.5, seed=1):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = e[0]
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x + 0.1


# ---------- 时间序列 ----------

def test_nw_auto_lags_formula():
    assert mre.nw_auto_lags(100) == 4
    assert mre.nw_auto_lags(400) == math.floor(4 * 4 ** (2 / 9))
    assert mre.nw_auto_lags(0) == 0


def test_newey_west_matches_explicit_sandwich():
    x = _ar1()
    L = 6
    n = len(x)
    e = x - x.mean()
    S = sum((1 if k == 0 else 2 * (1 - k / (L + 1))) * (e[k:] @ e[: n - k]) / n for k in range(L + 1))
    r = mre.newey_west(x, L)
    assert abs(r["se"] - math.sqrt(S / n)) < TOL
    assert abs(r["t"] - x.mean() / math.sqrt(S / n)) < TOL


def test_newey_west_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.api")
    x = _ar1(seed=3)
    for L in (0, 3, None):
        lag = mre.nw_auto_lags(len(x)) if L is None else L
        fit = sm.OLS(x, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lag, "use_correction": False})
        r = mre.newey_west(x, L)
        assert abs(r["se"] - fit.bse[0]) < TOL and abs(r["t"] - fit.tvalues[0]) < 1e-7


def test_backtest_utils_delegates_without_changing_numbers():
    x = pd.Series(_ar1(seed=5))
    assert abs(bu.newey_west_t(x, 3) - mre.newey_west_t(x, 3)) < 1e-12
    assert np.isnan(bu.newey_west_t(pd.Series([1.0, 2.0]), 3))


def test_lags_zero_equals_iid_t_with_population_variance():
    x = np.array([1.0, 2.0, 4.0, 7.0, 11.0])
    r = mre.newey_west(x, 0)
    assert abs(r["t"] - x.mean() / math.sqrt(x.var(ddof=0) / len(x))) < TOL


def test_block_bootstrap_reproducible_and_covers_mean():
    x = _ar1(seed=7)
    a = mre.block_bootstrap_ci(x, seed=11, n_boot=500)
    b = mre.block_bootstrap_ci(x, seed=11, n_boot=500)
    assert a == b and a["lo"] < x.mean() < a["hi"] and a["block"] == math.ceil(len(x) ** (1 / 3))
    # 块长 1、非循环 = 普通自助法：样本均值的 95% 区间宽度约 2·1.96·sd/√n
    iid = mre.block_bootstrap_ci(np.random.default_rng(0).standard_normal(2000), block=1, n_boot=4000)
    assert abs((iid["hi"] - iid["lo"]) - 2 * 1.96 / math.sqrt(2000)) < 0.01


def test_wider_ci_for_autocorrelated_with_blocks():
    x = _ar1(n=600, phi=0.8, seed=9)
    narrow = mre.block_bootstrap_ci(x, block=1, n_boot=1000)
    wide = mre.block_bootstrap_ci(x, block=30, n_boot=1000)
    assert (wide["hi"] - wide["lo"]) > 1.5 * (narrow["hi"] - narrow["lo"])


def test_rolling_percentile_uses_only_past():
    s = pd.Series([3.0, 1.0, 2.0, 5.0, 4.0])
    r = mre.rolling_percentile(s, 3, min_periods=1)
    assert np.allclose(r.values, [1.0, 1 / 2, 2 / 3, 1.0, 2 / 3])
    ex = mre.rolling_percentile(s, 3, min_periods=1, exclude_current=True)
    assert np.isnan(ex.iloc[0]) and np.allclose(ex.values[1:], [0.0, 1 / 2, 1.0, 2 / 3])
    # 改未来的值不影响过去
    s2 = s.copy(); s2.iloc[-1] = -100
    assert np.allclose(mre.rolling_percentile(s2, 3, min_periods=1).values[:4], r.values[:4])


# ---------- 横截面 ----------

def _panel(seed=2, days=30, names=40):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=days)
    cols = [f"S{i}" for i in range(names)]
    f = pd.DataFrame(rng.standard_normal((days, names)), idx, cols)
    r = 0.3 * f + pd.DataFrame(rng.standard_normal((days, names)), idx, cols)
    f.iloc[0, :3] = np.nan
    r.iloc[1, 5] = np.nan
    return f, r


def test_ic_matches_scipy_per_day():
    f, r = _panel()
    for method, ref in (("spearman", spearmanr), ("pearson", pearsonr)):
        ic = mre.ic_series(f, r, method)
        for d in f.index[:5]:
            ok = f.loc[d].notna() & r.loc[d].notna()
            assert abs(ic[d] - ref(f.loc[d, ok], r.loc[d, ok]).statistic) < TOL


def test_ic_min_n_and_summary():
    f, r = _panel()
    f.iloc[2, 3:] = np.nan
    ic = mre.ic_series(f, r, min_n=5)
    assert np.isnan(ic.iloc[2])
    s = mre.ic_summary(ic)
    x = ic.dropna()
    assert s["n"] == len(x) and abs(s["icir"] - x.mean() / x.std(ddof=1)) < TOL
    assert abs(s["nw_t"] - mre.newey_west_t(x)) < TOL and s["mean"] > 0.1


def test_ic_decay_horizons():
    f, r = _panel()
    d = mre.ic_decay(f, {1: r, 5: r * 0 + np.random.default_rng(1).standard_normal(r.shape)})
    assert list(d.index) == [1, 5] and d.loc[1, "mean"] > d.loc[5, "mean"] and d.loc[5, "lags"] >= 4


def test_quantile_returns_and_monotonicity():
    idx = pd.bdate_range("2024-01-01", periods=2)
    f = pd.DataFrame([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]] * 2, idx, list("abcdefghij"), dtype=float)
    r = f / 100
    qr = mre.quantile_returns(f, r, q=5)
    assert np.allclose(qr.loc[idx[0], [1, 2, 3, 4, 5]].values, [0.015, 0.035, 0.055, 0.075, 0.095])
    assert abs(qr["多空"].iloc[0] - 0.08) < TOL
    m = mre.monotonicity(qr[[1, 2, 3, 4, 5]].mean())
    assert abs(m["spearman"] - 1) < TOL and m["up_share"] == 1.0
    assert abs(mre.monotonicity([3, 2, 1])["spearman"] + 1) < TOL


def test_turnover():
    idx = pd.bdate_range("2024-01-01", periods=3)
    f = pd.DataFrame([[1, 2, 3, 4], [1, 2, 3, 4], [4, 3, 2, 1]], idx, list("abcd"), dtype=float)
    t = mre.turnover(f, q=2)
    assert np.isnan(t.iloc[0]) and t.iloc[1] == 0.0 and t.iloc[2] == 1.0


# ---------- 概率 ----------

def test_brier_logloss_known_and_sklearn():
    y = np.array([0, 1, 1, 0, 1])
    p = np.array([0.1, 0.9, 0.8, 0.3, 0.6])
    assert abs(mre.brier(y, p) - np.mean((p - y) ** 2)) < TOL
    assert abs(mre.brier(y, p) - 0.062) < TOL
    sk = pytest.importorskip("sklearn.metrics")
    assert abs(mre.log_loss(y, p) - sk.log_loss(y, p)) < TOL
    assert abs(mre.brier(y, p) - sk.brier_score_loss(y, p)) < TOL
    assert abs(mre.brier_skill(y, np.full(5, y.mean()))) < TOL


def test_reliability_curve_and_ece():
    y = np.array([0, 0, 1, 1, 1, 0])
    p = np.array([0.05, 0.15, 0.95, 0.85, 0.55, 0.45])
    rc = mre.reliability_curve(y, p, bins=2)
    assert list(rc["count"]) == [3, 3]
    assert np.allclose(rc["mean_pred"], [0.65 / 3, 2.35 / 3]) and np.allclose(rc["freq"], [0, 1])
    assert abs(rc["ece"] - (0.5 * 0.65 / 3 + 0.5 * (1 - 2.35 / 3))) < TOL
    sk = pytest.importorskip("sklearn.calibration")
    rng = np.random.default_rng(4)
    pp = rng.uniform(size=500); yy = (rng.uniform(size=500) < pp).astype(int)
    fr, mp = sk.calibration_curve(yy, pp, n_bins=10, strategy="uniform")
    mine = mre.reliability_curve(yy, pp, 10)
    keep = mine["count"] > 0
    assert np.allclose(mine["freq"][keep], fr, atol=TOL) and np.allclose(mine["mean_pred"][keep], mp, atol=TOL)


def test_isotonic_matches_sklearn():
    iso = pytest.importorskip("sklearn.isotonic")
    rng = np.random.default_rng(6)
    p = np.round(rng.uniform(size=300), 2)
    y = (rng.uniform(size=300) < p ** 2).astype(float)
    mine = mre.IsotonicCalibrator().fit(p, y)
    ref = iso.IsotonicRegression(out_of_bounds="clip", y_min=None, y_max=None).fit(p, y)
    grid = np.linspace(-0.1, 1.1, 121)
    assert np.max(np.abs(mine.predict(grid) - ref.predict(grid))) < TOL
    assert np.all(np.diff(mine.y_) >= 0)


def test_pav_textbook():
    assert np.allclose(mre.probability.pav([1, 3, 2, 4]), [1, 2.5, 2.5, 4])


# ---------- 风险、转出 ----------

def test_ledoit_wolf_matches_sklearn():
    cov = pytest.importorskip("sklearn.covariance")
    X = np.random.default_rng(8).standard_normal((60, 25)) @ np.diag(np.linspace(0.5, 2, 25))
    mine, rho = mre.ledoit_wolf(X)
    ref = cov.LedoitWolf(block_size=10_000).fit(X)
    assert abs(rho - ref.shrinkage_) < TOL and np.max(np.abs(mine - ref.covariance_)) < TOL


def test_reexports_point_to_existing_implementations():
    from quant_lab import overfit, regime
    assert mre.deflated_sharpe is overfit.deflated_sharpe and mre.pbo_cscv is overfit.pbo_cscv
    assert mre.market_regime is regime.label
