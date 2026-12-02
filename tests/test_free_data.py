"""免费数据相关的测试：股息率、新增价格因子、Fama-French 解析与归因。不需要联网。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant_lab import fama_french as ff, pro_model as pm  # noqa: E402
from test_pro_model import synth  # noqa: E402


def test_dividend_yield_point_in_time():
    idx = pd.bdate_range("2020-01-01", periods=400)
    raw = pd.DataFrame({"A": 50.0, "B": 100.0}, index=idx)
    div = pd.DataFrame(0.0, index=idx, columns=["A", "B"])
    div.loc[idx[100], "A"] = 1.0  # A 在第 100 天除息 1 美元
    f = pm.price_factors(raw, raw["A"], volume=None, raw_close=raw, dividends=div)
    dy = f["股息率"]
    assert dy.loc[idx[99], "A"] == 0                   # 除息前还看不到
    assert dy.loc[idx[100], "A"] == pytest.approx(0.02)
    assert dy.loc[idx[100 + 252], "A"] == 0            # 满一年后移出窗口
    assert (dy["B"] == 0).all()


def test_new_price_factors():
    px, market, *_ = synth(n_stocks=20, n_days=400, seed=1)
    f = pm.price_factors(px["Close"], market, px["Volume"], px["Close"], None)
    hi = f["52周高点"].dropna()
    assert ((hi > 0) & (hi <= 1 + 1e-12)).all().all()
    iv, vol = f["低特质波动"].iloc[-1], f["低波动"].iloc[-1]
    assert (iv >= vol - 1e-12).all()                   # 特质波动 ≤ 总波动（取负号后 ≥）
    assert (f["非流动性"].dropna() > 0).all().all()
    assert "股息率" not in f                            # 没有分红数据时不生成


def test_model_runs_with_dividends():
    px, market, sectors, annual, _ = synth(n_stocks=80, n_days=900, seed=4)
    rng = np.random.default_rng(0)
    px["RawClose"] = px["Close"]
    div = pd.DataFrame(0.0, index=px["Close"].index, columns=px["Close"].columns)
    quarter_ends = div.index[::63]
    payers = div.columns[: len(div.columns) // 2]
    div.loc[quarter_ends, payers] = rng.uniform(0.1, 0.5, (len(quarter_ends), len(payers)))
    px["Dividends"] = div
    res = pm.run(px, market, sectors, None)
    assert "股息率" in res.raw and "VALUE" in res.composites
    assert set(res.composites) == {"VALUE", "MOMENTUM", "LOWRISK"}


SAMPLE = """This file was created using the 202510 Bloomberg database.
Missing data are indicated by -99.99.

,Mkt-RF,SMB,HML,RMW,CMA,RF
20240102,   -0.71,   -0.15,    1.10,    0.20,    0.35,    0.021
20240103,   -1.00,   -0.80,    0.25,   -0.10,    0.12,    0.021

Annual Factors: January-December
,Mkt-RF,SMB
2024,  20.0, -5.0
"""


def test_parse_ff_csv():
    df = ff.parse_ff_csv(SAMPLE)
    assert list(df.columns) == ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]
    assert len(df) == 2                                  # 年度数据块不应混进来
    assert df.loc["2024-01-02", "Mkt-RF"] == pytest.approx(-0.0071)


def test_regress_recovers_exposures_and_alpha():
    rng = np.random.default_rng(0)
    n = 5000
    idx = pd.bdate_range("2012-01-01", periods=n)
    f = pd.DataFrame(rng.normal(0, 0.01, (n, 3)), index=idx, columns=["Mkt-RF", "SMB", "HML"])
    f["RF"] = 0.0001
    true_alpha = 0.04 / 252
    r = f["RF"] + true_alpha + 0.9 * f["Mkt-RF"] - 0.3 * f["SMB"] + 0.5 * f["HML"] + rng.normal(0, 0.003, n)
    for freq, tol in (("D", 0.02), ("M", 0.06)):
        out = ff.regress(r, f, ["Mkt-RF", "SMB", "HML"], freq=freq)
        assert out.loc["Mkt-RF", "系数"] == pytest.approx(0.9, abs=tol)
        assert out.loc["SMB", "系数"] == pytest.approx(-0.3, abs=tol)
        assert out.loc["HML", "系数"] == pytest.approx(0.5, abs=tol)
        assert out.loc["alpha(年化)", "系数"] == pytest.approx(0.04, abs=0.03)
        assert out.loc["alpha(年化)", "t值"] > 2


def test_monthly_regression_fixes_half_day_misalignment():
    """策略按"开盘到开盘"计、因子按"收盘到收盘"计时，按日回归 beta 被低估，按月回归能纠正。"""
    rng = np.random.default_rng(1)
    n = 5000
    idx = pd.bdate_range("2005-01-01", periods=n)
    overnight = rng.normal(0, 0.005, n)   # 收盘 → 次日开盘
    intraday = rng.normal(0, 0.008, n)    # 开盘 → 收盘
    mkt_cc = pd.Series(overnight + intraday, index=idx)                         # 收盘到收盘
    mkt_oo = pd.Series(intraday + np.r_[overnight[1:], 0.0], index=idx)          # 开盘到开盘（错开）
    f = pd.DataFrame({"Mkt-RF": mkt_cc, "RF": 0.0})
    daily = ff.regress(mkt_oo, f, ["Mkt-RF"], freq="D")
    monthly = ff.regress(mkt_oo, f, ["Mkt-RF"], freq="M")
    assert daily.loc["Mkt-RF", "系数"] < 0.8          # 按日：明显低估
    assert monthly.loc["Mkt-RF", "系数"] == pytest.approx(1.0, abs=0.05)
    assert monthly.loc["R²", "系数"] > 0.95
