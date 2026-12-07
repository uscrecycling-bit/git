"""任务 43 统一入口 run_study 与未来收益口径。"""
import numpy as np
import pandas as pd
import pytest

from quant_lab import research_protocol as rp


def _panel(n_days=900, n=60, seed=0, start="2021-06-01"):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n_days)
    cols = [f"S{i}" for i in range(n)]
    sig = pd.DataFrame(rng.standard_normal((n_days, n)), idx, cols)
    # open[t+2]/open[t+1] 由 t 日信号决定一小部分（统一口径下信号确实有预测力）
    ret = 0.002 * sig.shift(2) + 0.01 * pd.DataFrame(rng.standard_normal((n_days, n)), idx, cols)
    open_ = 100 * (1 + ret.fillna(0)).cumprod()
    return sig, open_, open_.copy()


def test_forward_open_returns_formula_and_delisting():
    idx = pd.bdate_range("2024-01-01", periods=6)
    o = pd.DataFrame({"A": [10, 11, 12, 13, 14, 15.0], "B": [10, 10, 10, np.nan, np.nan, np.nan]}, idx)
    c = pd.DataFrame({"A": [10, 11, 12, 13, 14, 15.0], "B": [10, 10, 9, np.nan, np.nan, np.nan]}, idx)
    r = rp.forward_open_returns(o, c, horizon=2, cost=0.001)
    assert abs(r.loc[idx[0], "A"] - (13 * 0.999 / (11 * 1.001) - 1)) < 1e-12
    # B 在退出日（idx[3]）没有开盘：用之前最后一个收盘 9
    assert abs(r.loc[idx[0], "B"] - (9 * 0.999 / (10 * 1.001) - 1)) < 1e-12
    assert np.isnan(r.loc[idx[3], "A"])                      # 没有退出日：不造数


def test_run_study_finds_signal_respects_seal_and_registers(tmp_path):
    sig, o, c = _panel()
    reg, bud = tmp_path / "reg.csv", tmp_path / "b.csv"
    rp.set_budget("测试族", 2, hypothesis="合成信号预测次日开盘收益", path=bud)
    out = rp.run_study(sig, o, c, horizon=1, family="测试族", study="t", factor="sig", split="2023-06-01",
                       universe_name="合成", path=reg, budgets=bud)
    d, v = out["阶段"]["发现期"], out["阶段"]["验证期"]
    assert d["IC均值"] > 0 and d["NW_t"] > 3
    assert v["结束"] < rp.SEAL_START and v["n"] > 30          # 研究模式只用封存段之前
    r = rp.load(reg)
    assert list(r["阶段"]) == ["发现期", "验证期"] and not r["触碰封存段"].astype(bool).any()
    # 重跑不重复登记；新因子占第二个预算；第三个超预算
    rp.run_study(sig, o, c, horizon=1, family="测试族", study="t", factor="sig", split="2023-06-01",
                 universe_name="合成", path=reg, budgets=bud)
    assert len(rp.load(reg)) == 2
    rp.run_study(-sig, o, c, horizon=1, family="测试族", study="t", factor="neg", split="2023-06-01",
                 universe_name="合成", path=reg, budgets=bud)
    with pytest.raises(rp.BudgetExceeded):
        rp.run_study(sig * 2, o, c, horizon=1, family="测试族", study="t", factor="x2", split="2023-06-01",
                     universe_name="合成", path=reg, budgets=bud)


def test_run_study_noise_not_significant_and_no_lookahead(tmp_path):
    sig, o, c = _panel(seed=4)
    noise = pd.DataFrame(np.random.default_rng(9).standard_normal(sig.shape), sig.index, sig.columns)
    out = rp.run_study(noise, o, c, horizon=5, family="噪声", study="t", factor="n", split="2023-06-01",
                       register_results=False)
    assert abs(out["阶段"]["验证期"]["NW_t"]) < 3
    # 把信号往前挪一天（用到了 t+1 的信息）不应该算进 t 的检验：改未来价格不影响已登记日期的 IC
    o2 = o.copy(); o2.iloc[-50:] *= 3
    a = rp.run_study(sig, o, c, horizon=1, family="x", study="t", factor="s", split="2023-06-01", register_results=False)
    b = rp.run_study(sig, o2, c, horizon=1, family="x", study="t", factor="s", split="2023-06-01", register_results=False)
    pd.testing.assert_series_equal(a["ic"].iloc[:-60], b["ic"].iloc[:-60])


def test_final_review_uses_sealed_segment(tmp_path):
    sig, o, c = _panel(start="2023-01-02", n_days=800)
    out = rp.run_study(sig, o, c, horizon=1, family="封", study="t", factor="s", split="2024-06-03",
                       final_review=True, path=tmp_path / "r.csv", budgets=tmp_path / "b.csv")
    assert out["阶段"]["验证期"]["结束"] >= rp.SEAL_START
    assert rp.load(tmp_path / "r.csv")["触碰封存段"].astype(bool).iloc[-1]


def test_seal_study_once_and_only_sealed_period(tmp_path):
    sig, o, c = _panel(start="2023-01-02", n_days=800)
    reg = tmp_path / "r.csv"
    v = rp.seal_study(sig, o, c, horizon=1, family="封", study="t", factor="s", path=reg, budgets=tmp_path / "b.csv")
    r = rp.load(reg)
    assert list(r["阶段"]) == ["封存段"] and pd.Timestamp(r["开始"].iloc[0]) >= rp.SEAL_START - pd.Timedelta(days=3)
    assert v["IC均值"] > 0
    with pytest.raises(rp.SealedDataError):
        rp.seal_study(sig, o, c, horizon=1, family="封", study="t", factor="s", path=reg, budgets=tmp_path / "b.csv")
