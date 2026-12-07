"""AQMRE 门 1：简单基准与试验预算。"""
import numpy as np
import pandas as pd
import pytest

from quant_lab import mre
from quant_lab import research_protocol as rp


def _series(n=600, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n)
    x = pd.DataFrame({"a": rng.standard_normal(n), "b": rng.standard_normal(n)}, idx)
    ret = 0.5 * x["a"] - 0.2 * x["b"] + rng.standard_normal(n)
    return x, ret, (ret > 0).astype(float)


def test_equal_weight_composite_known_values():
    idx = pd.bdate_range("2024-01-01", periods=1)
    f1 = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]], idx, list("ABCD"))
    f2 = pd.DataFrame([[4.0, 3.0, np.nan, 1.0]], idx, list("ABCD"))
    c = mre.equal_weight_composite({"x": f1, "y": f2}, {"y": -1})
    # x 秩 .25 .5 .75 1；−y 秩（3 只）1, 2/3, NaN, 1/3
    assert np.allclose(c.iloc[0].values, [(0.25 + 1 / 3) / 2, (0.5 + 2 / 3) / 2, 0.75, (1 + 1) / 2])


def test_historical_probability_only_matured_labels():
    y = pd.Series([1, 0, 1, 1, 0, 1, 0, 0, 1, 1], dtype=float)
    p = mre.historical_probability(y, horizon=3, min_periods=1)
    assert np.isnan(p.iloc[2]) and p.iloc[3] == 1.0 and abs(p.iloc[5] - 2 / 3) < 1e-12
    y2 = y.copy(); y2.iloc[-3:] = 1 - y2.iloc[-3:]          # 改最后 h 个标签不影响任何预测
    pd.testing.assert_series_equal(p, mre.historical_probability(y2, horizon=3, min_periods=1))


def test_walk_forward_no_lookahead():
    x, ret, up = _series()
    h, k = 5, 400
    base = mre.walk_forward(x, ret, "ridge", horizon=h, min_train=100, refit_every=20)
    ret2 = ret.copy(); ret2.iloc[k - h + 1:] = 99.0           # 改掉 t=k 时还没成熟的标签
    pert = mre.walk_forward(x, ret2, "ridge", horizon=h, min_train=100, refit_every=20)
    pd.testing.assert_series_equal(base.iloc[: k + 1], pert.iloc[: k + 1])
    assert base.iloc[: 100 + h - 1].isna().all() and base.iloc[100 + h:].notna().all()


def test_walk_forward_ridge_matches_sklearn_at_refit():
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    x, ret, _ = _series()
    h = 5
    pred = mre.walk_forward(x, ret, "ridge", horizon=h, min_train=100, refit_every=10_000, alpha=2.0)
    k = 100 + h - 1                                          # 第一个可预测日；训练集 = 前 100 天
    sc = StandardScaler().fit(x.iloc[:100])
    m = Ridge(alpha=2.0).fit(sc.transform(x.iloc[:100]), ret.iloc[:100])
    exp = m.predict(sc.transform(x.iloc[[k, 500]]))
    assert np.allclose(pred.iloc[[k, 500]].values, exp, atol=1e-10)


def test_logistic_beats_base_rate_and_compare():
    x, ret, up = _series(n=1500, seed=3)
    h = 1
    logit = mre.walk_forward(x, up, "logistic", horizon=h, min_train=250, refit_every=50)
    hist = mre.historical_probability(up, horizon=h)
    t = mre.compare({"Logistic": logit, "历史概率": hist}, up, kind="prob")
    assert t.loc["Logistic", "Brier"] < t.loc["历史概率", "Brier"]
    assert mre.beats_baselines(t, "Logistic", ["历史概率"], "Brier", higher_is_better=False)
    r = mre.compare({"Ridge": mre.walk_forward(x, ret, "ridge", horizon=h, min_train=250)}, ret, kind="return")
    assert r.loc["Ridge", "Spearman"] > 0.2


def test_compare_panel_ic():
    rng = np.random.default_rng(5)
    idx = pd.MultiIndex.from_product([pd.bdate_range("2024-01-01", periods=40), [f"S{i}" for i in range(30)]])
    f = pd.Series(rng.standard_normal(len(idx)), idx)
    y = 0.5 * f + pd.Series(rng.standard_normal(len(idx)), idx)
    t = mre.compare({"f": f}, y, kind="return")
    assert t.loc["f", "日数"] == 40 and t.loc["f", "IC均值"] > 0.2 and t.loc["f", "NW_t"] > 5


# ---------- 试验预算与登记表新列 ----------

def test_budget_enforced_and_logged(tmp_path):
    reg, bud = tmp_path / "reg.csv", tmp_path / "budgets.csv"
    with pytest.raises(ValueError):
        rp.set_budget("族", 2, hypothesis=" ", path=bud)
    rp.set_budget("族", 2, hypothesis="暗池异常 Z 分数预测 5 日超额收益", path=bud)
    kw = dict(family="族", study="s", phase="发现期", start="2010-01-01", end="2020-12-31", n=100, mean=0.01,
              nw_t=2.0, horizon="5", path=reg)
    rp.register(factor="A", seed=7, data_sha="abc", hypothesis="h", **kw)
    rp.register(factor="B", **kw)
    rp.register(factor="A", **{**kw, "phase": "验证期", "start": "2021-01-01", "end": "2025-06-30"})  # 同一变体不另算
    with pytest.raises(rp.BudgetExceeded):
        rp.register(factor="C", **kw)
    rp.set_budget("族", 3, hypothesis="同上", note="加一个变体：理由", path=bud)
    rp.register(factor="C", failure="数据不足", **kw)
    st = rp.budget_status("族", reg, bud)
    assert st["预算"] == 3 and st["已用"] == 3 and st["剩余"] == 0
    r = rp.load(reg)
    assert str(r["种子"].iloc[0]) == "7" and r["数据快照"].iloc[0] == "abc" and r["失败原因"].iloc[-1] == "数据不足"


def test_migrate_adds_columns_keeps_values(tmp_path):
    reg = tmp_path / "reg.csv"
    old = rp.FIELDS[: rp.FIELDS.index("备注") + 1]
    reg.write_text(",".join(old) + "\n" + ",".join(["2026-01-01T00:00:00Z", "x", "族", "s", "A", "", "", "1",
                                                     "发现期", "2010-01-01", "2020-12-31", "10",
                                                     "0.0046033509074689906", "1.5", "0.13", "False", ""]) + "\n",
                   encoding="utf-8")
    assert rp.migrate(reg) and not rp.migrate(reg)
    text = reg.read_text(encoding="utf-8")
    assert "0.0046033509074689906" in text and text.splitlines()[0].endswith("失败原因")
    rp.register(family="族", study="s", factor="B", phase="发现期", start="2010-01-01", end="2020-12-31",
                n=5, mean=0.0, nw_t=0.0, path=reg)
    assert len(rp.load(reg)) == 2
