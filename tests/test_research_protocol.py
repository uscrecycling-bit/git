import numpy as np
import pandas as pd
import pytest

from quant_lab import research_protocol as rp
from quant_lab.mre.multitest import bh_fdr, bonferroni, holm


def test_multitest_known_values():
    p = [0.01, 0.04, 0.03, 0.005, np.nan]
    assert np.allclose(bonferroni(p)[:4], [0.04, 0.16, 0.12, 0.02])
    assert np.allclose(holm(p)[:4], [0.03, 0.06, 0.06, 0.02])          # statsmodels multipletests('holm')
    assert np.allclose(bh_fdr(p)[:4], [0.02, 0.04, 0.04, 0.02])        # statsmodels multipletests('fdr_bh')
    assert np.isnan(holm(p)[4])


def test_sealed_window_raises_and_final_review_allowed():
    rp.check_window("2025-06-30")
    with pytest.raises(rp.SealedDataError):
        rp.check_window("2025-07-01")
    rp.check_window("2026-01-01", final_review=True)
    s = pd.Series(1, index=pd.bdate_range("2025-06-25", "2025-07-08"))
    assert rp.truncate(s).index.max() < rp.SEAL_START


def test_registry_appends_and_adjusts(tmp_path):
    path = tmp_path / "reg.csv"
    for i, (fac, t) in enumerate([("A", 4.0), ("B", 1.0), ("C", 0.5)]):
        rp.register(family="测试族", study="s", factor=fac, phase="发现期", start="2010-01-01", end="2020-12-31",
                    n=100, mean=0.01, nw_t=3.0, horizon="20", path=path)
        rp.register(family="测试族", study="s", factor=fac, phase="验证期", start="2021-01-01", end="2025-06-30",
                    n=50, mean=0.01, nw_t=t, horizon="20", path=path)
    r = rp.load(path)
    assert len(r) == 6                                             # 只追加
    adj = rp.adjusted(path)
    assert (adj["holm_族内"] >= adj["p"]).all()
    ok = rp.promotable(path)
    assert list(ok["因子"]) == ["A"]                               # 只有 t=4 的在族内校正后仍 < 0.01
    rp.register(family="测试族", study="s", factor="A", phase="验证期", start="2021-01-01", end="2026-01-01",
                n=60, mean=0.01, nw_t=5.0, horizon="20", path=path, note="晋级评审")
    assert bool(rp.load(path)["触碰封存段"].iloc[-1]) is True


def test_duplicate_runs_not_double_counted(tmp_path):
    path = tmp_path / "reg.csv"
    kw = dict(family="族", study="s", factor="A", phase="验证期", start="2021-01-01", end="2025-06-30",
              n=50, mean=0.01, nw_t=3.0, horizon="1个月", universe="池", path=path, skip_duplicate=True)
    assert rp.register(**kw) is not None
    assert rp.register(**kw) is None                       # 数据没变：不重复登记
    assert rp.register(**{**kw, "mean": 0.02}) is not None   # 结果变了：是新的检验
    assert len(rp.load(path)) == 2


def test_seal_review_once(tmp_path):
    path = tmp_path / "reg.csv"
    base = dict(family="族", study="s", horizon="1个月", path=path)
    rp.register(factor="A", phase="发现期", start="2010-01-01", end="2020-12-31", n=100, mean=0.02, nw_t=4.0, **base)
    rp.register(factor="A", phase="验证期", start="2021-01-01", end="2025-06-30", n=50, mean=0.02, nw_t=4.0, **base)
    pend = rp.pending_seal_reviews(path)
    assert list(pend["因子"]) == ["A"]
    assert "等待复核：1 条" in rp.seal_report(path)
    rp.register(factor="A", phase="封存段", start=rp.SEAL_START, end="2026-11-30", n=16, mean=0.01, nw_t=1.2, **base)
    assert rp.pending_seal_reviews(path).empty               # 只复核一次
    rev = rp.seal_reviews(path)
    assert bool(rev["三段同号"].iloc[0]) and bool(rev["触碰封存段"].iloc[0])
    md = rp.seal_report(path)
    assert "✅" in md and "n < 30" in md and "等待复核：0 条" in md
    assert list(rp.promotable(path)["因子"]) == ["A"]         # 封存段登记不影响晋级资格判断


def test_variants_with_different_params_are_separate(tmp_path):
    path = tmp_path / "reg.csv"
    for v, t in (("V1", 5.0), ("V2", 0.3)):
        rp.register(family="族", study="s", factor="F", params=v, phase="发现期", start="2010-01-01",
                    end="2020-12-31", n=100, mean=-0.02, nw_t=-4.0, horizon="20日", path=path)
        rp.register(family="族", study="s", factor="F", params=v, phase="验证期", start="2021-01-01",
                    end="2025-06-30", n=100, mean=-0.02, nw_t=-t, horizon="20日", path=path)
    ok = rp.promotable(path)
    assert list(ok["参数"]) == ["V1"]
