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
