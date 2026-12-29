import numpy as np
import pandas as pd
from quant_lab.mre.incremental_information import incremental_ic


def frame(x):
    return pd.DataFrame([x], index=["2026-12-25"])


def test_duplicate_factor():
    x = frame(np.arange(40))
    r = incremental_ic(x, {"duplicate": x}, x).iloc[0]
    assert r.status == "redundant"
    assert np.isnan(r.partial_ic)


def test_no_controls():
    x = frame(np.arange(40))
    r = incremental_ic(x, {}, -x).iloc[0]
    assert r.status == "ok"
    assert np.isclose(r.partial_ic, -1)


def test_missing_not_neutral():
    x = frame(np.arange(40, dtype=float))
    y = x.copy()
    y.iloc[0, :20] = np.nan
    r = incremental_ic(x, {}, y).iloc[0]
    assert r.n == 20 and r.coverage == .5
    assert r.status == "insufficient"


def test_rank_deficient_controls():
    rng = np.random.default_rng(42)
    x, c = frame(rng.normal(size=100)), frame(rng.normal(size=100))
    r = incremental_ic(x, {"c": c, "duplicate": c}, x).iloc[0]
    assert r.control_rank == 1
    assert np.isclose(r.partial_ic, 1)


def test_constant():
    x = frame(np.ones(40))
    assert incremental_ic(x, {}, x).iloc[0].status == "constant"
