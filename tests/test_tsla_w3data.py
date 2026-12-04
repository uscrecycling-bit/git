import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


def _mod():
    spec = importlib.util.spec_from_file_location("e41", Path(__file__).resolve().parents[1] / "examples" / "41_tsla_w3data.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_fg_series_no_lookahead_and_range():
    m = _mod()
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2015-01-01", periods=600)
    d = pd.DataFrame({"Close": 100 * np.exp(np.cumsum(rng.normal(0, 0.03, 600))),
                      "Volume": rng.uniform(1e6, 2e6, 600)}, index=idx)
    a = m.fg_series(d)
    d2 = d.copy(); d2.iloc[400:] *= 3
    b = m.fg_series(d2)
    pd.testing.assert_series_equal(a.iloc[:400], b.iloc[:400])
    assert a.dropna().between(0, 100).all()
