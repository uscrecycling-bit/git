import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import kline_patterns as k  # noqa: E402


def _df(seed=0, n=400):
    r = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(r.normal(0, .02, n)))
    o = c * (1 + r.normal(0, .01, n))
    return pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.01, "Low": np.minimum(o, c) * .99,
                         "Close": c, "Volume": r.integers(1_000_000, 2_000_000, n)}, index=pd.bdate_range("2020-01-01", periods=n))


def test_no_lookahead():
    a = _df()
    a = a.astype(float)
    b = a.copy()
    b.iloc[300:] *= 1.5  # 改动未来
    pa, pb = k.patterns(a).iloc[:300], k.patterns(b).iloc[:300]
    assert pa.equals(pb)
    assert k.context(a).iloc[:300].equals(k.context(b).iloc[:300])


def test_random_walk_has_no_edge():
    rows = sum((k.evaluate(_df(s, 1200), "X") for s in range(5)), [])
    r = pd.DataFrame(rows).dropna(subset=["收益"])
    assert abs(r["收益"].mean()) < 0.01
