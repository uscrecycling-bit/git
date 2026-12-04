import numpy as np
import pandas as pd

from quant_lab import forecast as fc


def _spy(n=1400, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-01", periods=n)
    c = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, n))), index=idx)
    o = c.shift().fillna(c.iloc[0]) * (1 + rng.normal(0, 0.002, n))
    return pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.003, "Low": np.minimum(o, c) * 0.997, "Close": c}), \
        pd.Series(np.clip(18 + np.cumsum(rng.normal(0, 0.6, n)), 9, 60), index=idx)


def test_features_do_not_use_future():
    spy, vix = _spy()
    a = fc.features(spy, vix)
    t = spy.index[1000]
    spy2, vix2 = spy.copy(), vix.copy()
    spy2.loc[spy2.index > t] *= 0.3
    vix2[vix2.index > t] = 80
    b = fc.features(spy2, vix2)
    pd.testing.assert_frame_equal(a.loc[:t], b.loc[:t])


def test_labels_start_next_open():
    spy, _ = _spy()
    y = fc.labels(spy)
    t = 100
    exp = float(spy["Open"].iloc[t + 21] / spy["Open"].iloc[t + 1] - 1)
    assert abs(y["收益20"].iloc[t] - exp) < 1e-12
    assert y["上涨20"].iloc[-1] != y["上涨20"].iloc[-1]  # 最后几天标签未到期 → NaN


def test_walk_forward_trains_only_on_matured_labels():
    spy, vix = _spy()
    f, y = fc.features(spy, vix), fc.labels(spy)
    p, cols = fc.walk_forward(f, y, start="2014-01-01")
    assert len(p) > 100 and p["预测上涨20"].between(0, 1).all()
    assert 0 <= fc.auc(p["预测上涨20"], p["上涨20"]) <= 1
