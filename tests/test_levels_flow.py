import numpy as np
import pandas as pd

from quant_lab import flow_signals as fs
from quant_lab import levels as lv


def _ohlcv(n=300, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2022-01-01", periods=n)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * 0.99, "Close": c,
                         "Volume": rng.integers(1e6, 2e6, n).astype(float)}, idx)


def test_vwap_profile_cluster():
    d = _ohlcv()
    v = lv.anchored_vwap(d, d.index[0])
    assert d["Low"].min() < v < d["High"].max()
    prof = lv.volume_profile(d.iloc[-60:])
    assert abs(prof.sum() - d["Volume"].iloc[-60:].sum()) / prof.sum() < 1e-9
    hv, _ = lv.hvn_lvn(prof)
    assert len(hv) >= 1
    cl = lv.cluster_levels([(100, "a", 1), (100.5, "b", 1), (110, "c", 2)], spot=105)
    assert len(cl) == 2 and cl.iloc[0]["分数"] == 2


def test_option_levels_walls_and_cleaning():
    spot = 100.0
    opt = pd.DataFrame({
        "type": ["call", "call", "put", "put", "call"],
        "strike": [110, 120, 90, 80, 5000],
        "openInterest": [5000, 1000, 4000, 9000, 99999],
        "impliedVolatility": [0.5, 0.5, 0.5, 0.5, 0.5],
        "dte": [10, 10, 10, 10, 10],
    })
    o, issue = lv.clean_options(opt, spot)
    assert 5000 not in o["strike"].values and issue == ""
    ol = lv.option_levels(o, spot)
    assert ol["call_wall"] == 110 and ol["put_wall"] == 80
    assert "gex_total" in ol


def test_flow_features_and_panel():
    d = _ohlcv(400)
    d.iloc[-1, d.columns.get_loc("Volume")] = 1e8
    d.iloc[-1, d.columns.get_loc("Close")] = d["Close"].iloc[-2] * 1.05
    d.iloc[-1, d.columns.get_loc("High")] = d["Close"].iloc[-1]
    f = fs.daily_flow_features(d)
    assert bool(f["吸筹日"].iloc[-1])
    closes = pd.DataFrame({"A": d["Close"], "B": d["Close"] * 1.0001})
    sig = {"吸筹日": pd.DataFrame({"A": f["吸筹日"], "B": f["吸筹日"]})}
    sig["x"] = pd.DataFrame(True, closes.index, closes.columns)
    res = fs.panel_event_returns(closes, sig, horizons=(5,))
    assert "平均超额" in res.columns
