import numpy as np
import pandas as pd

from quant_lab import level_test as lt


def test_events_resistance_and_support():
    c = np.array([90, 90, 90, 90, 90, 99.5, 98, 97, 96, 95, 94, 93, 92, 91, 90, 89], float)
    L = np.full(len(c), 100.0)
    n, b, _ = lt._events(c, L, "res", horizon=10, look=5)
    assert n == 1 and b == 0
    c2 = c.copy(); c2[8] = 102
    n, b, _ = lt._events(c2, L, "res", horizon=10, look=5)
    assert n == 1 and b == 1


def test_stock_runs():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2018-01-01", periods=600)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, 600)))
    d = pd.DataFrame({"Close": c, "High": c * 1.01, "Low": c * 0.99, "Volume": 1e6}, idx)
    rows = pd.DataFrame(lt.test_stock(d)).assign(股票="X")
    s = lt.summarize(pd.concat([rows, rows.assign(股票="Y")]))
    assert {"真价位突破率", "假价位突破率"} <= set(s.columns)
