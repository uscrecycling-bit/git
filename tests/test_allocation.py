import numpy as np
import pandas as pd

from quant_lab import allocation as al


def _inputs(trend_up=True, liq_up=True, ratio_path=None):
    idx = pd.bdate_range("2025-01-01", periods=300)
    spy = pd.Series(np.linspace(100, 130 if trend_up else 70, 300), idx)
    w = pd.date_range("2024-06-05", periods=60, freq="W-WED")
    nl = pd.Series(np.linspace(5000, 5200 if liq_up else 4800, 60), w)
    vix = pd.Series(20.0, idx)
    ratio = pd.Series(0.9, idx)
    if ratio_path is not None:
        ratio.iloc[-len(ratio_path):] = ratio_path
    return spy, nl, vix, vix / ratio


def test_attack_neutral_defense():
    assert al.stance(*_inputs(True, True))["档位"] == "进攻"
    assert al.stance(*_inputs(True, False))["股票仓位上限"] == 0.6
    assert al.stance(*_inputs(False, False))["档位"] == "防守"


def test_panic_adjustments():
    s = al.stance(*_inputs(False, False, [1.1, 1.08, 1.0, 0.97, 0.93]))
    assert s["恐慌退潮"] and abs(s["股票仓位上限"] - 0.2) < 1e-9   # 只提示，不加仓
    s2 = al.stance(*_inputs(True, True, [1.1]))
    assert s2["倒挂中"] and abs(s2["股票仓位上限"] - 1.0) < 1e-9   # 风控候选，不自动减
