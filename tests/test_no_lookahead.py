"""统一回测标准的自动测试（ChatGPT 审查要求）：未来数据变化不影响历史信号；成本对称；复利与仓位漂移；样本隔离。"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from quant_lab import backtest_utils as bu
from quant_lab import scanners as sc

ROOT = Path(__file__).resolve().parents[1]


def _panel(seed=0, n=320, k=25):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=n)
    cols = [f"S{i}" for i in range(k)]
    c = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.001, 0.025, (n, k)), axis=0)), idx, cols)
    o = c.shift(1).fillna(c)
    return {"Open": o, "High": np.maximum(o, c) * 1.02, "Low": np.minimum(o, c) * 0.98, "Close": c,
            "Volume": pd.DataFrame(rng.uniform(5e5, 2e6, (n, k)), idx, cols)}


def _perturb_future(px, t):
    out = {}
    rng = np.random.default_rng(99)
    for k, v in px.items():
        v = v.copy()
        v.iloc[t + 1:] = v.iloc[t + 1:] * rng.uniform(0.5, 1.5, v.iloc[t + 1:].shape)
        out[k] = v
    return out


def test_luk_and_vcp_signals_ignore_future():
    px = _panel()
    t = 250
    a, b = sc.luk_signals(px), sc.luk_signals(_perturb_future(px, t))
    for k in ("突破", "EP跳空", "回踩收回", "leader"):
        pd.testing.assert_frame_equal(a[k].iloc[: t + 1], b[k].iloc[: t + 1])
    va, vb = sc.vcp_signals(px), sc.vcp_signals(_perturb_future(px, t))
    pd.testing.assert_frame_equal(va["VCP突破"].iloc[: t + 1], vb["VCP突破"].iloc[: t + 1])


def _load29():
    spec = importlib.util.spec_from_file_location("m29", ROOT / "examples" / "29_allocation_fair.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_allocation_cost_symmetry_and_drift():
    m = _load29()
    idx = pd.bdate_range("2024-01-01", periods=40)
    c = pd.Series(100.0, idx)
    o = c.copy()
    bill = pd.Series(0.0001, idx)
    r0 = m.run(pd.Series(0.0, idx), o, c, bill, "monthly")
    assert abs((1 + r0).prod() - (1.0001 ** 39)) < 1e-9          # 0 仓位：只有现金利息、不扣成本
    r1 = m.run(pd.Series(1.0, idx), o, c, bill, "monthly")
    assert abs((1 + r1).prod() - (1 - 0.001)) < 1e-5              # 价格不变、满仓：只扣一次买入成本（成本从现金里扣，现金为负会少量计息）
    c2 = pd.Series(np.r_[100.0, np.full(39, 200.0)], idx)
    o2 = pd.Series(np.r_[100.0, 100.0, np.full(38, 200.0)], idx)
    r5 = m.run(pd.Series(0.5, idx), o2, c2, pd.Series(0.0, idx), "signal")
    # 50% 仓位、价格翻倍后不调仓：仓位漂移到 2/3，总资产 ≈ 1.5（扣一次成本）
    assert abs((1 + r5).prod() - (0.5 * 0.999 * 2 + 0.5 - 0.0005 + 0.0005 * 0)) < 2e-3


def test_sample_isolation():
    d = pd.date_range("2019-03-31", periods=12, freq="QE")
    disc, val = bu.split_cohorts(d, 12, pd.Timestamp("2021-01-01"))
    assert not (disc & val).any()
    assert all((d[disc] + pd.DateOffset(months=12)) <= pd.Timestamp("2021-01-01"))
