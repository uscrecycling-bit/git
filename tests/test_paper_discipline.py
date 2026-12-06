import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pp", ROOT / "scripts" / "paper_portfolio.py")
pp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pp)


def _bars(close):
    idx = pd.bdate_range("2025-01-01", periods=len(close))
    return pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close, "Volume": 1}, index=idx)


def _setup(monkeypatch, tmp_path, spy_up=True):
    n = 260
    spy = _bars(np.linspace(100, 200, n) if spy_up else np.linspace(200, 100, n))
    rng = np.random.default_rng(0)
    a = _bars(100 * np.cumprod(1 + rng.normal(0, 0.01, n)))
    monkeypatch.setattr(pp, "bars", lambda t: {"SPY": spy, "AAA": a}[t])
    monkeypatch.setattr(pp, "D", tmp_path)
    empty = pd.DataFrame(columns=["日期", "代码", "动作", "股数", "价格", "原因"])
    return spy, a, empty


def test_open_below_stop_cancels(monkeypatch, tmp_path):
    spy, a, tr = _setup(monkeypatch, tmp_path)
    n, why = pp.size_order("AAA", 100, 90.0, 95.0, spy.index[-1], tr, spy)
    assert n == 0 and "作废" in why


def test_risk_and_position_caps(monkeypatch, tmp_path):
    spy, a, tr = _setup(monkeypatch, tmp_path)
    # 1% 风险 = 10,000；每股风险 1 → 10,000 股；但单只 10% = 100,000 / 100 = 1,000 股
    n, why = pp.size_order("AAA", 50_000, 100.0, 99.0, spy.index[-1], tr, spy)
    assert n == 1000 and "10%" in why
    # 每股风险 50 → 200 股
    n, _ = pp.size_order("AAA", 5_000, 100.0, 50.0, spy.index[-1], tr, spy)
    assert n == 200


def test_below_200dma_caps_total(monkeypatch, tmp_path):
    spy, a, tr = _setup(monkeypatch, tmp_path, spy_up=False)
    n, _ = pp.size_order("AAA", 500, 100.0, 90.0, spy.index[-1], tr, spy)
    assert n == 500  # 5 万 < 50% 上限
