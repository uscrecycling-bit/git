import numpy as np
import pandas as pd

from quant_lab import plans as pl


def _df(closes, vol_last=1.0, open_last=None, low_last=None):
    idx = pd.bdate_range("2024-01-01", periods=len(closes))
    c = pd.Series(closes, index=idx, dtype=float)
    o = c.shift().fillna(c.iloc[0])
    if open_last is not None:
        o.iloc[-1] = open_last
    lo = np.minimum(o, c) - 0.5
    if low_last is not None:
        lo.iloc[-1] = low_last
    v = pd.Series(1e6, index=idx)
    v.iloc[-1] = 1e6 * vol_last
    return pd.DataFrame({"Open": o, "High": np.maximum(o, c) + 0.5, "Low": lo, "Close": c, "Volume": v})


def test_breakout_needs_volume():
    base = list(np.linspace(140, 158, 60)) + [163]
    plan = {"代码": "X", "类型": "突破", "入场上沿": 161, "止损": 150, "单笔风险%": 1}
    weak = pl.evaluate(plan, pl.tech_state(_df(base, vol_last=1.0)))
    strong = pl.evaluate(plan, pl.tech_state(_df(base, vol_last=2.0)))
    assert weak["信号"] == "突破待放量"
    assert strong["信号"] == "买入信号"
    assert 0 < strong["建议仓位%"] <= 25
    gated = pl.evaluate(plan, pl.tech_state(_df(base, vol_last=2.0)), gate=0.5)
    assert np.isclose(gated["建议仓位%"], strong["建议仓位%"] / 2, atol=0.1)


def test_pullback_waits_for_confirmation_and_stop_overrides():
    down = list(np.linspace(170, 141, 60))
    plan = {"代码": "X", "类型": "回踩", "入场下沿": 130, "入场上沿": 140, "止损": 122, "单笔风险%": 1}
    wait = pl.evaluate(plan, pl.tech_state(_df(down + [138], open_last=139.5, low_last=137.5)))
    assert wait["信号"] == "进入区间，等确认"
    hammer = pl.evaluate(plan, pl.tech_state(_df(down + [139], open_last=137, low_last=131)))
    assert hammer["信号"] == "买入信号"
    stop = pl.evaluate(plan, pl.tech_state(_df(down + [120])))
    assert stop["信号"] == "止损/失效"


def test_targets_trigger_trim():
    up = list(np.linspace(150, 171, 61))
    plan = {"代码": "X", "类型": "突破", "入场上沿": 161, "止损": 150, "目标1": 170, "目标2": 185}
    assert pl.evaluate(plan, pl.tech_state(_df(up)))["信号"] == "减仓（目标1）"


def test_state_uses_only_past():
    closes = list(np.linspace(100, 120, 80))
    a = pl.tech_state(_df(closes)[:70])
    b = pl.tech_state(_df(closes[:70] + [999] * 10)[:70])
    assert a == b or all((a[k] == b[k]) or (pd.isna(a[k]) and pd.isna(b[k])) for k in a)


def test_w3data_fear_score_range():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("w3s", Path(__file__).resolve().parents[1] / "scripts" / "w3data_signals.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2023-01-02", periods=300)
    c = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.02, (300, 30)), axis=0)), index=idx,
                     columns=[f"S{i}" for i in range(30)])
    fg = m.fear_score(c)
    assert fg.between(0, 100).all() and len(fg) == 30
