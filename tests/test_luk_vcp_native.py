import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


def module():
    path = Path(__file__).resolve().parents[1] / "examples/45_luk_vcp_native.py"
    spec = importlib.util.spec_from_file_location("luk_vcp_native", path)
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    return study


def test_entry_day_low_only_updates_stop_after_the_close():
    study = module()
    o = np.array([100., 101., 100., 110.])
    l = np.array([99., 99., 96., 109.])
    c = np.array([100., 100., 97., 111.])
    trail = np.zeros(4)
    when, result = study.simulate(o, l, c, trail, 0, 5.)
    assert when == 2
    assert result < -.4
    assert study.simulate(o, np.array([99., 95., 96., 109.]), c, trail, 0, 5.)[0] == 1


def test_market_gate_does_not_use_later_breadth_or_panic_recovery():
    study = module()
    idx = pd.bdate_range("2022-01-01", periods=50)
    spy = pd.Series(10, index=idx)
    breadth = pd.Series([.36] * 34 + [.55] * 16, index=idx)
    ratio = pd.Series([1.2] * 34 + [.8] * 16, index=idx)
    states = study.environments(spy, breadth, ratio)
    assert not states["C_panic_recovery"].iloc[:34].any()
    assert not states["D_breadth_recovery"].iloc[:34].any()
    assert states["C_panic_recovery"].iloc[34] and states["D_breadth_recovery"].iloc[34]


def test_fixed_20_exits_after_20_open_to_open_sessions():
    study = module()
    o = np.arange(100., 140.)
    low, close, trail = o - .25, o - .10, np.zeros(len(o))
    when, _ = study.simulate(o, low, close, trail, 0, 5., fixed=True)
    assert when == 21  # next session open after 20 open-to-open returns


def test_random_control_excludes_same_day_treated_ticker(monkeypatch):
    study = module()
    sessions = pd.bdate_range("2019-01-01", periods=400)
    symbols = ["AAA", "BBB", "CCC"]
    close = pd.DataFrame({t: 100 + np.arange(len(sessions)) * (j + 1) * .02
                          for j, t in enumerate(symbols)}, index=sessions)
    prices = {"Open": close, "High": close + 1, "Low": close - 1, "Close": close,
              "Volume": pd.DataFrame(100_000., index=sessions, columns=symbols)}
    false = pd.DataFrame(False, index=sessions, columns=symbols)
    breakout = false.copy()
    breakout.loc[sessions[100], "AAA"] = True
    monkeypatch.setattr(study.scanners, "luk_signals", lambda _: {
        "突破": breakout, "EP跳空": false, "回踩收回": false
    })
    monkeypatch.setattr(study.scanners, "vcp_signals", lambda _: {"VCP突破": false})
    monkeypatch.setattr(study.scanners, "ema", lambda frame, n: frame.ewm(span=n, adjust=False).mean())
    result = study.compare(prices, pd.DataFrame(True, index=sessions, columns=symbols),
                           {"A_all": pd.Series(True, index=sessions)})
    assert len(result) == 2  # one signal x EMA and fixed-20
    assert result.ticker.eq("AAA").all()
    assert not result.control.eq("AAA").any()
