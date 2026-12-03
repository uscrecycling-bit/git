import numpy as np
import pandas as pd

from quant_lab import scanners as sc


def _panel(n=200, k=30, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2025-01-01", periods=n)
    cols = [f"S{i}" for i in range(k)]
    drift = np.linspace(-0.001, 0.004, k)
    c = pd.DataFrame(100 * np.exp(np.cumsum(drift + rng.normal(0, 0.03, (n, k)), axis=0)), idx, cols)
    o = c.shift(1).fillna(c)
    h, l = np.maximum(o, c) * 1.03, np.minimum(o, c) * 0.97
    v = pd.DataFrame(1e6, idx, cols)
    return {"Open": o, "High": h, "Low": l, "Close": c, "Volume": v}


def test_luk_ep_and_breakout():
    px = _panel()
    t = "S29"
    for k in ("Open", "High", "Low", "Close", "Volume"):
        px[k] = px[k].copy()
    prev = px["Close"][t].iloc[-2]
    px["Open"].iloc[-1, -1] = prev * 1.12
    px["Close"].iloc[-1, -1] = prev * 1.18
    px["High"].iloc[-1, -1] = prev * 1.19
    px["Low"].iloc[-1, -1] = prev * 1.11
    px["Volume"].iloc[-1, -1] = 5e6
    spy = px["Close"].mean(axis=1)
    sig, mk = sc.luk_scan(px, spy)
    assert ((sig["代码"] == t) & (sig["形态"] == "EP跳空")).any()
    r = sig[sig["代码"] == t].iloc[0]
    assert abs(r["止损幅度"] - (1.18 / 1.11 - 1)) < 1e-9
    assert "领涨股数" in mk


def test_gamma_breakout_through_wall():
    spot, prev = 105.0, 98.0
    rows = []
    for k in np.arange(80, 131, 5.0):
        rows.append({"type": "call", "strike": k, "openInterest": 20000 if k == 100 else 1000, "volume": 3000 if k > spot else 100,
                     "impliedVolatility": 0.5, "dte": 10})
        rows.append({"type": "put", "strike": k, "openInterest": 800, "volume": 500, "impliedVolatility": 0.5, "dte": 10})
    m = sc.gamma_metrics(pd.DataFrame(rows), spot, prev)
    assert m["突破call墙"] and "100" in m["突破的行权价"]
    score, why = sc.gamma_score(m, 0.07, 2.0)
    assert score >= 3 and any("放量上涨" in w for w in why)


def test_watchlist(tmp_path):
    p = tmp_path / "w.txt"
    p.write_text("# x\naapl\nTSLA # y\n\nAAPL\n", encoding="utf-8")
    assert sc.read_watchlist(p) == ["AAPL", "TSLA"]


def test_vcp_runs_and_flags_breakout():
    n = 320
    idx = pd.bdate_range("2024-01-01", periods=n)
    base = np.r_[np.linspace(50, 100, 240), np.full(n - 240, 100.0)]
    amp = np.r_[np.full(260, 0.10), np.full(20, 0.06), np.full(n - 281, 0.03), [0.03]]
    c = pd.Series(base, idx)
    h = c * (1 + amp / 2)
    l = c * (1 - amp / 2)
    v = pd.Series(1e6, idx); v.iloc[-11:-1] = 5e5; v.iloc[-1] = 3e6
    c.iloc[-1] = 106; h.iloc[-1] = 107; l.iloc[-1] = 101
    other = pd.Series(np.linspace(50, 40, n), idx)
    px = {k: pd.DataFrame({"A": s, "B": other}) for k, s in (("High", h), ("Low", l), ("Close", c), ("Volume", v))}
    V = sc.vcp_signals(px, rs_min=0.5)
    assert bool(V["VCP突破"]["A"].iloc[-1])


def test_trade_outcome_states():
    idx = pd.bdate_range("2024-01-01", periods=6)
    s = lambda v: pd.Series(v, idx, dtype=float)  # noqa: E731
    o, l, c = s([10, 10.5, 11, 12, 12, 11]), s([9.5, 10.2, 10.8, 11.8, 11.0, 10.5]), s([10.2, 10.8, 11.8, 12.2, 11.1, 10.8])
    tr = s([10, 10.3, 10.6, 11.0, 11.5, 11.4])
    r = sc.trade_outcome(o, l, c, tr, idx[1], 10.2)
    assert r["状态"] == "跌破均线出场" and r["卖出"] == 11
    r2 = sc.trade_outcome(o, l, c, s([0] * 6), idx[1], 10.2)
    assert r2["状态"] == "持有中" and abs(r2["R"] + 0.25) < 1e-9
    assert sc.trade_outcome(o, l, c, tr, idx[5], 10.2)["状态"] == "待买入"
