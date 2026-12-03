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
