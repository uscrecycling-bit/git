import numpy as np
import pandas as pd

from quant_lab import alpaca_options as ao


def test_implied_vol_roundtrip():
    for call in (True, False):
        p = ao.bs_price(100, 105, 30 / 365, 0.45, call)
        assert abs(ao.implied_vol(p, 100, 105, 30 / 365, call) - 0.45) < 1e-4
    assert np.isnan(ao.implied_vol(0.0, 100, 100, 0.1, True))


def test_daily_features_pc_iv_skew():
    day = pd.Timestamp("2025-01-02")
    exp = day + pd.Timedelta(days=30)
    S, T, sig = 100.0, 30 / 365, 0.5
    chain = pd.DataFrame([
        {"symbol": "C100", "type": "call", "strike": 100.0, "expiration": exp},
        {"symbol": "P100", "type": "put", "strike": 100.0, "expiration": exp},
        {"symbol": "P90", "type": "put", "strike": 90.0, "expiration": exp},
        {"symbol": "C110", "type": "call", "strike": 110.0, "expiration": exp},
        {"symbol": "FAR", "type": "put", "strike": 50.0, "expiration": exp},
    ])
    px = {"C100": ao.bs_price(S, 100, T, sig, True), "P100": ao.bs_price(S, 100, T, sig, False),
          "P90": ao.bs_price(S, 90, T, 0.6, False), "C110": ao.bs_price(S, 110, T, 0.45, True), "FAR": 0.05}
    vol = {"C100": 1000, "P100": 500, "P90": 300, "C110": 200, "FAR": 9999}
    bars = pd.DataFrame([{"symbol": k, "date": day, "close": v, "volume": vol[k], "vwap": v} for k, v in px.items()])
    f = ao.daily_features(chain, bars, pd.Series({day: S}))
    r = f.loc[day]
    assert r["看涨成交"] == 1200 and r["看跌成交"] == 800  # 远虚值 FAR 不计入
    assert abs(r["ATM_IV"] - 0.5) < 1e-3
    assert abs(r["偏度"] - 0.15) < 1e-3


def test_flag_unusual_volume_vs_oi():
    day = pd.Timestamp("2025-01-02")
    exp = day + pd.Timedelta(days=10)
    chain = pd.DataFrame([
        {"symbol": "A", "type": "call", "strike": 110.0, "expiration": exp, "oi": 200},     # 新开仓：量 5000 ≫ 仓 200
        {"symbol": "B", "type": "call", "strike": 100.0, "expiration": exp, "oi": 50000},   # 量大但仓更大：不算异常
        {"symbol": "C", "type": "put", "strike": 90.0, "expiration": exp, "oi": 100},       # 金额太小
    ])
    bars = pd.DataFrame([
        {"symbol": "A", "date": day, "close": 2.0, "volume": 5000, "vwap": 2.0},
        {"symbol": "B", "date": day, "close": 5.0, "volume": 8000, "vwap": 5.0},
        {"symbol": "C", "date": day, "close": 0.05, "volume": 3000, "vwap": 0.05},
    ])
    hit = ao.flag_unusual(bars, chain, 100.0)
    assert list(hit["symbol"]) == ["A"]
    assert abs(hit["虚实"].iloc[0] - 0.10) < 1e-9 and hit["金额"].iloc[0] == 1_000_000


def test_flag_unusual_skips_expiring_contracts():
    day = pd.Timestamp("2025-01-02")
    chain = pd.DataFrame([{"symbol": "Z", "type": "call", "strike": 100.0, "expiration": day, "oi": 10}])
    bars = pd.DataFrame([{"symbol": "Z", "date": day, "close": 1.0, "volume": 90000, "vwap": 1.0}])
    assert ao.flag_unusual(bars, chain, 100.0).empty
