import numpy as np
import pandas as pd

from quant_lab import thetadata as td


def test_implied_vol_roundtrip():
    for right in ("C", "P"):
        p = td.bs_price(100, 95, 0.1, 0.04, 0.35, right)
        assert abs(td.implied_vol(p, 100, 95, 0.1, 0.04, right) - 0.35) < 1e-3


def test_parse_csv_and_json():
    assert td._parse("a,b\n1,2\n").iloc[0, 1] == 2
    assert td._parse('{"response":[{"a":1}]}').iloc[0, 0] == 1


def _chain(spot=100.0, day=pd.Timestamp("2024-01-05"), call_iv=0.30, put_iv=0.30, skew=0.08):
    rows, oi = [], []
    exp = day + pd.Timedelta(days=30)
    T = 30 / 365
    for k in np.arange(70, 131, 5.0):
        for right in ("C", "P"):
            iv = (call_iv if right == "C" else put_iv) + (skew * max(0, 1 - k / spot) * 10 if right == "P" else 0)
            p = td.bs_price(spot, k, T, 0.04, iv, right)
            rows.append({"expiration": exp, "strike": k, "right": right, "bid": p * 0.99, "ask": p * 1.01, "close": p, "volume": 100})
            oi.append({"expiration": exp, "strike": k, "right": right, "oi": 1000 if right == "C" else 500})
    return pd.DataFrame(rows), pd.DataFrame(oi), spot, day


def test_chain_features_signs():
    ch, oi, s, d = _chain(call_iv=0.35, put_iv=0.30, skew=0.2)
    f = td.chain_features(ch, oi, s, d)
    assert f["IV价差"] > 0.02 and f["偏斜"] > 0.02
    assert abs(f["PC_OI"] - 0.5) < 1e-9 and f["GEX"] > 0
