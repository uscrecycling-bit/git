import numpy as np
import pandas as pd

from quant_lab import elliott as ew


def frame(close):
    idx = pd.date_range("2024-01-01", periods=len(close), freq="B")
    c = pd.Series(close, idx, dtype=float)
    return pd.DataFrame({"Open": c, "High": c + 0.5, "Low": c - 0.5, "Close": c})


def impulse():
    legs = [(100, 120, 20), (120, 110, 10), (110, 150, 25), (150, 138, 10), (138, 160, 15)]
    px = [100.0] * 25
    for a, b, n in legs:
        px += list(np.linspace(a, b, n))[1:]
    return frame(px)


def test_zigzag_does_not_repaint():
    d = impulse()
    full = ew.zigzag(d, 2.0)
    for cut in range(60, len(d), 7):
        part = ew.zigzag(d.iloc[:cut], 2.0)
        assert (part["confirm"] < cut).all()
        pd.testing.assert_frame_equal(part.reset_index(drop=True), full[full["confirm"] < cut].reset_index(drop=True))


def test_impulse_counts_to_wave_five():
    d = impulse()
    piv = ew.zigzag(d, 2.0)
    h, l = d["High"].to_numpy(), d["Low"].to_numpy()
    r = ew.count_at(piv, len(d) - 1, h, l)
    assert r["dir"] == "U" and r["wave"] == "5"
    assert r["label"].startswith("UW5D") and not r["weak"]


def test_wave4_overlap_marks_weak():
    legs = [(100, 120, 20), (120, 110, 10), (110, 150, 25), (150, 115, 15), (115, 160, 15)]
    px = [100.0] * 25
    for a, b, n in legs:
        px += list(np.linspace(a, b, n))[1:]
    d = frame(px)
    piv = ew.zigzag(d, 2.0)
    r = ew.count_at(piv, len(d) - 1, d["High"].to_numpy(), d["Low"].to_numpy())
    assert r["wave"] == "5" and r["weak"]
