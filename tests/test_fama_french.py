import pandas as pd

from quant_lab import fama_french as ff


def test_parse_ff_csv_stops_after_first_daily_block_and_scales_percent():
    text = """This file was created by Ken French
,Mkt-RF,SMB,RF
20200102,  0.10,  -0.20,  0.01
20200103,  0.00,   0.05,  0.01

 Annual Factors
,Mkt-RF,SMB,RF
2020, 1.0, 2.0, 0.1
"""
    df = ff.parse_ff_csv(text)
    assert list(df.columns) == ["Mkt-RF", "SMB", "RF"]
    assert df.index[0] == pd.Timestamp("2020-01-02")
    assert df.loc["2020-01-02", "Mkt-RF"] == 0.001
    assert len(df) == 2


def test_parse_ff_csv_masks_french_missing_codes():
    text = """,NoDur,Durbl
20200102,  0.10, -99.99
20200103, -999,   0.20
"""
    df = ff.parse_ff_csv(text)
    assert pd.isna(df.loc["2020-01-02", "Durbl"])
    assert pd.isna(df.loc["2020-01-03", "NoDur"])
    assert df.loc["2020-01-02", "NoDur"] == 0.001


def test_load_industry_12_rejects_wrong_width(monkeypatch):
    monkeypatch.setattr(ff, "load", lambda kind: pd.DataFrame({"NoDur": [0.1]}))
    try:
        ff.load_industry_12()
    except ValueError as exc:
        assert "列数异常" in str(exc)
    else:
        raise AssertionError("expected ValueError")
