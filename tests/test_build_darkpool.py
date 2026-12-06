import importlib.util
from pathlib import Path

import pandas as pd

spec = importlib.util.spec_from_file_location("bdp", Path(__file__).resolve().parents[1] / "scripts" / "build_darkpool.py")
bdp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bdp)


def test_parse_and_facility_sum(monkeypatch):
    txt = b"Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\n20150105|AAPL|100|0|300|Q\n20150105|MSFT|5|0|10|Q\n5000\n"
    monkeypatch.setattr(bdp, "_get", lambda url, data=None, tries=3: None if "CNMS" in url else txt)
    df = bdp.finra_day(pd.Timestamp("2015-01-05"))
    row = df.set_index("Symbol").loc["AAPL"]
    assert row["ShortVolume"] == 100 * len(bdp.FACILITIES)
    assert row["TotalVolume"] == 300 * len(bdp.FACILITIES)
    assert len(df) == 2  # 末尾的行数统计行被丢掉


def test_frame_filters_tickers():
    df = pd.DataFrame({"Symbol": ["AAPL", "ZZZZ"], "ShortVolume": [1.0, 2.0], "TotalVolume": [3.0, 4.0]})
    out = bdp._frame(pd.Timestamp("2020-01-02"), df, {"AAPL"})
    assert list(out["ticker"]) == ["AAPL"]


def test_ats_two_kinds(monkeypatch):
    def fake(week, code="ATS_W_SMBL"):
        if week < pd.Timestamp.today() - pd.Timedelta(days=60):
            return None
        return pd.DataFrame({"issueSymbolIdentifier": ["AAPL", "AAPL"], "totalWeeklyShareQuantity": [10, 5],
                             "totalWeeklyTradeCount": [2, 1], "weekStartDate": [f"{week:%Y-%m-%d}"] * 2,
                             "tierIdentifier": ["T1", "T1"]})
    monkeypatch.setattr(bdp, "ats_week", fake)
    x = bdp.ats(pd.DataFrame(columns=["week", "ticker"]), {"AAPL"})
    assert set(x["kind"]) == {"ATS", "非ATS"}
    assert (x["ats_shares"] == 15).all()          # 同周多档相加
    assert (x["available"] > x["week"]).all()     # 可用日晚于周起
