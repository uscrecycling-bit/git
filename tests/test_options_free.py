import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import options_free as of  # noqa: E402


def test_parse_pc_archive_skips_preamble():
    text = "CBOE data\nsome disclaimer\nDATE,CALLS,PUTS,TOTAL,P/C Ratio\n11/1/2006,100,64,164,0.64\n11/2/2006,100,80,180,0.80\nbad,,,,\n"
    s = of.parse_pc_archive(text)
    assert list(s.round(2)) == [0.64, 0.80]
    assert s.index[0] == pd.Timestamp("2006-11-01")


def test_parse_pc_day_reads_labels():
    html = "<td>TOTAL PUT/CALL RATIO</td><td>0.91</td><td>INDEX PUT/CALL RATIO</td><td>1.08</td>" \
           "<td>EQUITY PUT/CALL RATIO</td><td>0.64</td><td>SPX + SPXW + SPXO PUT/CALL RATIO</td><td>1.20</td>"
    assert of.parse_pc_day(html) == {"总P/C": 0.91, "股票P/C": 0.64, "指数P/C": 1.08, "SPX P/C": 1.2}


def test_merge_pc_keeps_existing_values(tmp_path):
    p = tmp_path / "pc.csv"
    pd.DataFrame({"日期": ["2026-12-04"], "总P/C": [0.91], "股票P/C": [0.64], "指数P/C": [1.08], "SPX P/C": [1.2]}).to_csv(p, index=False)
    new = pd.DataFrame({"日期": ["2006-11-01", "2026-12-04"], "总P/C": [0.64, 0.5]})
    out = of.merge_pc(new, p)
    assert out.loc["2026-12-04", "总P/C"] == 0.91  # 已有的不被存档覆盖
    assert out.loc["2006-11-01", "总P/C"] == 0.64 and np.isnan(out.loc["2006-11-01", "SPX P/C"])


def test_parse_index_history_takes_close():
    s = of.parse_index_history("DATE,OPEN,HIGH,LOW,CLOSE\n01/02/1990,17.24,17.24,17.24,17.24\n01/03/1990,18.19,18.19,18.19,18.19\n")
    assert s.iloc[-1] == 18.19 and s.index[0] == pd.Timestamp("1990-01-02")
    s2 = of.parse_index_history("DATE,VVIX\n2007-01-03,87.6\n")
    assert s2.iloc[0] == 87.6


def test_summarize_chain_walls_pc_gex():
    def o(sym, oi, vol, iv, gamma):
        return {"option": sym, "open_interest": oi, "volume": vol, "iv": iv, "gamma": gamma}
    js = {"timestamp": "2026-12-04 16:15:00", "data": {"current_price": 100.0, "options": [
        o("ABC261218C00105000", 500, 50, 0.40, 0.02), o("ABC261218C00110000", 900, 10, 0.42, 0.01),
        o("ABC261218P00095000", 800, 40, 0.45, 0.02), o("ABC261218P00090000", 300, 5, 0.50, 0.01),
        o("ABC261218C00100000", 100, 20, 0.38, 0.03), o("ABC261218P00100000", 100, 20, 0.40, 0.03),
        o("ABC270319C00150000", 5000, 1, 0.3, 0.001),  # 超过 60 天，不进墙
    ]}}
    r = of.summarize_chain(js)
    assert r["日期"] == "2026-12-04"
    assert r["Call墙"] == 110.0 and r["Put墙"] == 95.0
    assert r["看涨未平仓"] == 6500 and r["看跌未平仓"] == 1200
    assert np.isclose(r["PC成交"], 65 / 81, atol=1e-4)
    assert np.isclose(r["近月平值IV"], 0.39)
    exp = (0.02 * 500 + 0.01 * 900 + 0.03 * 100 + 0.001 * 5000 - 0.02 * 800 - 0.01 * 300 - 0.03 * 100) * 100 * 100 * 100 * 0.01
    assert r["GEX"] == round(exp)


def test_summarize_chain_empty_returns_none():
    assert of.summarize_chain({"data": {"current_price": 10, "options": []}}) is None


def test_summarize_chain_weekend_rolls_back_to_friday():
    js = {"timestamp": "2026-12-05 10:00:00", "data": {"current_price": 100.0, "options": [
        {"option": "ABC261218C00105000", "open_interest": 5, "volume": 1, "iv": 0.4, "gamma": 0.01}]}}
    assert of.summarize_chain(js)["日期"] == "2026-12-04"


# ---------- 空单日历 ----------
def _expiry_js(ts="2026-12-29 23:40:00", put=100):
    o = lambda s, oi, v=1: {"option": s, "open_interest": oi, "volume": v}  # noqa: E731
    return {"timestamp": ts, "data": {"current_price": 736.0, "options": [
        o("SPY270115P00700000", put), o("SPY270115P00685000", 50), o("SPY270115C00750000", 60, 7), o("SPY270219P00670000", 40),
        o("SPY261228C00740000", 999), o("SPY261229C00740000", 5), {"option": "坏的", "open_interest": 9}, o("SPY270219P00680000", None)]}}


def test_expiry_table_sums_each_expiry_and_skips_expired():
    t = of.expiry_table(_expiry_js()).set_index("到期日")
    assert list(t.index) == ["2026-12-29", "2027-01-15", "2027-02-19"]
    assert t.loc["2027-01-15", ["看跌未平仓", "看涨未平仓", "看涨成交"]].tolist() == [150, 60, 7]
    assert t.loc["2027-02-19", ["看跌未平仓", "看涨未平仓"]].tolist() == [40, 0]
    assert of.expiry_table({}).empty and of.expiry_table({"timestamp": "坏", "data": _expiry_js()["data"]}).empty


def test_expiry_history_grows_by_day_and_same_day_is_replaced(tmp_path, monkeypatch):
    monkeypatch.setattr(of, "CHAIN", tmp_path / "options_chain")
    of.save_expiries("SPY", _expiry_js("2026-12-29 20:00:00"))
    of.save_expiries("SPY", _expiry_js("2026-12-29 23:40:00", put=120))
    of.save_expiries("SPY", _expiry_js("2027-01-02 09:00:00", put=300))  # 周六抓到的算周五 1/1
    got = pd.read_csv(tmp_path / "options_expiry" / "SPY.csv")
    jan = got[got["到期日"] == "2027-01-15"].set_index("日期")["看跌未平仓"].to_dict()
    assert jan == {"2026-12-29": 170, "2027-01-01": 350} and not got.duplicated(["日期", "到期日"]).any()
    assert of.save_expiries("SPY", {}) == 0 and len(pd.read_csv(tmp_path / "options_expiry" / "SPY.csv")) == len(got)
