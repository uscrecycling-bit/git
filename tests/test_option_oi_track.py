import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import option_oi_track as oi


def trade(sym, strike, size, money, exp="2027-01-15", multi="", side="看多", day="2026-12-23"):
    return {"日期": day, "代码": "NVDA", "合约": sym, "到期": exp, "类型": "看涨", "行权价": strike, "张数": size, "成交额": money, "组合单": multi, "推断方向": side}


def test_day_contracts_filters_and_adds_up():
    d = pd.DataFrame([trade("A", 200, 1000, 2e6), trade("A", 200, 500, 1e6), trade("B", 200, 100, 5e5), trade("C", 150, 1000, 5e6), trade("D", 200, 900, 2e6, exp="2026-12-23")])
    g = oi.day_contracts(d, {"NVDA": 200.0})
    assert g["合约"].tolist() == ["A"] and g.loc[0, ["笔数", "大单张数", "成交额", "看多"]].tolist() == [2, 1500, 3e6, 3e6]


def test_compare_uses_same_day_close_minus_prior_close():
    day = oi.day_contracts(pd.DataFrame([trade(s, 200, 1000, 2e6 + i) for i, s in enumerate("ABCDE")]), {"NVDA": 200.0})
    hist = pd.DataFrame([["A", "2026-12-22", 100], ["A", "2026-12-23", 1000], ["B", "2026-12-22", 5000], ["B", "2026-12-23", 4200], ["C", "2026-12-22", 10], ["C", "2026-12-23", 20],
                         ["D", "2026-12-23", 900], ["E", "2026-12-22", 5], ["E", "2026-12-24", 900]], columns=oi.HIST)
    got = oi.compare(day, hist).set_index("合约")["推断"].to_dict()
    assert got == {"A": "新开仓", "B": "平仓", "C": "看不出", "D": "缺数据", "E": "缺数据"}


def test_follow_and_text(monkeypatch):
    monkeypatch.setattr(oi, "WATCH", ["NVDA", "SPY"])
    day = oi.day_contracts(pd.DataFrame([trade("A", 200, 1000, 2e6)]), {"NVDA": 200.0})
    hist = pd.DataFrame([["A", "2026-12-22", 100], ["A", "2026-12-23", 1100], ["A", "2026-12-24", 300]], columns=oi.HIST)
    d = oi.compare(day, hist)
    later = oi.follow([d], hist, "2026-12-24")
    assert len(later) == 1 and "在撤" in later[0] and oi.follow([d], hist, "2026-12-28") == []
    t = oi.text(d, later)
    assert "NVDA：新开 1（看涨 200万），平仓 0" in t and "SPY：没有大单" in t and "OI 100→1,100" in t and "不构成投资建议" in t


def test_report_waits_for_new_oi_and_sends_once(tmp_path, monkeypatch):
    (tmp_path / "option_trades").mkdir()
    pd.DataFrame([trade("A", 200, 1000, 2e6)]).to_csv(tmp_path / "option_trades" / "2026-12-23.csv", index=False)
    sent, now = [], [pd.DataFrame([["A", "2026-12-22", 100.0]], columns=oi.HIST)]
    monkeypatch.setattr(oi, "closes", lambda day: {"NVDA": 200.0})
    monkeypatch.setattr(oi, "fetch", lambda want, today: now[0])
    monkeypatch.setattr(oi, "send", lambda m: sent.append(m) or True)
    monkeypatch.setattr(oi, "WATCH", ["NVDA"])
    args = [str(tmp_path)]
    pd.DataFrame([trade("Z", 200, 1000, 2e6, day="2026-12-24")]).to_csv(tmp_path / "option_trades" / "2026-12-24.csv", index=False)  # 更新的一天还没有 OI，不挡前一天
    assert oi.main(args) == 0 and oi.main([*args, "--report"]) == 0 and not sent  # 只有底数，还不能报
    now[0] = pd.DataFrame([["A", "2026-12-23", 1100.0]], columns=oi.HIST)
    oi.main([*args, "--report"])
    oi.main([*args, "--report"])
    assert len(sent) == 1 and "OI 100→1,100" in sent[0]


def test_other_tickers_listed_after_watch():
    rows = [trade("A", 200, 1000, 2e6), {**trade("B", 700, 1000, 3e6), "代码": "SPY"}]
    d = oi.day_contracts(pd.DataFrame(rows), {"NVDA": 200.0, "SPY": 700.0})
    hist = pd.DataFrame([[c, day, v] for c in "AB" for day, v in (("2026-12-22", 1), ("2026-12-23", 1001))], columns=oi.HIST)
    t = oi.text(oi.compare(d, hist), [])
    assert t.index("SPY：新开 1") < t.index("【其他股票】") < t.index("NVDA：新开 1")
