import pandas as pd

from scripts import exchange_flow_store as ef
from scripts import main_force_chart as mf
from scripts import stock_card as sc

DAY = "2026-12-21"


def at(*clock):
    return pd.DatetimeIndex([f"{DAY} {c}" for c in clock], tz="America/New_York")


def test_side_uses_quote_before_the_trade():
    q = pd.DataFrame({"bid": [10.0, 10.0, 11.0, 11.2], "ask": [10.1, 10.1, 11.1, 11.2]}, index=at("10:00:00", "10:00:00", "10:00:02", "10:00:09"))
    t = pd.DataFrame({"price": [10.1, 10.02, 10.05, 10.1, 11.2], "side": [-1, 1, 1, 1, 1]}, index=at("10:00:01", "10:00:01.5", "10:00:01.6", "10:00:02", "10:00:10"))
    # 卖价 = 买；靠近买价 = 卖；正中间看涨跌；和报价同一刻的不能用新报价；买卖价相同 = 分不出
    assert ef.quote_side(t, q).tolist() == [1, -1, 1, 1, 0]
    assert ef.quote_side(t, q.iloc[:0]).tolist() == [0] * 5 and ef.quote_side(t.iloc[:1].set_axis(at("09:59:59")), q).tolist() == [0]


def test_flow_and_touch_only_use_earlier_days(monkeypatch):
    t = pd.DataFrame({"price": [101.0, 101.5, 99.0], "dollars": [3e5, 1e5, 4e5], "qs": [-1, 1, 0]}, index=at("10:00", "10:01", "10:02"))
    assert ef.flow_row(DAY, "AAA", t) == [DAY, "AAA", 0, 300000, 400000, 2]
    d = pd.DataFrame({"Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.0, "Volume": 1e6}, index=pd.bdate_range(end=DAY, periods=60))
    seen = []
    monkeypatch.setattr(ef.sc, "zones", lambda b, *a: seen.append(b.index.max()) or [{"low": 100.9, "high": 102.0, "kind": "压力"}, {"low": 200, "high": 201, "kind": "压力"}])
    r = ef.touch_rows(DAY, "AAA", t, d)
    assert seen[0] < pd.Timestamp(DAY) and len(r) == 1 and r[0][5:] == [0.5, 0.25, -300000, 99.0]


def test_chart_and_card_read_the_new_files(tmp_path):
    flow = pd.DataFrame({"日期": ["2026-12-18", DAY], "大单买额": [1, 2], "大单卖额": [3, 4]})
    assert mf.by_quote("AAA", flow, tmp_path)["旧法"].tolist() == [True, True]
    (tmp_path / "exchange_flow").mkdir()
    pd.DataFrame([[DAY, "AAA", 9e6, 8e6, 0, 3], [DAY, "BBB", 1, 1, 0, 1]], columns=ef.FLOW).to_csv(tmp_path / "exchange_flow" / f"{DAY}.csv", index=False)
    got = mf.by_quote("AAA", flow, tmp_path)
    assert got["大单买额"].tolist() == [1, 9e6] and got["大单卖额"].tolist() == [3, 8e6] and got["旧法"].tolist() == [True, False] and flow["大单买额"].tolist() == [1, 2]
    (tmp_path / "level_touch").mkdir()
    rows = [[DAY, "AAA", "压力", 401.7, 408.4, 0.105, 0.374, -1.4e8, 391.4], [DAY, "AAA", "支撑", 378, 388, 0.5, 0.52, 0, 391.4], [DAY, "AAA", "支撑", 300, 310, 0.01, 0.9, 0, 391.4]]
    pd.DataFrame(rows, columns=ef.TOUCH).to_csv(tmp_path / "level_touch" / f"{DAY}.csv", index=False)
    assert sc.fight("AAA", tmp_path) == "12/21 碰压力 402–408：63% 主动卖，收在下面" and sc.fight("BBB", tmp_path) == ""
