from pathlib import Path

import pandas as pd

from scripts import dark_trades_store as store
from scripts import main_force_chart as mf


def dark(px=100.0, side="偏买", code="@", when="盘中", bid=99.9, ask=100.1, money=1e6, void="", t="TSLA"):
    return {"代码": t, "时段": when, "价格": px, "成交额": money, "条件码": code, "作废": void, "买价": bid, "卖价": ask, "推断方向": side}


def test_only_market_priced_prints_have_a_side():
    d = pd.DataFrame([dark(), dark(side="偏卖"), dark(code="@7V"), dark(code="@TW", when="盘前"), dark(when="盘后"), dark(bid=None, ask=None), dark(px=95.0), dark(side="不明"), dark(code="@T", when="盘前")])
    assert mf.dark_side(d).tolist() == [1, -1, 0, 0, 0, 0, 0, 0, 1]


def test_net_and_running_total(tmp_path, monkeypatch):
    box = tmp_path / "darkpool_trades"
    box.mkdir()
    pd.DataFrame([dark(money=5e6), dark(money=2e6, side="偏卖"), dark(money=9e6, code="@7V"), dark(money=8e8, void="是")]).to_csv(box / "2026-12-22.csv", index=False)
    pd.DataFrame([dark(money=1e6, side="偏卖")]).to_csv(box / "2026-12-23.csv", index=False)
    flow = pd.DataFrame({"日期": ["2026-12-21", "2026-12-22", "2026-12-23"], "大单买额": [1.0, 3e7, 1e7], "大单卖额": [1.0, 1e7, 2e7], "成交额": [1e9, 1e9, 1e9], "收盘": [1, 392.0, 394.0]})
    d = mf.table("TSLA", flow, mf.dark_days(tmp_path))
    assert d["日期"].tolist() == ["2026-12-22", "2026-12-23"]  # 暗池没有的日子不画
    assert d["主力净额"].tolist() == [2.3e7, -1.1e7] and d["累计"].tolist() == [2.3e7, 1.2e7] and d["暗池分不出"].tolist() == [9e6, 0]
    assert d["暗池净额"].tolist() == [3e6, -1e6] and d["占成交额"].round(4).tolist() == [0.023, -0.011] and d["涨跌"].notna().all()
    (tmp_path / "data/flow").mkdir(parents=True)
    flow.to_csv(tmp_path / "data/flow/TSLA.csv", index=False)
    monkeypatch.setattr(mf, "ROOT", tmp_path)
    assert mf.main([str(tmp_path), "TSLA"]) == 0 and (tmp_path / "main_force/TSLA.png").stat().st_size > 20_000
    assert mf.main([str(tmp_path), "NONE"]) == 1


def test_dark_backfill_accepts_a_range(tmp_path, monkeypatch):
    days = {pd.Timestamp(f"2026-12-0{i}").date(): tuple(pd.Timestamp(f"2026-12-0{i} {h}", tz="America/New_York") for h in ("09:30", "16:00")) for i in (1, 2, 3)}
    monkeypatch.setattr(store.ss, "session_schedule", lambda a, b: {k: v for k, v in days.items() if a <= str(k) <= b})
    seen = []
    monkeypatch.setattr(store, "rows", lambda s, day, b: seen.append(day) or [dict.fromkeys(store.COLS, 1) | {"代码": s, "时间": "1"}])
    monkeypatch.setattr(store, "NAMES", ["TSLA"])
    assert store.main([str(tmp_path), "2026-12-01:2026-12-03"]) == 0
    assert seen == ["2026-12-01", "2026-12-02", "2026-12-03"] and len(list((tmp_path / "darkpool_trades").glob("20*.csv"))) == 3


def test_reads_stored_data_only():
    src = Path(mf.__file__).read_text(encoding="utf-8")
    assert "requests" not in src and "APCA" not in src


def test_watch_list_and_overview(tmp_path):
    names = mf.watch()
    assert len(names) == len(set(names)) and {"TSLA", "NVDA", "USAR", "INTC", "SMH"} <= set(names) and not {"SPX", "NDX"} & set(names)
    days = ["2026-12-21", "2026-12-22", "2026-12-23"]
    flow = pd.DataFrame({"日期": days, "大单买额": [5e8, 4e8, 6e8], "大单卖额": [4e8, 5e8, 3e8], "成交额": [1e10] * 3, "收盘": [10.0, 11, 12]})
    dark = pd.DataFrame([[days[0], "AAA", 2e8, 0.0, 1e8], [days[1], "BBB", 1e8, 0.0, 0.0], [days[2], "BBB", 1e8, 0.0, 0.0]], columns=["日期", "代码", "暗池买", "暗池卖", "暗池分不出"])
    d = mf.table("AAA", flow, dark)  # 后两天存过但没有 AAA 的大单 = 0，不是缺
    assert d["暗池净额"].tolist() == [2e8, 0, 0] and d["主力净额"].tolist() == [3e8, -1e8, 3e8]
    t = mf.overview({"AAA": d, "ZZZ": d.assign(主力净额=-d["主力净额"], 占成交额=-d["占成交额"])}, tmp_path / "a.png")
    assert t["代码"].tolist() == ["AAA", "ZZZ"] and t.columns[1:4].tolist() == days and abs(t["5天占成交额"].iloc[0] - 5e8 / 3e10) < 1e-9 and (tmp_path / "a.png").stat().st_size > 5000


def test_expiry_day_left_out_of_totals(tmp_path):
    days = ["2026-12-17", "2026-12-18", "2026-12-21"]
    assert mf.expiry(days) == {"2026-12-18"} and mf.expiry(["2026-11-20"]) == set() and mf.expiry(["2026-12-16", "2026-12-17"]) == set()
    assert mf.expiry(["2026-06-17", "2026-06-18", "2026-06-22"]) == {"2026-06-18"}  # 6/19 休市，提前一天
    d = pd.DataFrame({"日期": days, "主力净额": [1e8, 9e8, 2e8], "占成交额": [0.01, 0.09, 0.02]})
    t = mf.overview({"AAA": d}, tmp_path / "b.png")
    assert t["5天合计"].iloc[0] == 3e8 and t["全段合计"].iloc[0] == 3e8 and t["2026-12-18"].iloc[0] == 9e8
