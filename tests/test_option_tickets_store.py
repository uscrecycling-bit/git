from pathlib import Path

import pandas as pd

from scripts import option_tickets_store as st
from scripts import option_trades_store as src

DAY = "2026-12-24"


def trade(symbol, size, money, side="不明", multi="是", clock="10:07:54.123", bid=None, ask=None):
    return dict.fromkeys(src.COLS) | {"日期": DAY, "时间": clock, "代码": "AAPL", "合约": symbol, "张数": size, "成交额": money, "组合单": multi, "推断方向": side, "买价": bid, "卖价": ask}


def test_combo_becomes_one_full_order():
    d = pd.DataFrame([trade("AAPL270115C00300000", 100, 6e5, "看多", bid=59, ask=60), trade("AAPL280121C00340000", 100, 5e5, "看空"),
                      trade("AAPL270115C00400000", 100, 2e5, "看多", "", "11:00:00.000")])  # 最后一张不到个股 25 万
    got = st.rows(d, DAY, lambda t, clock: 344.7, {"AAPL270115C00300000": 60619})
    assert len(got) == 1 and list(got[0]) == st.COLS
    r = got[0]
    assert (r["单子"], r["合计金额"], r["腿数"], r["现价"]) == ("Call Diagonal / Roll", 1_100_000, 2, 344.7)
    assert "🟢 BUY 100x 01/15/27 300 Call @60.00" in r["完整单子"] and "Bid 59.00 / Ask 60.00 | Prev OI 60,619" in r["完整单子"]
    assert "🔴 SELL 100x 01/21/28 340 Call @50.00" in r["完整单子"] and "Time 10:07:54.123 ET" in r["完整单子"]


def test_volume_and_how_it_traded_are_shown():
    d = pd.DataFrame([trade("AAPL270115C00300000", 100, 2e6, "看多", "") | {"当日总量": 5000, "成交方式": "SWEEP"}])
    r = st.rows(d, DAY, lambda *a: 344.7, {"AAPL270115C00300000": 1000})[0]
    assert r["标注"].endswith("| SWEEP") and "| SWEEP]" in r["完整单子"] and "Day Vol 5,000 | Prev OI 1,000 | Vol/OI 5.0x" in r["完整单子"]


def test_repeated_orders_are_labelled():
    d = pd.DataFrame([trade("AAPL270115C00300000", 100, 2e6, "看多", "", f"10:{m}:00.000") for m in ("01", "08", "15")])
    got = st.rows(d, DAY, lambda *a: 344.7, {})
    assert len(got) == 3 and all(r["标注"].endswith("| REPEAT 3x") for r in got)


def test_no_price_is_still_recorded():
    r, = st.rows(pd.DataFrame([trade("AAPL270115C00300000", 100, 2e6, "看多", "")]), DAY, lambda *a: None, {})
    assert r["现价"] is None and "BUY 100x" in r["完整单子"] and not any(w in r["完整单子"] for w in ("Spot", "OTM", "ITM"))


def test_whole_market_orders_join_the_tickets(tmp_path, monkeypatch):
    for box, sym, code in (("option_trades", "AAPL270115C00300000", "AAPL"), ("option_market", "JPM270115C00300000", "JPM")):
        (tmp_path / box).mkdir()
        pd.DataFrame([trade(sym, 100, 2e6, "看多", "") | {"代码": code}]).to_csv(tmp_path / f"{box}/{DAY}.csv", index=False)
    monkeypatch.setattr(st, "spots", lambda *a: lambda *b: 344.7)
    assert st.main([str(tmp_path), DAY]) == 0
    assert set(pd.read_csv(tmp_path / f"option_tickets/{DAY}.csv")["代码"]) == {"AAPL", "JPM"}


def test_one_unknown_symbol_does_not_lose_the_others(monkeypatch):
    def bars(names, *a, **k):
        if "VIX" in names:
            raise ValueError("invalid symbol")
        return {n: pd.DataFrame({"Close": [1.0]}) for n in names}
    monkeypatch.setattr(st.ad, "bars", bars)
    monkeypatch.setattr(st.lm, "session", lambda: None)
    assert set(st.minute_prices(["JPM", "VIX"], (1, 2))) == {"JPM"}


def test_main_writes_csv_and_md(tmp_path, monkeypatch):
    (tmp_path / "option_trades").mkdir()
    (tmp_path / "option_oi").mkdir()
    pd.DataFrame([trade("AAPL270115C00300000", 100, 2e6, "看多", "")]).to_csv(tmp_path / f"option_trades/{DAY}.csv", index=False)
    pd.DataFrame({"合约": ["AAPL270115C00300000"] * 2, "OI日期": ["2026-12-22", DAY], "OI": [5, 9]}).to_csv(tmp_path / "option_oi/history.csv", index=False)
    monkeypatch.setattr(st, "spots", lambda *a: lambda *b: 344.7)
    assert st.main([str(tmp_path), DAY]) == 0
    text = (tmp_path / f"option_tickets/{DAY}.md").read_text(encoding="utf-8")
    assert "AAPL BUY CALL $2.00M [BULLISH | SHORT-TERM | ITM]" in text and "Prev OI 5" in text and "不构成投资建议" in text
    assert len(pd.read_csv(tmp_path / f"option_tickets/{DAY}.csv")) == 1
    first = pd.read_csv(tmp_path / f"option_tickets/{DAY}.csv")
    assert st.main([str(tmp_path), DAY]) == 0
    again = pd.read_csv(tmp_path / f"option_tickets/{DAY}.csv")
    assert len(again) == 1 and again.duplicated(["日期", "时间", "代码", "合约"]).sum() == 0
    assert list(again["完整单子"]) == list(first["完整单子"])
    assert st.main([str(tmp_path), "2026-12-25"]) == 0  # 没有明细的日子不报错


def test_no_account_access():
    text = Path(st.__file__).read_text(encoding="utf-8")
    assert "paper-api" not in text and "/orders" not in text


def test_index_price_from_recorded_quotes(monkeypatch):
    path = pd.Series([740.0, 740.0], index=pd.DatetimeIndex(["2026-12-24 09:30", "2026-12-24 13:14"], tz="America/New_York"))

    def leg(t, right, strike, bid, exp="2026-12-31"):
        return {"时间": t, "代码": "SPX", "合约": f"{exp}{right}{strike}", "到期": exp, "类型": right, "行权价": strike, "买价": bid, "卖价": bid + 1}

    d = pd.DataFrame([x for i, k in enumerate((7400.0, 7425.0, 7450.0)) for x in (leg(f"11:0{i}:01.000", "看涨", k, 7434.0 - k + 50), leg(f"11:0{i}:20.000", "看跌", k, 50.0))])
    got = st.parity_ratio("SPX", d, "2026-12-24", path)
    assert abs(got * 740 - 7434 * (1 - 0.026 * 7 / 365)) < 0.01
    assert st.parity_ratio("SPX", d.iloc[:4], "2026-12-24", path) is None  # 只有两对，不够
    assert st.parity_ratio("SPX", d.assign(时间=[f"1{i}:00:00.000" for i in range(6)]), "2026-12-24", path) is None  # 隔太久
    monkeypatch.setattr(st, "minute_prices", lambda *a: {"SPY": path})
    monkeypatch.setattr(st.ss, "session_schedule", lambda *a: {1: (path.index[0], path.index[-1])})
    monkeypatch.setattr(st.lm, "index_ratio", lambda *a: 1 / 0)  # 录得到就不用收盘后的报价
    assert abs(st.spots("2026-12-24", ["SPX"], d)("SPX", "13:14:30.000") - got * 740) < 1e-6
