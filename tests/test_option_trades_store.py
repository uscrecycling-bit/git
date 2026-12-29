import pandas as pd

from scripts import option_trades_store as st

DAY = "2026-12-23"
OPEN, CLOSE = (pd.Timestamp(f"{DAY} {t}", tz="America/New_York") for t in ("09:30", "16:00"))


def test_rows_keep_quotes_and_direction(monkeypatch):
    c, p = "NVDA270115C00140000", "NVDA270115P00130000"
    seen = {}
    monkeypatch.setattr(st.lm, "session", lambda: None)
    monkeypatch.setattr(st.of, "chain", lambda *a, **k: {c: {"volume": 1, "premium": 9e6}, p: {"volume": 1, "premium": 3e5}, "NVDA270115C00200000": {"volume": 1, "premium": 10}})

    def trades(hot, *a):
        seen["hot"] = hot
        return [{"symbol": c, "premium": 2e6, "size": 4000, "multi": False, "time": f"{DAY}T15:00:00.123456789Z", "price": 5.0, "codes": "I"},
                {"symbol": p, "premium": 3e5, "size": 1000, "multi": True, "time": f"{DAY}T15:01:00Z", "price": 3.0, "codes": "f"}]
    monkeypatch.setattr(st.of, "big_trades", trades)
    ns = st.sides.trade_ns(f"{DAY}T15:00:00.123456789Z")
    q = {st.sides.key(c, ns, 5.0, 4000): [4.8, 5.0, ns]}
    a, b = st.rows("NVDA", DAY, (OPEN, CLOSE), set(), set(), q)
    assert seen["hot"] == [c, p] and list(a) == st.COLS
    assert (a["时间"], a["买价"], a["卖价"], a["推断方向"]) == ("10:00:00.123", 4.8, 5.0, "看多")
    assert b["推断方向"] == "不明" and b["买价"] is None and b["组合单"] == "是"


def test_rerun_never_loses_recorded_quotes(tmp_path):
    d = pd.DataFrame([dict.fromkeys(st.COLS, 1)] * 20)
    assert st.store(tmp_path, DAY, d)
    worse = d.assign(买价=None)
    assert not st.store(tmp_path, DAY, worse) and not st.store(tmp_path, DAY, d.head(5))
    assert pd.read_csv(tmp_path / f"option_trades/{DAY}.csv")["买价"].notna().all()


def _print(clock, symbol="NVDA270115C00140000", price=5.0, size=10, bid=4.8, code="NVDA"):
    row = dict.fromkeys(st.COLS)
    row.update(日期=DAY, 时间=clock, 代码=code, 合约=symbol, 价格=price, 张数=size, 成交额=price * size * 100, 买价=bid, 卖价=None if bid is None else bid + 0.2, 推断方向="不明" if bid is None else "看多")
    return row


def test_intraday_rerun_merges_without_duplicates_or_clobber(tmp_path):
    morning = pd.DataFrame([_print("10:00:00.000"), _print("10:05:00.000", bid=None)])
    later = pd.DataFrame([_print("10:05:00.000", bid=4.9), _print("11:00:00.000")])
    partial = pd.DataFrame([_print("11:00:00.000", bid=None)])
    assert st.store(tmp_path, DAY, morning)
    assert st.store(tmp_path, DAY, later)
    got = pd.read_csv(tmp_path / f"option_trades/{DAY}.csv")
    assert list(got.columns) == st.COLS and len(got) == 3
    assert got.duplicated(["日期", "时间", "合约", "价格", "张数"]).sum() == 0
    assert got.loc[got["时间"] == "10:05:00.000", "买价"].iloc[0] == 4.9
    assert not st.store(tmp_path, DAY, partial)
    again = pd.read_csv(tmp_path / f"option_trades/{DAY}.csv")
    assert len(again) == 3 and again["买价"].notna().sum() == 3
    assert st.store(tmp_path, DAY, again)
    same = pd.read_csv(tmp_path / f"option_trades/{DAY}.csv")
    assert len(same) == 3 and same.duplicated(["日期", "时间", "合约", "价格", "张数"]).sum() == 0


def test_store_runs_after_the_open(monkeypatch, tmp_path):
    now = pd.Timestamp(f"{DAY} 11:00", tz="America/New_York")
    monkeypatch.setattr(st.pd.Timestamp, "now", lambda tz=None: now)
    monkeypatch.setattr(st.ss, "session_schedule", lambda *a: {pd.Timestamp(DAY): (OPEN, CLOSE)})
    monkeypatch.setattr(st.ad, "_get", lambda *a, **k: {})
    monkeypatch.setattr(st.of, "condition_sets", lambda meta: (set(), set()))
    monkeypatch.setattr(st.sides, "load", lambda day: {"quotes": {}, "market": [], "meta": {}, "ocim01": [], "quote_events": [], "coverage": {}})
    monkeypatch.setattr(st.lm, "_each", lambda fn, names: ([[_print("10:30:00.000")]], []))
    monkeypatch.setattr(st, "market_rows", lambda *a, **k: [])
    monkeypatch.setattr(st, "persist_ocim01_archive", lambda *a, **k: {})
    assert st.main([str(tmp_path)]) == 0
    assert len(pd.read_csv(tmp_path / f"option_trades/{DAY}.csv")) == 1
    monkeypatch.setattr(st.pd.Timestamp, "now", lambda tz=None: pd.Timestamp(f"{DAY} 09:00", tz="America/New_York"))
    assert st.main([str(tmp_path)]) == 0
    assert len(pd.read_csv(tmp_path / f"option_trades/{DAY}.csv")) == 1


def test_names_and_no_account_access():
    assert {"SPX", "NVDA", "GOOGL"} <= set(st.names())
    src = open(st.__file__, encoding="utf-8").read()
    assert "paper-api" not in src and "/orders" not in src


def test_whole_market_keeps_only_one_million_and_skips_the_list(monkeypatch):
    j, d = "JPM270115C00300000", "DIA270115C00400000"
    seen = {}
    monkeypatch.setattr(st.lm, "session", lambda: None)

    def get(url, params, s):
        seen["asked"] = params["symbols"]
        return {"snapshots": {
            j: {"dailyBar": {"t": f"{DAY}T05:00:00Z", "v": 777}},
            d: {"dailyBar": {"t": f"{DAY}T05:00:00Z", "v": 888}},
        }}
    monkeypatch.setattr(st.ad, "_get", get)
    monkeypatch.setattr(st.of, "big_trades", lambda hot, *a: [
        {"symbol": j, "premium": 2e6, "size": 1000, "multi": False, "time": f"{DAY}T15:00:00Z", "price": 20.0, "codes": "I"},
        {"symbol": j, "premium": 9e5, "size": 1000, "multi": False, "time": f"{DAY}T15:01:00Z", "price": 9.0, "codes": "I"},
        {"symbol": j, "premium": 2e5, "size": 1000, "multi": False, "time": f"{DAY}T15:02:00Z", "price": 2.0, "codes": "I"},
        {"symbol": d, "premium": 9e5, "size": 1000, "multi": False, "time": f"{DAY}T15:03:00Z", "price": 9.0, "codes": "I"},
        {"symbol": d, "premium": 1e6, "size": 1000, "multi": False, "time": f"{DAY}T15:04:00Z", "price": 10.0, "codes": "I"},
    ])
    got = st.market_rows([j, d, "NVDA270115C00140000", "SPXW270115C07000000", "bad"], DAY, (OPEN, CLOSE), set(), set(), {})
    assert set(seen["asked"].split(",")) == {j, d}
    assert [(x["代码"], x["成交额"], x["当日总量"]) for x in got] == [("JPM", 2_000_000, 777), ("JPM", 900_000, 777), ("DIA", 1_000_000, 888)]
    assert st.market_rows([], DAY, (OPEN, CLOSE), set(), set(), {}) == []


def test_spx_is_read_until_five(monkeypatch):
    seen = {}
    monkeypatch.setattr(st.lm, "session", lambda: None)
    monkeypatch.setattr(st.of, "chain", lambda root, *a, **k: {f"{root}270115C07000000": {"volume": 1, "premium": 9e6}})
    monkeypatch.setattr(st.of, "big_trades", lambda hot, bounds, *a: seen.setdefault("end", bounds[1] + st.of.LATE) and [])
    st.rows("SPX", DAY, (OPEN, CLOSE), set(), set(), {})
    assert seen["end"].strftime("%H:%M") == "17:00"


def test_partial_rerun_preserves_100_original_unquoted_prints(tmp_path):
    old = pd.DataFrame([_print(f"10:{i // 60:02d}:{i % 60:02d}.000", bid=None) for i in range(100)])
    assert st.store(tmp_path, DAY, old)
    path = tmp_path / f"option_trades/{DAY}.csv"
    st.store(tmp_path, DAY, old.iloc[:91])
    assert len(pd.read_csv(path)) == 100
    replacement = pd.concat([old.iloc[:99], pd.DataFrame([_print("11:00:00.000", bid=None)])])
    assert st.store(tmp_path, DAY, replacement)
    assert len(pd.read_csv(path)) == 101


def test_quote_time_upgrade_only_for_unique_compatible_trade(tmp_path):
    old = _print("10:00:00.000")
    new = {**old, "报价时间": "09:59:59.990", "报价延迟ms": -10.0}
    assert st.store(tmp_path, DAY, pd.DataFrame([old]))
    assert st.store(tmp_path, DAY, pd.DataFrame([new]))
    path = tmp_path / f"option_trades/{DAY}.csv"
    assert pd.read_csv(path)["报价时间"].iloc[0] == "09:59:59.990"
    conflict = {**new, "买价": 4.7, "报价时间": "09:59:59.980", "报价延迟ms": -20.0}
    st.store(tmp_path, DAY, pd.DataFrame([conflict]))
    assert pd.read_csv(path)["报价时间"].iloc[0] == "09:59:59.990"
    twin = _print("11:00:00.000", bid=None)
    assert st.store(tmp_path, DAY, pd.DataFrame([twin, twin]))
    candidate = {**twin, "买价": 4.8, "卖价": 5.0, "报价时间": "10:59:59.990", "报价延迟ms": -10.0}
    st.store(tmp_path, DAY, pd.DataFrame([candidate]))
    got = pd.read_csv(path)
    assert len(got) == 3
    assert got.loc[got["时间"] == "11:00:00.000", "买价"].isna().all()


def test_failed_atomic_write_preserves_prior_csv(tmp_path, monkeypatch):
    import pytest
    old = pd.DataFrame([_print("10:00:00.000")])
    assert st.store(tmp_path, DAY, old)
    path = tmp_path / f"option_trades/{DAY}.csv"
    before = path.read_bytes()

    def broken_write(self, target, *a, **k):
        target.write_text("partial", encoding="utf-8")
        raise OSError("simulated interruption")

    monkeypatch.setattr(pd.DataFrame, "to_csv", broken_write)
    with pytest.raises(OSError):
        st.store(tmp_path, DAY, pd.DataFrame([_print("11:00:00.000")]))
    assert path.read_bytes() == before
    assert not list(path.parent.glob("*.tmp"))
