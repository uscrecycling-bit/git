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


def test_names_and_no_account_access():
    assert {"SPX", "NVDA", "GOOGL"} <= set(st.names())
    src = open(st.__file__, encoding="utf-8").read()
    assert "paper-api" not in src and "/orders" not in src


def test_whole_market_keeps_only_one_million_and_skips_the_list(monkeypatch):
    j = "JPM270115C00300000"
    seen = {}
    monkeypatch.setattr(st.lm, "session", lambda: None)

    def get(url, params, s):
        seen["asked"] = params["symbols"]
        return {"snapshots": {j: {"dailyBar": {"t": f"{DAY}T05:00:00Z", "v": 777}}}}
    monkeypatch.setattr(st.ad, "_get", get)
    monkeypatch.setattr(st.of, "big_trades", lambda hot, *a: [
        {"symbol": j, "premium": m, "size": 1000, "multi": False, "time": f"{DAY}T15:0{i}:00Z", "price": m / 1e5, "codes": "I"} for i, m in enumerate((2e6, 9e5))])
    got = st.market_rows([j, "NVDA270115C00140000", "SPXW270115C07000000", "bad"], DAY, (OPEN, CLOSE), set(), set(), {})
    assert seen["asked"] == j and [(x["代码"], x["成交额"], x["当日总量"]) for x in got] == [("JPM", 2_000_000, 777)]
    assert st.market_rows([], DAY, (OPEN, CLOSE), set(), set(), {}) == []


def test_spx_is_read_until_five(monkeypatch):
    seen = {}
    monkeypatch.setattr(st.lm, "session", lambda: None)
    monkeypatch.setattr(st.of, "chain", lambda root, *a, **k: {f"{root}270115C07000000": {"volume": 1, "premium": 9e6}})
    monkeypatch.setattr(st.of, "big_trades", lambda hot, bounds, *a: seen.setdefault("end", bounds[1] + st.of.LATE) and [])
    st.rows("SPX", DAY, (OPEN, CLOSE), set(), set(), {})
    assert seen["end"].strftime("%H:%M") == "17:00"


def test_archive_keeps_timestamps_for_each_trade_and_twins(tmp_path):
    row = dict.fromkeys(st.COLS, 1)
    row.update({"日期": DAY, "时间": "10:00:00.123", "代码": "NVDA",
                "合约": "NVDA270115C00140000", "价格": 5.0, "张数": 600,
                "买价": 4.8, "卖价": 5.0, "报价时间": "10:00:00.100", "报价延迟ms": -23.0})
    other = {**row, "时间": "10:00:01.123", "报价时间": "10:00:01.100"}
    old = pd.DataFrame([row, row, other], columns=st.COLS)
    assert st.store(tmp_path, DAY, old)
    path = tmp_path / f"option_trades/{DAY}.csv"
    initial = path.read_bytes()
    changed = old.copy()
    changed.loc[0, ["报价时间", "报价延迟ms"]] = None
    assert not st.store(tmp_path, DAY, changed)
    assert path.read_bytes() == initial
    # Equal aggregate quote count is insufficient: another event cannot replace a twin.
    changed = pd.DataFrame([row, other, other], columns=st.COLS)
    assert not st.store(tmp_path, DAY, changed)
    assert path.read_bytes() == initial
    assert st.store(tmp_path, DAY, pd.concat([old, pd.DataFrame([other])], ignore_index=True))
    assert len(pd.read_csv(path)) == 4


def test_legacy_file_does_not_invent_quote_timestamp(tmp_path):
    path = tmp_path / f"option_trades/{DAY}.csv"
    path.parent.mkdir()
    row = dict.fromkeys(st.COLS, 1)
    row.update({"日期": DAY, "时间": "10:00:00.123", "代码": "NVDA",
                "合约": "NVDA270115C00140000", "买价": 4.8, "卖价": 5.0,
                "报价时间": None, "报价延迟ms": None})
    d = pd.DataFrame([row], columns=st.COLS)
    d.drop(columns=["报价时间", "报价延迟ms"]).to_csv(path, index=False)
    assert st.store(tmp_path, DAY, d)
    read = pd.read_csv(path)
    assert read[["报价时间", "报价延迟ms"]].isna().all().all()
