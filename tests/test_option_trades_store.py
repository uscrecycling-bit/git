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
    assert b["推断方向"] == "组合" and b["买价"] is None and b["组合单"] == "是"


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
