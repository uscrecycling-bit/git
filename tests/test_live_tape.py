import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import live_window as lw

from quant_lab import alpaca_data as ad
from quant_lab import live_tape as lt

DAY = "2026-12-23"
BOUNDS = (pd.Timestamp(f"{DAY} 09:30", tz=ad.NY), pd.Timestamp(f"{DAY} 16:00", tz=ad.NY))


@pytest.fixture
def tape():
    t = lt.Tape(["SPY"])
    t.reset_stock(DAY, BOUNDS)
    t.reset_option(DAY, BOUNDS)
    t.paths = {"NVDA": pd.Series([200.0], index=[BOUNDS[0]]), "SPY": pd.Series([700.0], index=[BOUNDS[0]])}
    t.ratio = {"SPX": 10.0}
    return t


def trade(symbol, price, size, at="2026-12-23T15:00:00.123456789Z"):
    return {"symbol": symbol, "premium": price * size * 100, "size": size, "multi": False, "time": at, "price": price, "codes": ""}


def test_book_dedupes_but_keeps_real_twins():
    b = lt.Book()
    k = ("NVDA", 1, 2.0, 3)
    assert len(b.add([(k, {"ns": 1}), (k, {"ns": 1})])) == 2  # 同一次查询里两笔一样的 = 两笔
    assert b.add([(k, {"ns": 1})]) == [] and len(b.add([(k, {"ns": 1})] * 3)) == 1
    b.drop(k)
    assert b.all() == []


def test_option_filter_matches_report_definition(tape):
    assert tape.option_trade(trade("NVDA270115C00200000", 10, 999)) is None  # 不到 100 万
    assert tape.option_trade(trade("NVDA270115C00180000", 25, 1000)) is None  # 价内超过 5%
    assert tape.option_trade(trade("SPXW261223C07000000", 15, 1000)) is None  # SPX 要 200 万
    _, r = tape.option_trade(trade("SPXW261223C07000000", 60, 1000))
    assert r["ticker"] == "SPX" and not r["ultra"] and r["side"] == "unk"
    assert tape.option_trade(trade("NVDA270115C00200000", 10, 5000))[1]["ultra"]


def test_side_uses_quote_before_trade_only(tape):
    s, ns = "NVDA270115C00200000", 10_000_000_000
    tape.quotes[s].append(([9.0, 10.0, ns - 5], ns - 1))
    tape.quotes[s].append(([11.0, 12.0, ns + 5], ns + 9))  # 成交之后的报价不能用
    assert tape.side(s, "C", 10.0, ns, 1) == "bull" and tape.side(s, "P", 10.0, ns, 1) == "bear"
    assert tape.side(s, "C", 10.0, ns + 60_000_000_000, 1) == "unk"  # 太旧


def test_dark_keeps_premarket_and_drops_cancelled(tape, monkeypatch):
    rows = [{"t": "2026-12-23T04:00:00Z", "x": "D", "p": 700.0, "s": 2000}, {"t": "2026-12-23T13:30:00Z", "x": "D", "p": 700.0, "s": 2000},
            {"t": "2026-12-23T13:00:00Z", "x": "D", "p": 700.0, "s": 10000}, {"t": "2026-12-23T15:00:00Z", "x": "D", "p": 700.1, "s": 80000},
            {"t": "2026-12-23T15:00:01Z", "x": "V", "p": 700.1, "s": 80000}, {"t": "2026-12-23T15:00:02Z", "x": "D", "p": 700.1, "s": 80000, "u": "canceled"}]
    monkeypatch.setattr(lt.ad, "_paged", lambda *a: iter([{"SPY": rows}]))
    monkeypatch.setattr(lt.db, "prior_quote", lambda *a: {"bp": 700.0, "ap": 700.1})
    tape.dark_trades(["SPY"], *BOUNDS)
    tape.dark_trades(["SPY"], *BOUNDS)  # 重复查不会变多
    s = tape.state()
    assert [(r["when"], r["side"], r["ultra"]) for r in s["dark"]] == [("", "bull", True), ("盘前", "bear", False), ("夜盘", "bear", False)]
    json.dumps(s)


def test_stock_day_turns_at_nine_pm_options_at_open(tape, monkeypatch):
    plan = {pd.Timestamp(d): (pd.Timestamp(f"{d} 09:30", tz=ad.NY), pd.Timestamp(f"{d} 16:00", tz=ad.NY)) for d in ("2026-12-22", DAY, "2026-12-28")}
    monkeypatch.setattr(lt.ss, "session_schedule", lambda a, b: plan)

    def days(t):
        return tuple(x[0] for x in tape.session_days(pd.Timestamp(t, tz=ad.NY)))
    assert days("2026-12-22 20:59") == ("2026-12-22", "2026-12-22")
    assert days("2026-12-22 21:00") == (DAY, "2026-12-22") == days(f"{DAY} 09:29")
    assert days(f"{DAY} 09:30") == (DAY, DAY) == days("2026-12-27 20:00")
    assert days("2026-12-27 21:00") == ("2026-12-28", DAY)  # 周日晚上


def test_index_change_at_night_uses_last_close(tape, monkeypatch):
    bar = {"t": "2026-12-22T05:00:00Z", "c": 100.0}
    monkeypatch.setattr(lt.ad, "_get", lambda *a: {"SPY": {"dailyBar": bar, "prevDailyBar": {"c": 50.0}, "latestTrade": {"p": 101.0}}})
    monkeypatch.setattr(tape, "active", lambda: True)
    tape.refresh_index()
    assert round(tape.index[0]["chg"], 4) == 0.01
    bar["t"] = "2026-12-23T05:00:00Z"
    tape.refresh_index()
    assert round(tape.index[0]["chg"], 4) == 1.02


def test_window_serves_only_local_host():
    s = lw.server(lw.Demo(), 0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{s.server_port}"
    op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    assert "实时大单".encode() in op.open(url).read()
    got = json.loads(op.open(url + "/data").read())
    assert got["options"] and got["top"] == [r["ticker"] for r in got["index"]] == lt.TOP
    with pytest.raises(urllib.error.HTTPError):
        op.open(urllib.request.Request(url + "/data", headers={"Host": "evil.example"}))
    s.shutdown()


def test_phone_host_only_when_set(monkeypatch):
    monkeypatch.delenv("WINDOW_HOST", raising=False)
    assert lw.hosts(8765) == {"127.0.0.1:8765", "localhost:8765"}
    monkeypatch.setenv("WINDOW_HOST", "PC.tail1.ts.net.")
    assert {"pc.tail1.ts.net:8765", "pc:8765"} < lw.hosts(8765)


def test_names():
    n = lw.dark_names()
    assert "SPY" in n and "NVDA" in n and not {"SPX", "NDX", "BIL", "PANW"} & set(n)


def test_dark_store(tmp_path, monkeypatch):
    import dark_trades_store as ds
    p = {"time": pd.Timestamp(f"{DAY} 08:00", tz=ad.NY), "price": 700.0, "size": 9000.0, "notional": 6.3e6, "conditions": [" ", "T"], "void": False, "prev_price": 699.0}
    monkeypatch.setattr(ds.db, "big_prints", lambda *a: [p])
    monkeypatch.setattr(ds.db, "prior_quote", lambda *a: None)
    d = pd.DataFrame(ds.rows("SPY", DAY, BOUNDS), columns=ds.COLS)
    assert d.loc[0, ["时段", "条件码", "推断方向"]].tolist() == ["盘前", "T", "偏买"]
    assert ds.store(tmp_path, DAY, d) and not ds.store(tmp_path, DAY, d.iloc[:0])


def test_dark_store_covers_whole_day(monkeypatch):
    import dark_trades_store as ds
    seen = []
    monkeypatch.setattr(ds.db, "big_prints", lambda sym, b, ses: seen.append(b) or [])
    ds.rows("SPY", DAY, BOUNDS)
    a, b = seen[0]
    assert a - ds.db.PRE_OPEN == pd.Timestamp("2026-12-22 21:00", tz=ad.NY) and b + ds.db.AFTER_CLOSE == pd.Timestamp(f"{DAY} 20:00", tz=ad.NY)
