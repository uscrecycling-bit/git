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
    monkeypatch.setattr(ds.db, "big_prints", lambda sym, b, ses, floor: seen.append(b) or [])
    ds.rows("SPY", DAY, BOUNDS)
    a, b = seen[0]
    assert a - ds.db.PRE_OPEN == pd.Timestamp("2026-12-22 21:00", tz=ad.NY) and b + ds.db.AFTER_CLOSE == pd.Timestamp(f"{DAY} 20:00", tz=ad.NY)


def test_reconcile_adopts_archive(tape):
    import io

    import dark_trades_store as ds
    import option_trades_store as os_
    ns = lt.sides.trade_ns("2026-12-23T15:00:00.123456789Z")
    a, b = "NVDA270115C00200000", "NVDA270115C00210000"
    tape.options.add([tape.option_trade(trade(a, 10, 2000))])
    tape.dark.add([(("SPY", ns, 700.0, 9000.0), {"ns": ns, "ticker": "SPY", "price": 700.0, "size": 9000.0, "money": 6.3e6, "side": "bear", "when": "", "ultra": False, "time": "10:00:00"})])

    def opt(sym, k, side):
        return dict(zip(os_.COLS, [DAY, "10:00:00.123", "NVDA", sym, "2027-01-15", "看涨", k, 10.0, 2000, 2000000, "", "I", None, None, side], strict=True))

    def dark(at, when, size, side, void=""):
        return dict(zip(ds.COLS, [DAY, at, "SPY", when, 700.0, size, round(700.0 * size), "", void, None, None, side], strict=True))
    files = {"option_trades": pd.DataFrame([opt(a, 200, "看多"), opt(b, 210, "不明")]),
             "darkpool_trades": pd.DataFrame([dark("10:00:00.123", "盘中", 9000.0, "偏买"), dark("21:05:00.000", "夜盘", 2000.0, "偏卖"), dark("11:00:00.000", "盘中", 9000.0, "偏买", "是")])}

    def archive(box, day):
        f = io.BytesIO()
        files[box].to_csv(f, index=False)
        return f.getvalue()
    tape.archive = archive
    tape.sync()
    assert tape.option_sync == "和私库一致 2 笔（刚补 1 笔）"
    for _ in range(2):  # 重复对账结果不变
        tape.sync()
        assert {r["symbol"]: r["side"] for r in tape.options.all()} == {a: "bull", b: "unk"} and tape.option_sync == "和私库一致 2 笔"
        assert [(r["when"], r["side"]) for r in tape.dark.all()] == [("", "bull"), ("夜盘", "bear")] and tape.dark_sync == "和私库一致 2 笔"
    assert tape.dark.all()[1]["ns"] == lt.sides.trade_ns("2026-12-23T02:05:00Z")


def test_open_sealed_reads_recorder_format(monkeypatch):
    pytest.importorskip("cryptography")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "k")
    blob = lt.sides.seal({"quotes": {"a": [1, 2, 3]}, "spans": []})
    assert lw.open_sealed(blob)["quotes"] == {"a": [1, 2, 3]}
    monkeypatch.setenv("APCA_API_SECRET_KEY", "other")
    with pytest.raises(ValueError, match="钥匙"):
        lw.open_sealed(blob)


def test_combo_legs_become_one_row_without_direction():
    def leg(i, ms, strike, right, multi=True, ultra=False, ticker="SPX"):
        return {"id": i, "ns": 10**12 + ms * 1_000_000, "ticker": ticker, "strike": strike, "right": right, "exp": "2027-12-17", "size": 500, "money": 5e6, "multi": multi, "side": "bull", "ultra": ultra}
    rows = [leg(5, 900, 7000, "C"), leg(4, 160, 7000, "C", ultra=True), leg(3, 100, 7100, "C", multi=False), leg(2, 60, 7000, "C"), leg(1, 0, 7000, "P")]
    got = lt.merge_combos(rows)
    assert [r["id"] for r in got] == [5, 1, 3]
    g = got[1]
    assert g["side"] == "combo" and g["ultra"] and g["money"] == 15e6 and [(x["strike"], x["right"], x["size"]) for x in g["legs"]] == [(7000, "C", 1000), (7000, "P", 500)]
    assert got[2]["side"] == "bull" and rows[1]["side"] == "bull"  # 原始记录不变
    json.dumps(got)


def test_window_file_list_is_complete():
    root = Path(__file__).resolve().parents[1]
    files = (root / "windows/window-files.txt").read_text().split()
    assert all((root / f).is_file() for f in files)
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as d:  # 只有名单里的文件也能启动
        for f in files:
            (Path(d) / f).parent.mkdir(parents=True, exist_ok=True)
            (Path(d) / f).write_bytes((root / f).read_bytes())
        subprocess.run([sys.executable, "scripts/live_window.py", "--help"], cwd=d, check=True, capture_output=True)


def test_first_trade_of_cold_contract_gets_side(tape, monkeypatch):
    s, now = "NVDA270115C00200000", lt.time.time_ns()
    t = trade(s, 10, 2000, pd.Timestamp(now - 5_000_000_000, tz="UTC").isoformat())
    ns = lt.sides.trade_ns(t["time"])
    tape.opt_bounds = (pd.Timestamp.now(tz=ad.NY) - pd.Timedelta(hours=1), pd.Timestamp.now(tz=ad.NY) + pd.Timedelta(hours=1))
    tape.paths = {}
    monkeypatch.setattr(lt.of, "big_trades", lambda *a: [t])

    def snap(at):
        def run(names):
            tape.market_ns = now
            tape.quotes[s].append(([9.0, 10.0, at], now))
        return run
    for at, want in ((ns - 1, "bull"), (ns + 10**9, "bull"), (ns + 3 * 10**9, "unk")):  # 早于成交、晚 1 秒可用，晚 3 秒不猜
        tape.options, tape.quotes = lt.Book(), lt.defaultdict(lt.deque)
        monkeypatch.setattr(tape, "snap", snap(at))
        tape.fetch_options([s], tape.opt_bounds[0], True)
        assert tape.options.all()[0]["side"] == want
