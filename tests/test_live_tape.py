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
    assert tape.option_trade(trade("NVDA270115C00200000", 10, 100)) is None  # 不到 20 万
    assert tape.option_trade(trade("NVDA270115C00180000", 25, 1000))[1]["deep"]  # 价内超过 5%
    _, r = tape.option_trade(trade("SPXW261223C07000000", 60, 1000))
    assert r["ticker"] == "SPX" and not r["ultra"] and not r["deep"] and r["side"] == "unk"
    assert tape.option_trade(trade("NVDA270115C00200000", 10, 5000))[1]["ultra"]


def test_side_uses_quote_before_trade_only(tape):
    s, ns = "NVDA270115C00200000", 10_000_000_000
    tape.quotes[s].append(([9.0, 10.0, ns - 5], ns - 1))
    tape.quotes[s].append(([11.0, 12.0, ns + 5], ns + 9))  # 成交之后的报价不能用

    def side(right, at):
        row = {"symbol": s, "right": right, "price": 10.0, "ns": at, "size": 1, "side": "unk", "q": [None, None]}
        tape.judge(row)
        return row["side"]
    assert side("C", ns) == "bull" and side("P", ns) == "bear"
    assert side("C", ns + 60_000_000_000) == "unk"  # 太旧


def test_dark_keeps_premarket_and_drops_cancelled(tape, monkeypatch):
    rows = [{"t": "2026-12-23T04:00:00Z", "x": "D", "p": 700.0, "s": 2000}, {"t": "2026-12-23T13:30:00Z", "x": "D", "p": 700.0, "s": 2000},
            {"t": "2026-12-23T13:00:00Z", "x": "D", "p": 700.0, "s": 10000}, {"t": "2026-12-23T15:00:00Z", "x": "D", "p": 700.1, "s": 80000},
            {"t": "2026-12-23T15:00:01Z", "x": "V", "p": 700.1, "s": 80000}, {"t": "2026-12-23T15:00:02Z", "x": "D", "p": 700.1, "s": 80000, "u": "canceled"}]
    monkeypatch.setattr(lt.ad, "_paged", lambda *a: iter([{"SPY": rows}]))
    monkeypatch.setattr(lt.db, "prior_quote", lambda *a: {"bp": 700.0, "ap": 700.1})
    tape.dark_trades(["SPY"], *BOUNDS)
    tape.dark_trades(["SPY"], *BOUNDS)  # 重复查不会变多
    with lt.ThreadPoolExecutor(2) as ex:
        tape.color_dark(ex)
    s = tape.state()
    assert [(r["when"], r["side"], r["ultra"]) for r in s["dark"]] == [("", "bull", True), ("盘前", "bear", False), ("盘前", "bear", False), ("夜盘", "bear", False)]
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
    assert "SQRC看盘".encode() in op.open(url).read()
    got = json.loads(op.open(url + "/data").read())
    assert got["options"] and got["top"] == [r["ticker"] for r in got["index"]] == lt.TOP
    with pytest.raises(urllib.error.HTTPError):
        op.open(urllib.request.Request(url + "/data", headers={"Host": "evil.example"}))
    s.shutdown()


def test_phone_host_only_when_set(monkeypatch):
    monkeypatch.delenv("WINDOW_HOST", raising=False)
    assert {"127.0.0.1:8765", "localhost:8765"} <= lw.hosts(8765)
    assert not any(h.startswith("pc") for h in lw.hosts(8765))  # 没设 WINDOW_HOST 就不认 Tailscale 名字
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


def test_dark_store_keeps_one_million(monkeypatch):
    import dark_trades_store as ds
    floors, p = [], {"time": pd.Timestamp(f"{DAY} 11:00", tz=ad.NY), "price": 700.0, "size": 1500.0, "notional": 1.05e6, "conditions": [], "void": False, "prev_price": 699.0}
    monkeypatch.setattr(ds.db, "big_prints", lambda sym, b, ses, floor: floors.append(floor) or [p])
    monkeypatch.setattr(ds.db, "prior_quote", lambda *a: None)
    assert [r["成交额"] for r in ds.rows("SPY", DAY, BOUNDS)] == [1_050_000] and floors == [1_000_000]


def test_reconcile_adopts_archive(tape):
    import io

    import dark_trades_store as ds
    import option_trades_store as os_
    ns = lt.sides.trade_ns("2026-12-23T15:00:00.123456789Z")
    a, b = "NVDA270115C00200000", "NVDA270115C00210000"
    tape.options.add([tape.option_trade(trade(a, 10, 2000))])
    tape.dark.add([(("SPY", ns, 700.0, 9000.0), {"ns": ns, "ticker": "SPY", "price": 700.0, "size": 9000.0, "money": 6.3e6, "side": "bear", "when": "", "ultra": False, "time": "10:00:00"})])

    def opt(sym, k, side):
        return dict(zip(os_.COLS, [DAY, "10:00:00.123", "NVDA", sym, "2027-01-15", "看涨", k, 10.0, 2000, 2000000, "", "I", None, None, side, 5000, "", "", ""], strict=True))

    def dark(at, when, size, side, void=""):
        return dict(zip(ds.COLS, [DAY, at, "SPY", when, 700.0, size, round(700.0 * size), "", void, None, None, side], strict=True))
    files = {"option_trades": pd.DataFrame([opt(a, 200, "看多"), opt(b, 210, "不明")]),
             "darkpool_trades": pd.DataFrame([dark("10:00:00.123", "盘中", 9000.0, "偏买"), dark("21:05:00.000", "夜盘", 2000.0, "偏卖"), dark("11:00:00.000", "盘中", 9000.0, "偏买", "是")])}

    def archive(box, day):
        if box not in files:
            return None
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


def leg(sym, price, size, side="unk", multi=True, at="2026-12-23T15:00:00.123456789Z", **more):
    ns = lt.sides.trade_ns(at)
    k = lt.of.parse(sym)
    money = price * size * 100
    row = {"ns": ns, "time": "10:00:00", "ticker": lt.ROOT_OF[lt.of.OCC.match(sym)[1]], "right": k["right"], "strike": k["strike"], "exp": k["expiration"], "price": price, "size": size,
           "money": money, "multi": multi, "symbol": sym, "side": side, "q": [None, None], "deep": False, "how": "", "ultra": False} | more
    return (sym, ns, price, size), row


def made(tape):
    tape.made = (-1, 0.0)
    tape.combine()
    return tape.orders


def test_combo_becomes_one_order_with_small_leg_and_net_side(tape):
    a, b = "NVDA270115C00200000", "NVDA270115C00210000"
    tape.options.add([leg(a, 10.0, 1500, "mid", q=[9.8, 10.05]), leg(b, 4.0, 1500, "mid", q=[3.98, 4.2])])  # 第二条腿只有 60 万
    [o] = made(tape)
    assert (o["name"], o["side"], o["money"]) == ("Call Spread", "bull", 2.1e6) and [x["strike"] for x in o["legs"]] == [200, 210]
    s = tape.state()
    assert s["option_total"][0]["bull"] == 2.1e6 and s["option_total"][0]["combo"] == 0 and s["option_total"][0]["n"] == 1
    json.dumps(s)
    text = tape.ticket(o["id"])
    line = s["options"][0]["line"]
    assert line == "付 90 万，涨过 206.00 才赚 · 23 天到期"
    assert "Call Spread" in text and "Net debit" in text and tape.ticket(999) == "这张单已经更新，请再点一次。"


def test_small_or_deep_orders_are_hidden(tape):
    a, b = "NVDA270115C00200000", "NVDA270115C00100000"
    tape.options.add([leg(a, 3.0, 1000, multi=False), leg(b, 100.0, 1000, multi=False, deep=True)])
    assert made(tape) == [] and len(tape.options.rows) == 2
    tape.options.add([leg("SPXW261223C07000000", 15.0, 1000, multi=False)])  # SPX 要 200 万
    assert made(tape) == []
    tape.options.add([leg(a, 10.0, 1000, "bull", multi=False)])
    assert [(o["name"], o["side"]) for o in made(tape)] == [("Call", "bull")]


def test_order_updates_when_side_arrives(tape):
    a = "NVDA270115C00200000"
    tape.options.add([leg(a, 10.0, 1000, multi=False)])
    assert made(tape)[0]["side"] == "unk"
    ns = lt.sides.trade_ns("2026-12-23T15:00:00.123456789Z")
    tape.snapshots = lambda day: {"quotes": {lt.sides.key(a, ns, 10.0, 1000): [9.0, 10.0, ns - 1]}}
    tape.use_recorded()
    [o] = made(tape)
    line = tape.state()["options"][0]["line"]
    assert line == "买 Call，涨过 210.00 才赚 · 23 天到期"
    assert o["side"] == "bull" and "Bid 9.00 / Ask 10.00" in tape.ticket(o["id"])


def test_new_prints_get_color_newest_first(tape, monkeypatch):
    asked = []
    monkeypatch.setattr(lt.db, "prior_quote", lambda s, t, ses: asked.append(t) or {"bp": 699.0, "ap": 700.0})
    rows = [{"t": f"2026-12-23T15:{i:02d}:00Z", "x": "D", "p": 700.0, "s": 2000} for i in range(20)]
    monkeypatch.setattr(lt.ad, "_paged", lambda *a: iter([{"SPY": rows}]))
    tape.dark_trades(["SPY"], *BOUNDS)
    with lt.ThreadPoolExecutor(1) as ex:
        tape.color_dark(ex)
        assert len(asked) == lt.COLORS and asked[0].minute == 19
        tape.color_dark(ex)
    text = tape.dark_ticket(tape.dark.all()[0]["id"])
    assert "2,000 股 @700" in text and "买价 699.00 / 卖价 700.00，成交靠近卖价" in text and "今天 20 笔 $28.0M" in text
    assert tape.state()["dark"][0]["line"] == "2,000 股 · 靠近卖价"
    assert len(asked) == 20 and tape.colorless == [] and {r["side"] for r in tape.dark.all()} == {"bull"}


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


def test_unclear_combo_gets_estimated_lean(tape):
    near, far = "NVDA270115C00200000", "NVDA270219C00230000"
    tape.options.add([leg(near, 10.0, 1000, "bull"), leg(far, 5.0, 1000, "bear")])  # 买近月平价、卖远月价外：偏多
    [o] = made(tape)
    assert (o["name"], o["lean"], o["side"], o["tilt"]) == ("Call Diagonal / Roll", "Bullish", "bull", True)
    got = tape.state()["options"][0]
    assert got["line"].startswith("整张偏多（估算）") and got["name"] == "看涨对角或移仓" and tape.state()["option_total"][0]["bull"] == o["money"]
    tape.options, tape.cache = lt.Book(), {}
    tape.options.add([leg(near, 10.0, 1000, "mid"), leg(far, 5.0, 1000, "bear")])  # 有一条腿不清楚就不估
    assert made(tape)[0]["side"] == "combo"


def test_tags_are_explained_in_chinese(tape):
    a = "NVDA270115C00200000"
    for i in range(3):
        tape.options.add([leg(a, 10.0, 1000 + i, "bull", multi=False, how="SWEEP", q=[9.0, 10.0])])
    o = made(tape)[0]
    assert tape.state()["options"][0]["tag"] == "扫单 · 拆单 3 笔"
    text = tape.ticket(o["id"])
    assert "SPLIT 3x = 拆单：一张大单拆成几笔" in text and "SWEEP = 扫单" in text and "FLOOR =" not in text and "ASK = 靠近卖价" in text


def test_pin_bets_are_yellow_with_price(tape):
    a, b, c = (f"NVDA270115C00{k}000" for k in (190, 200, 210))
    tape.options.add([leg(a, 16.0, 500, "bull"), leg(b, 10.0, 1000, "bear"), leg(c, 6.0, 500, "bull")])
    [o] = made(tape)
    assert o["side"] == "pin" and tape.state()["options"][0]["line"].startswith("赌停在 200 附近") and tape.state()["option_total"][0]["pin"] == o["money"]
    tape.options, tape.cache = lt.Book(), {}
    tape.options.add([leg(c, 6.0, 1000, "bear"), leg("NVDA270115P00190000", 5.0, 1000, "bull")])
    assert made(tape)[0]["side"] == "pin" and tape.state()["options"][0]["line"].startswith("赌停在 190–210 之间")


def test_plain_sentences():
    def say(right, act, multi=False, **more):
        o = {"multi": multi, "side": "x", "lean": "x", "name": "x", "size": 100, "legs": [{"right": right, "strike": 100.0, "act": act, "money": 5.0 * 100 * 100, "size": 100, "exp": "2027-01-15"}]} | more
        return lt.order_line(o, lt.date(2026, 12, 23))
    assert say("C", -1) == "卖 Call，不涨过 105.00 就赚 · 23 天到期" and say("P", 1) == "买 Put，跌破 95.00 才赚 · 23 天到期"
    assert say("P", -1) == "卖 Put，不跌破 95.00 就赚 · 23 天到期" and say("C", 0) == "买还是卖，分不清 · 23 天到期"
    low, high = ({"right": "C", "strike": k, "act": 0, "money": m * 100 * 1000, "size": 1000, "exp": "2026-12-23"} for k, m in ((750.0, 2.4), (765.0, 0.28)))
    assert say("C", 0, True, name="Call Spread", lean="Bearish", size=1000, legs=[low, high]) == "收 21 万，不涨过 752.12 就赚 · 今天到期"
    assert say("C", 0, True, lean="Unclear") == "分不清 · 23 天到期"


def option(right, strike, price, act, size=1000, exp="2027-01-15"):
    return {"right": right, "strike": strike, "act": act, "money": price * 100 * size, "size": size, "exp": exp, "at": "", "symbol": f"{right}{strike}"}


def test_payoff_matches_template_examples():
    def stats(name, lean, *legs):
        return dict(lt.payoff({"name": name, "lean": lean, "legs": list(legs)}, 740.0)["stats"])
    got = stats("Call Spread", "Bearish", option("C", 750.0, 2.40, -1, 27890), option("C", 765.0, 0.28, 0, 27890))  # 有一条腿在中间价，按整张判断补齐
    assert got == {"净收": "591 万", "保本": "752.12", "最多赚": "591 万", "最多亏": "3,592 万"}
    got = stats("Put Butterfly", "Pin at middle", option("P", 680.0, 64.77, 0, 199), option("P", 690.0, 69.15, -1, 398), option("P", 700.0, 73.73, 1, 199))
    assert got == {"净付": "3,980 美元", "保本": "680.20 / 699.80", "最多赚": "20 万", "最多亏": "3,980 美元"}
    got = stats("Risk Reversal", "Bearish", option("P", 7000.0, 294.05, 1), option("C", 8000.0, 374.28, -1))
    assert got == {"净收": "802 万", "保本": "8,080.23", "最多赚": "跌越多赚越多", "最多亏": "无上限"}
    assert stats("Call", "Bullish", option("C", 750.0, 10.0, 1)) == {"净付": "100 万", "保本": "760.00", "最多赚": "涨越多赚越多", "最多亏": "100 万"}
    assert stats("Put", "Bullish", option("P", 700.0, 10.0, -1)) == {"净收": "100 万", "保本": "690.00", "最多赚": "100 万", "最多亏": "跌越多亏越多"}
    assert lt.payoff({"name": "Call", "lean": "Unclear", "legs": [option("C", 750.0, 10.0, 0)]}, 740.0) is None
    assert lt.payoff({"name": "Call Calendar", "lean": "Unclear", "legs": [option("C", 750.0, 10.0, 1), option("C", 750.0, 20.0, -1, exp="2027-02-19")]}, 740.0) is None


def test_state_lists_every_large_order_of_the_day(tape):
    tape.set_watchlist(["NVDA", "SPY"])
    for i in range(350):
        px = 10.0 + (i % 9) * 0.01
        size = 1200
        at = f"2026-12-23T14:{i // 60:02d}:{i % 60:02d}.123456789Z"
        got = tape.option_trade({"symbol": "NVDA270115C00200000", "premium": px * size * 100, "size": size,
                                 "multi": False, "time": at, "price": px, "codes": ""})
        assert got is not None
        tape.options.add([got])
        ns = lt.sides.trade_ns(at)
        dark_px, dark_sz = 700.0, 2000.0 + i
        tape.dark.add([(("SPY", ns, dark_px, dark_sz),
                        {"ns": ns, "time": f"09:{i // 60:02d}:{i % 60:02d}", "ticker": "SPY", "price": dark_px,
                         "size": dark_sz, "money": dark_px * dark_sz, "when": "", "side": "bull", "ultra": False})])
    s = tape.state()
    assert s["option_count"] == 350 and len(s["options"]) == 350
    assert s["dark_count"] == 350 and len(s["dark"]) == 350
    assert s["options"][-1]["time"] <= s["options"][0]["time"]


def test_card(tape):
    a, b = "NVDA270115C00200000", "NVDA270115C00210000"
    tape.options.add([leg(a, 10.0, 1500, "mid", q=[9.8, 10.05]), leg(b, 4.0, 1500, "mid", q=[3.98, 4.2])])
    [o] = made(tape)
    c = tape.card(o["id"])
    json.dumps(c)
    assert (c["badge"], c["word"], c["say"], c["spot"]) == ("🟢 偏多", "看涨价差", "付 90 万，涨过 206.00 才赚 · 23 天到期", 200.0) and [x["act"] for x in c["legs"]] == ["买", "卖"]
    assert c["payoff"]["points"][1][0] == 200.0 and "Net debit" in c["full"] and "error" in tape.card(999)
