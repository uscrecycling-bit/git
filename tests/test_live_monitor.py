import base64
import json
import subprocess

import pandas as pd
import pytest

from quant_lab import alpaca_data as ad
from quant_lab import live_monitor as lm

T = lambda s: pd.Timestamp(f"2026-12-23 {s}", tz=ad.NY)  # noqa: E731
BOUNDS = (T("09:30"), T("16:00"))


def test_windows_are_contiguous_and_not_overlapping():
    a, b, c, d = (lm.window(T(t), BOUNDS) for t in ("10:15", "12:20", "14:12", "16:13"))
    assert a["start"] == BOUNDS[0] and a["end"] == b["start"] == T("10:12")
    assert b["end"] == c["start"] == T("12:12") and not c["final"]
    assert d["final"] and d["start"] == BOUNDS[0] and d["end"] == T("16:13")


def test_window_manual_or_between_slots_uses_open_to_now():
    assert lm.window(T("10:05"), BOUNDS)["end"] == T("10:05")
    assert lm.window(T("12:20"), BOUNDS, manual=True)["start"] == BOUNDS[0]


def test_ma_cross_against_previous_close_and_slot_price():
    closes = [100.0] * 199 + [99.0]
    up = lm.ma_view(closes, 101.0, None)
    assert up[20]["cross"] == up[200]["cross"] == "上穿"
    assert lm.ma_view(closes, 101.0, 100.5)[20]["cross"] == ""
    assert lm.ma_view(closes, 98.0, 101.0)[50]["cross"] == "跌破"
    assert lm.ma_view(closes[:30], 98.0, None)[50]["gap"] is None


def test_dark_row_day_total_and_new_ultra(monkeypatch):
    seen = {}

    def fake(symbol, b, session=None):
        seen["b"] = b
        base = {"price": 100.0, "size": 1e6, "conditions": [], "void": False, "prev_price": 99.0}
        return [{**base, "time": T("07:40"), "notional": 3.5e8, "price": 99.0, "conditions": ["T", "W"]}, {**base, "time": T("09:40"), "notional": 6e7}, {**base, "time": T("10:00"), "notional": 6e7}, {**base, "time": T("10:01"), "notional": 1e7},
                {**base, "time": T("10:12"), "notional": 6e7}, {**base, "time": T("10:02"), "notional": 6e7, "void": True}]
    monkeypatch.setattr(lm.db, "big_prints", fake)
    monkeypatch.setattr(lm.db, "prior_quote", lambda *a: {"bp": 99.0, "ap": 100.0})
    got = lm.dark_row("SPY", BOUNDS, {"start": T("09:50"), "end": T("10:12")})
    assert (got["trades"], got["ref_ultra_buy"], got["ref_big_buy"]) == (4, 2, 1)
    assert (got["pre_trades"], got["pre_notional"], got["notional"]) == (1, 3.5e8, 4.8e8)
    assert [(p["time"], p["ref"]) for p in got["new"]] == [("10:00", "buy")]
    assert len(got["prints"]) == 4
    whole = lm.dark_row("SPY", BOUNDS, {"start": BOUNDS[0], "end": T("10:12")})
    assert [(p["time"], p["when"]) for p in whole["new"]] == [("07:40", "盘前"), ("09:40", ""), ("10:00", "")]
    assert seen["b"][0] - lm.db.PRE_OPEN == BOUNDS[0] - lm.NIGHT and seen["b"][1] + lm.db.AFTER_CLOSE == T("10:12")


def result(**kw):
    index = [{"ticker": "SPY", "price": 700.0, "chg": 0.01, "ma": lm.ma_view([690.0] * 200, 700.0, 699.0)}]
    return {"status": "ok", "day": "2026-12-23", "start": "09:30", "end": "10:12", "slot": "10:12", "final": False,
            "index": index, "dark": [], "board": [], "options": [], "failed": []} | kw


def test_push_only_on_news_or_final():
    assert not lm.render(result())["push"]
    assert lm.render(result(final=True))["push"]
    dark = [{"ticker": "SPY", "time": "10:00", "price": 700.0, "notional": 6e7, "ref": "sell", "after": False, "special": False}]
    got = lm.render(result(dark=dark, failed=["期权 MU（HTTP 403）"]))
    assert got["push"] and "🔴 SPY" in got["text"] and "未读到" in got["text"] and len(got["push_text"]) <= 195
    assert not lm.render({"status": "closed", "day": "2026-12-25"})["push"]


def test_push_names_biggest_option_trades():
    def trade(sym, premium, multi=False):
        return {"symbol": sym, "expiration": "2027-03-19", "strike": 650.0, "right": "P", "time": "09:42", "size": 30000,
                "premium": premium, "multi": multi, "deep": False, "side": "bear"}
    row = {"ticker": "QQQ", "big_trades": 3, "big_premium": 6.1e7, "multileg_share": 0.1, "single_call_premium": 0, "single_put_premium": 5.8e7,
           "top_single": [trade("A", 5.58e7), trade("A", 2e6)], "top_multi": [trade("B", 3e6, True)], "delayed": False,
           "window": lm.option_board("QQQ", [])}
    got = lm.render(result(options=[row]))
    assert got["push"] and got["push_text"].startswith("10:12 期权大单3笔6100万：🔴QQQ ")
    assert "650看跌 30000张 5580万" in got["push_text"] and got["push_text"].count("30000张") == 1
    assert len(got["push_text"]) <= 195


def test_encrypt_round_trip(tmp_path):
    pytest.importorskip("requests")
    from scripts import alpaca_live_monitor as cli
    key, cert = tmp_path / "k.pem", tmp_path / "c.pem"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", key, "-out", cert, "-days", "1", "-subj", "/CN=t"],
                   check=True, capture_output=True)
    body = json.dumps({"text": "大盘\n第二行"}, ensure_ascii=False).encode()
    lines = cli.encrypt(body, base64.b64encode(cert.read_bytes()).decode())
    assert "大盘" not in "".join(lines)
    out = subprocess.run(["openssl", "cms", "-decrypt", "-binary", "-inform", "DER", "-inkey", key, "-recip", cert],
                         input=base64.b64decode("".join(lines)), check=True, capture_output=True).stdout
    assert out == body


def test_board_image_renders():
    pytest.importorskip("matplotlib")
    from scripts.live_board_image import draw
    row = {"ticker": "SPY", "trades": 3, "notional": 3e9, "ref_lean": "买", "ref_buy_trades": 2, "ref_sell_trades": 1, "ref_buy_notional": 2e9,
           "ref_sell_notional": 1e9, "ref_ultra_buy": 1, "ref_ultra_sell": 0, "ref_big_buy": 1, "ref_big_sell": 1, "latest": "10:01:02"}
    assert draw([row], "2026-12-23", "10:12").startswith(b"\x89PNG") and draw([], "2026-12-23", "10:12")


def test_share_attaches_image_once_and_hides_url(monkeypatch):
    import requests

    from scripts import alpaca_live_monitor as cli
    calls = []

    class R:
        status_code = 200
    monkeypatch.setattr(requests, "post", lambda url, data, files, timeout: calls.append((data, files)) or R())
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://example.test/secret")
    text = "\n".join(["大单" * 50] * 30)
    assert cli.share({"text": text, "png": base64.b64encode(b"x").decode()}) == "已发送"
    assert len(calls) > 1 and "files[0]" in calls[-1][1] and [bool(f) for _, f in calls] == [False] * (len(calls) - 1) + [True]
    R.status_code = 404
    assert cli.share({"text": "a"}) == "失败（HTTP 404）"
    monkeypatch.delenv("DISCORD_WEBHOOK_URL")
    assert "没有设置" in cli.share({"text": "a"})


def test_names_exclude_user_removed():
    from scripts import alpaca_live_monitor as cli
    got = cli.names()
    assert not {"BIL", "PANW"} & set(got) and {"SPY", "MU", "SGOV"} <= set(got) and len(got) == len(set(got))


def test_flow_nets_on_exchange_only(monkeypatch):
    from quant_lab import live_flow as lf
    idx = pd.DatetimeIndex([T("09:31"), T("09:32"), T("11:30"), T("11:31")])
    tr = pd.DataFrame({"price": [100.0, 101.0, 100.0, 102.0], "size": [1000, 3000, 1000, 9000], "exchange": ["V", "V", "V", "D"],
                       "conditions": [[], [], [], []]}, index=idx)
    monkeypatch.setattr(ad, "trades", lambda *a, **k: tr)
    r = lf.one("SPY", BOUNDS, T("12:00"), 100.0)
    assert r["net"] == 303_000 - 100_000 and r["big"] == 303_000 and r["last_hour"] == -100_000
    assert r["chg"] == pytest.approx(0.02)
    text = lf.render({"status": "ok", "day": "2026-12-23", "end": "12:00", "rows": {"SPY": r}, "failed": ["XLK（HTTP 403）"]})["text"]
    assert "标普500SPY +2.00%" in text and "未读到" in text


def test_sector_state_and_text():
    spy = [100.0] * 21
    assert lm.sector_state([100.0] * 20 + [101.0], spy)["state"] == "领先"
    assert lm.sector_state([100.0] * 15 + [105.0] * 5 + [101.0], spy)["state"] == "转弱"
    assert lm.sector_state([110.0] * 15 + [100.0] * 5 + [101.0], spy)["state"] == "改善"
    assert lm.sector_state([100.0] * 20 + [99.0], spy)["state"] == "落后"
    rows = [{"ticker": t, "name": n, "chg": i / 1000, "x5": 0.01, "x20": 0.02, "state": "领先", "before": "领先" if i else "落后"}
            for i, (t, n) in enumerate(lm.SECTORS.items())]
    got = lm.render(result(sectors=rows))
    assert "今天强：必需消费+1.1%" in got["text"] and "今天弱：通信+0.0%" in got["text"] and "通信 落后→领先" in got["text"]
    assert not got["push"]


def test_sector_rows_align_and_report_missing(monkeypatch):
    days = pd.bdate_range("2026-11-20", "2026-12-22", tz=ad.NY)

    def bars(names, start, end=None, timeframe="1Day", session=None):
        if timeframe == "1Min":
            return {s: pd.DataFrame({"Close": [101.0 if s == "XLC" else 100.0, 999.0]}, index=[T("10:11"), T("10:12")]) for s in names}
        return {s: pd.DataFrame({"Close": 100.0}, index=days) for s in names if s != "XLB"}
    monkeypatch.setattr(ad, "bars", bars)
    rows = {r["ticker"]: r for r in lm.sector_rows(T("10:14"), BOUNDS, {"start": BOUNDS[0], "end": T("10:12")})}
    assert rows["XLC"]["chg"] == pytest.approx(0.01) and rows["XLC"]["state"] == "领先" and rows["XLB"]["error"]


def test_stock_bars_rejects_bad_symbol_and_serializes(monkeypatch):
    from scripts import alpaca_live_monitor as cli
    monkeypatch.setattr(ad, "bars", lambda sym, *a, **k: {sym: pd.DataFrame({"Volume": [1.5]}, index=pd.DatetimeIndex([T("10:00")]))})
    # Calendar and dark-pool reads must not touch the network. A blocked call used to hang this test on Windows.
    monkeypatch.setattr(cli.ss, "session_schedule", lambda *a, **k: {})
    monkeypatch.setattr(cli, "dark_rows", lambda *a, **k: [])
    assert cli.stock_bars("A;B", T("10:05"))["text"] == "股票代码不对"
    done = {}

    def run():
        done["m5"] = cli.stock_bars("SPCX", T("10:05"))["m5"]

    worker = __import__("threading").Thread(target=run, daemon=True)
    worker.start()
    worker.join(8)
    assert not worker.is_alive(), "stock_bars hung"
    assert json.dumps(done["m5"]).endswith("1.5]]")


def test_stock_bars_pace_uses_same_time_of_day(monkeypatch):
    from scripts import alpaca_live_monitor as cli
    idx = [pd.Timestamp(f"2026-12-{d} {t}", tz=ad.NY) for d in (22, 23) for t in ("09:30", "10:00", "15:55") if not (d == 23 and t == "15:55")]
    monkeypatch.setattr(ad, "bars", lambda sym, *a, **k: {sym: pd.DataFrame({"Volume": [1.0] * len(idx)}, index=pd.DatetimeIndex(idx))})
    assert cli.stock_bars("SPCX", T("10:03"))["pace"] == [["2026-12-22", 1.0, 3.0], ["2026-12-23", 1.0, 2.0]]


def test_option_row_splits_by_expiration(monkeypatch):
    monkeypatch.setattr(ad, "bars", lambda *a, **k: {})
    c, q = "SPY261223C00700000", "SPY270115P00700000"
    monkeypatch.setattr(lm.of, "chain", lambda *a, **k: {c: {"volume": 100, "premium": 5e6}, q: {"volume": 100, "premium": 5e6}})
    rows = [{"symbol": c, "premium": 3e6, "size": 10, "multi": False, "time": "2026-12-23T15:00:00Z", "price": 300.0},
            {"symbol": q, "premium": 4e6, "size": 10, "multi": True, "time": "2026-12-23T15:01:00Z", "price": 400.0}]
    monkeypatch.setattr(lm.of, "big_trades", lambda *a, **k: rows)
    monkeypatch.setattr(ad, "_get", lambda *a, **k: {"trade": {"p": 710.0}})
    r = lm.option_row("SPY", "2026-12-23", {"start": BOUNDS[0], "end": T("12:00")}, set(), set(), BOUNDS)
    assert (r["board"]["unk_big"], r["board"]["bull_big"], r["board"]["latest"]) == (2, 0, "10:01:00")
    assert r["by_exp"]["2026-12-23"]["C"] == 3e6 and r["by_exp"]["2027-01-15"]["multi"] == 4e6
    assert len(r["contracts"]) == 2 and json.dumps(r)


def test_option_board_window_vs_day_and_image(monkeypatch):
    pytest.importorskip("matplotlib")
    from scripts.live_board_image import draw_options
    q = "SPX261224C07300000"
    monkeypatch.setattr(ad, "bars", lambda *a, **k: {})
    monkeypatch.setattr(lm.of, "chain", lambda *a, **k: {q: {"volume": 100, "premium": 5e7}})
    rows = [{"symbol": q, "premium": v, "size": 10, "multi": False, "time": t, "price": 1.0} for v, t in ((2e7, "2026-12-23T15:00:00Z"), (3e6, "2026-12-23T16:00:00Z"), (1.5e6, "2026-12-23T16:01:00Z"))]
    monkeypatch.setattr(lm.of, "big_trades", lambda *a, **k: rows)
    monkeypatch.setattr(ad, "_get", lambda url, *a, **k: {"trade": {"p": 730.0}} if "/SPY/" in url else {})
    r = lm.option_row("SPX", "2026-12-23", {"start": T("10:30"), "end": T("12:00")}, set(), set(), BOUNDS)
    assert r["big_trades"] == 2 and r["board"]["trades"] == 3 and r["board"]["unk_ultra"] == 1 and r["spot"] == 7300
    assert draw_options([r["board"]], "2026-12-23", "12:00").startswith(b"\x89PNG") and draw_options([], "2026-12-23", "12:00")


def test_option_row_matches_reference_definition(monkeypatch):
    """样图口径：≥100 万、价内 ≤5%；深度价内和小单不算。"""
    monkeypatch.setattr(ad, "bars", lambda *a, **k: {})
    syms = {"SPY261224C00700000": 2e6, "SPY261224C00690000": 9e6, "SPY261224P00765000": 1e6, "SPY261224P00700000": 9e5}
    monkeypatch.setattr(lm.of, "chain", lambda *a, **k: {c: {"volume": 100, "premium": 1e7} for c in syms})
    monkeypatch.setattr(lm.of, "big_trades", lambda *a, **k: [{"symbol": c, "premium": v, "size": 1, "multi": False, "time": "2026-12-23T15:00:00Z", "price": 1.0}
                                                              for c, v in syms.items()])
    monkeypatch.setattr(ad, "_get", lambda *a, **k: {"trade": {"p": 730.0}})
    b = lm.option_row("SPY", "2026-12-23", {"start": BOUNDS[0], "end": T("12:00")}, set(), set(), BOUNDS)["board"]
    assert (b["trades"], b["calls"], b["puts"], b["premium"]) == (2, 1, 1, 3e6)


def test_deep_uses_price_at_trade_time(monkeypatch):
    """样图核对：成交时价内 5.6%，收盘时 4.8%，不算大单。"""
    q = "IWM270917P00280000"
    monkeypatch.setattr(lm.of, "chain", lambda *a, **k: {q: {"volume": 1, "premium": 2e7}})
    monkeypatch.setattr(lm.of, "big_trades", lambda *a, **k: [{"symbol": q, "premium": 1.1e7, "size": 1, "multi": True, "time": "2026-12-23T15:27:32Z", "price": 1.0}])
    monkeypatch.setattr(ad, "bars", lambda *a, **k: {"IWM": pd.DataFrame({"Close": [264.9, 267.1]}, index=[T("10:26"), T("15:59")])})
    r = lm.option_row("IWM", "2026-12-23", {"start": BOUNDS[0], "end": T("16:12")}, set(), set(), BOUNDS)
    assert r["board"]["trades"] == 0 and r["spot"] == 267.1


def test_index_ratio_from_parity(monkeypatch):
    snap = lambda b, a: {"latestQuote": {"bp": b, "ap": a}}  # noqa: E731
    page = {"SPXW261224C07350000": snap(29, 31), "SPXW261224P07350000": snap(19, 21), "SPXW261224C07300000": snap(0, 5)}
    monkeypatch.setattr(ad, "_paged", lambda url, *a, **k: iter([page] if url.endswith("SPXW") else [{}]))
    assert lm.index_ratio("SPX", "2026-12-23", 734.0) == pytest.approx(7360 / 734)
    monkeypatch.setattr(ad, "_paged", lambda *a, **k: iter([{}]))
    assert lm.index_ratio("SPX", "2026-12-23", 734.0) == 10.0


def test_stock_bars_carries_dark_prints(monkeypatch):
    from scripts import alpaca_live_monitor as m
    monkeypatch.setattr(m.ad, "bars", lambda *a, **k: {})
    monkeypatch.setattr(m.ss, "session_schedule", lambda *a: {1: BOUNDS})
    monkeypatch.setattr(m, "dark_rows", lambda s, day, b: [{"代码": s, "时段": "盘前"}])
    assert m.stock_bars("TSLA", T("12:20"))["dark"] == [{"代码": "TSLA", "时段": "盘前"}]
