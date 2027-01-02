import json

import pytest

from scripts import live_window as lw
from scripts import refresh_gex_walls as rg


def opt(root, ymd, cp, k, oi, iv=0.2):
    return {"option": f"{root}{ymd}{cp}{int(k * 1000):08d}", "open_interest": oi, "iv": iv, "gamma": 0.01}


def chain():
    out = [opt("SPY", "270115", "P", 480, 900_000, 0.6), opt("SPY", "270115", "P", 700, 60_000),
           opt("SPY", "270115", "P", 720, 20_000), opt("SPY", "270115", "C", 750, 75_000),
           opt("SPY", "270115", "C", 700, 300_000), opt("SPY", "270115", "C", 960, 500_000, 0.5),
           opt("SPY", "261228", "C", 740, 9_000_000)]  # 最后一条已到期
    return {"timestamp": "2026-12-29 15:40:00", "data": {"current_price": 736.0, "options": out + [
        {"option": "垃圾", "open_interest": 5, "iv": 1}, opt("SPY", "270115", "C", 745, None), opt("SPY", "270115", "C", 746, 9e9, 0)]}}


def test_walls_are_near_price_not_far_tail_hedges():
    rows, spot, day = rg.rows_from_chain(chain())
    got = rg.walls_from_chain(rows, spot)
    # 480 Put 和 960 Call 持仓最多，但离现价太远，不是支撑阻力；现价下方的 700 Call 也不能当 Call 墙
    assert (got["call_wall"], got["put_wall"]) == (750.0, 700.0) and day == "2026-12-29"


@pytest.mark.parametrize("js", [{}, {"data": {}}, {"timestamp": "2026-12-29", "data": {"options": []}},
                                {"timestamp": "bad", "data": {"current_price": 5, "options": []}}])
def test_broken_reply_gives_nothing(js):
    assert rg.rows_from_chain(js) == ([], None, "")


def test_payload_prefers_computed_walls_and_falls_back(tmp_path, monkeypatch):
    monkeypatch.setattr(lw, "ROOT", tmp_path)
    folder = tmp_path / "data" / "options_chain"
    folder.mkdir(parents=True)
    for t in ("SPY", "QQQ"):
        (folder / f"{t}.csv").write_text("日期,现价,Call墙,Put墙\n2026-12-29,738.28,750.0,480.0\n", encoding="utf-8")
    (tmp_path / "data" / "gex_levels.json").write_text(json.dumps({"walls": {
        "SPY": {"call_wall": 750, "put_wall": 700, "spot": 736, "as_of": "2026-12-29", "source": "alpaca"}}}), encoding="utf-8")
    walls = lw.oi_walls_payload(["SPY", "QQQ", "ZZZZ"])["walls"]
    assert walls["SPY"]["put_wall"] == 700 and walls["SPY"]["scope"] == "gamma_45d"
    assert walls["QQQ"]["put_wall"] == 480 and walls["QQQ"]["scope"] == "nearest_60d"
    assert walls["ZZZZ"]["call_wall"] is None
    (tmp_path / "data" / "gex_levels.json").write_text("{坏", encoding="utf-8")
    assert lw.oi_walls_payload(["SPY"])["walls"]["SPY"]["put_wall"] == 480


def test_script_writes_only_walls_and_keeps_old_when_offline(tmp_path, monkeypatch):
    monkeypatch.setattr(rg, "ROOT", tmp_path)
    monkeypatch.setattr(rg, "fetch_alpaca", lambda t: {"call_wall": 1.0, "put_wall": 2.0, "spot": 1.5, "source": "alpaca", "as_of": "2026-12-29"} if t == "SPY" else None)
    monkeypatch.setattr(rg, "fetch_yahoo", lambda t: None)
    monkeypatch.setattr("sys.argv", ["x", "--tickers", "SPY", "QQQ"])
    assert rg.main() == 0
    text = (tmp_path / "data" / "gex_levels.json").read_text(encoding="utf-8")
    assert list(json.loads(text)["walls"]) == ["SPY"] and "option" not in text
    monkeypatch.setattr(rg, "fetch_alpaca", lambda t: (_ for _ in ()).throw(OSError("断网")))
    assert rg.main() == 0
    assert json.loads((tmp_path / "data" / "gex_levels.json").read_text(encoding="utf-8"))["walls"]["SPY"]["call_wall"] == 1.0
    assert sorted(p.name for p in (tmp_path / "data").rglob("*") if p.is_file()) == ["gex_levels.json"]


def test_refresh_runs_outside_the_viewer_and_keys_stay_off_the_command_line(monkeypatch):
    seen = {}

    class Done:
        returncode = 0
    monkeypatch.setenv("APCA_API_SECRET_KEY", "secret-x")
    import sys
    from pathlib import Path
    scripts = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts not in sys.path:
        sys.path.append(scripts)
    import window_watchdog
    monkeypatch.setattr(window_watchdog, "market_hours", lambda now: True)
    monkeypatch.setattr(lw.subprocess, "run", lambda args, **kw: seen.update(kw, args=args) or Done())
    assert lw.refresh_walls_once()
    assert "secret-x" not in " ".join(seen["args"])
    monkeypatch.setattr(lw.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(OSError()))
    assert lw.refresh_walls_once() is False


def test_oi_detail_sums_expiry_and_picks_near_walls():
    js = chain()
    js["data"]["options"] += [opt("SPYW", "270115", "P", 700, 5_000), opt("SPY", "270219", "P", 670, 40_000, 0), opt("SPY", "271217", "C", 800, 9e6)]
    d = rg.oi_detail(js)
    assert [e["exp"] for e in d["expiries"]] == ["2027-01-15", "2027-02-19"]  # 已到期和太远的不算
    jan = d["expiries"][0]
    # 合计包含远价位；480 / 960 离现价太远，不进价位表也不当墙；iv=0 的合约仍有持仓，要算
    assert jan["put_oi"] == 985_000 and jan["call_oi"] == 75_000 + 300_000 + 500_000 + 9_000_000_000
    assert jan["put_wall"] == 700 and [s for s in jan["strikes"] if s[0] == 700] == [[700, 65_000, 300_000]]
    assert all(626 < s[0] < 846 for s in jan["strikes"])
    assert d["expiries"][1]["put_oi"] == 40_000 and d["expiries"][1]["call_wall"] is None
    assert rg.oi_detail({}) is None and rg.oi_detail({"timestamp": "2026-12-29", "data": {"current_price": 5}}) is None


def test_oi_endpoint_reads_saved_file_and_says_no_data(tmp_path, monkeypatch):
    monkeypatch.setattr(rg, "ROOT", tmp_path)
    monkeypatch.setattr(lw, "ROOT", tmp_path)
    monkeypatch.setattr(lw, "_oi_cache", {})
    rg.save_details({"SPY": rg.oi_detail(chain())})
    got = lw.oi_detail_payload("spy")
    assert got["ok"] and got["as_of"] == "2026-12-29" and got["expiries"][0]["put_wall"] == 700
    assert lw.oi_detail_payload("QQQ") == {"ticker": "QQQ", "ok": False, "note": "没有数据", "expiries": []}
    for bad in ("", "../../x", "A/B"):
        assert "error" in lw.oi_detail_payload(bad)
    (tmp_path / "data" / "live_window" / "oi" / "SPY.json").write_text("{坏", encoding="utf-8")
    monkeypatch.setattr(lw, "_oi_cache", {})
    assert lw.oi_detail_payload("SPY")["ok"] is False


def test_alpaca_chain_joins_open_interest_iv_and_spot(monkeypatch):
    from datetime import date

    from quant_lab import alpaca_data as ad
    from quant_lab import alpaca_options as ao
    a, b, c = "SPY270115C00750000", "SPY270115P00700000", "SPY270115P00690000"
    monkeypatch.setattr(ao, "_contract_pages", lambda *k: [[
        {"symbol": a, "open_interest": "75000", "open_interest_date": "2026-12-28"},
        {"symbol": b, "open_interest": "60000", "open_interest_date": "2026-12-28"},
        {"symbol": c, "open_interest": None}]])
    monkeypatch.setattr(ad, "_get", lambda *k, **kw: {"trade": {"p": 736.0}})
    monkeypatch.setattr(ad, "_paged", lambda *k, **kw: iter([{a: {"impliedVolatility": 0.2}}, {b: {"impliedVolatility": 0.2}, c: {}}]))
    js = rg.alpaca_chain("SPY", date(2026, 12, 29))
    rows, spot, day = rg.rows_from_chain(js)
    assert len(rows) == 2 and spot == 736 and js["oi_date"] == "2026-12-28"  # 没有未平仓的合约不补 0
    got = rg.walls_from_chain(rows, spot)
    assert (got["call_wall"], got["put_wall"]) == (750, 700)
    monkeypatch.setattr(ao, "_contract_pages", lambda *k: [[]])
    with pytest.raises(RuntimeError, match="没有未平仓"):
        rg.alpaca_chain("SPY", date(2026, 12, 29))


def test_change_from_previous_day_survives_refresh_and_never_guesses(tmp_path, monkeypatch):
    monkeypatch.setattr(rg, "ROOT", tmp_path)
    monkeypatch.setattr(lw, "ROOT", tmp_path)
    monkeypatch.setattr(lw, "_oi_cache", {})

    def day(date, rows):
        return {"as_of": date, "oi_date": date, "spot": 700, "expiries": [
            {"exp": e, "put_oi": p, "call_oi": c, "put_wall": None, "call_wall": None, "strikes": []} for e, p, c in rows]}

    def row():
        lw._oi_cache.clear()
        t = lw.oi_calendar_payload(["SPY"])["tickers"][0]
        return t["prev_date"], [(e["exp"], e.get("put_chg"), e.get("call_chg")) for e in t["expiries"]]
    rg.save_details({"SPY": day("2026-12-24", [("2027-01-15", 100, 50)])})
    assert row() == (None, [("2027-01-15", None, None)])  # 第一天没得比
    new = day("2026-12-28", [("2027-01-15", 130, 45), ("2027-01-22", 9, 9)])
    want = ("2026-12-24", [("2027-01-15", 30, -5), ("2027-01-22", None, None)])  # 新到期日不当成从 0 增加
    for _ in range(3):  # 同一天每半小时重算，对比不能被冲掉
        rg.save_details({"SPY": new})
        assert row() == want
    rg.save_details({"SPY": day("2026-12-24", [("2027-01-15", 1, 1)])})  # 日期倒退：不比
    assert row()[0] is None
