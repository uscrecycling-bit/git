"""暗池近几日净额：UI 只读盘后库/计算快照，完成日缓存，缺日不崩，? 不进净额。"""
from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import live_window as lw  # noqa: E402
from quant_lab import dpim_store as st  # noqa: E402
from quant_lab import kanpan_ui as ui  # noqa: E402


class _Tape:
    def __init__(self, dark_dir):
        self.dark_dir = dark_dir


class _Src:
    def __init__(self, dark_dir):
        self.tape = _Tape(dark_dir)
        self.day = "2026-12-31"

    def state(self):
        raise AssertionError("daily net must not rebuild live state when saved files exist")


def _isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_WINDOW_WATCHLIST_PATH", str(tmp_path / "watchlist.json"))
    monkeypatch.setenv("SQRC_DPIM_STORE", str(tmp_path / "dpim"))
    monkeypatch.setenv("SQRC_DPIM_LABELS", str(tmp_path / "labels"))
    lw.reset_watchlist_cache()
    ui.reset_dark_daily_net_cache()
    (tmp_path / "watchlist.json").write_text(json.dumps({"symbols": ["SPY", "QQQ"]}), encoding="utf-8")
    lw.reset_watchlist_cache()


def test_question_mark_and_mid_excluded_from_net(tmp_path, monkeypatch):
    _isolate(tmp_path, monkeypatch)
    day = "2026-12-30"
    st.merge_prints(tmp_path / "dpim", day, [
        {"symbol": "SPY", "ns": 1, "trade_id": "b", "price": 100.0, "size": 20000, "notional": 3_000_000,
         "front": "BUY", "grade": "A", "side": 1},
        {"symbol": "SPY", "ns": 2, "trade_id": "s", "price": 100.0, "size": 20000, "notional": 2_000_000,
         "front": "SELL", "grade": "A", "side": -1},
        {"symbol": "SPY", "ns": 3, "trade_id": "m", "price": 100.0, "size": 20000, "notional": 4_000_000,
         "front": "MID", "grade": "C", "side": 0},
        {"symbol": "SPY", "ns": 4, "trade_id": "u", "price": 100.0, "size": 20000, "notional": 5_000_000,
         "front": "?", "grade": "U", "side": 0},
        {"symbol": "SPY", "ns": 5, "trade_id": "tiny", "price": 100.0, "size": 10, "notional": 1_000,
         "front": "BUY", "grade": "A", "side": 1},
    ])
    src = _Src(tmp_path / "dark")
    got = ui._day_nets(src, day, ["SPY", "QQQ"])
    spy = next(x for x in got["symbols"] if x["symbol"] == "SPY")
    assert spy["buy"] == 3_000_000 and spy["sell"] == 2_000_000
    assert spy["mid"] == 4_000_000 and spy["unk"] == 5_000_000
    assert spy["net"] == 1_000_000
    assert spy["unk_share"] == round(5_000_000 / 14_000_000, 4)
    assert got["source"] == "dpim" and got["missing"] is False


def test_missing_day_is_marked_and_does_not_raise(tmp_path, monkeypatch):
    _isolate(tmp_path, monkeypatch)
    src = _Src(tmp_path / "dark")
    got = ui._day_nets(src, "2026-12-29", ["SPY"])
    assert got["missing"] is True and got["source"] is None
    assert got["symbols"][0]["net"] == 0 and got["symbols"][0]["n"] == 0


def test_finished_day_is_cached_and_not_reread(tmp_path, monkeypatch):
    _isolate(tmp_path, monkeypatch)
    day = "2026-12-30"
    st.merge_prints(tmp_path / "dpim", day, [
        {"symbol": "SPY", "ns": 1, "trade_id": "b", "price": 100.0, "size": 20000, "notional": 3_000_000,
         "front": "BUY", "grade": "A", "side": 1},
        {"symbol": "SPY", "ns": 2, "trade_id": "u", "price": 100.0, "size": 20000, "notional": 1_000_000,
         "front": "?", "grade": "U", "side": 0},
    ])
    src = _Src(tmp_path / "dark")
    monkeypatch.setattr(ui, "_et_today", lambda: "2026-12-31")
    monkeypatch.setattr(ui, "_last_weekdays", lambda n, end=None: [day])
    first = ui.dark_daily_net_payload(src, 1)
    reads = ui._dnet_file_reads
    assert reads == 1
    second = ui.dark_daily_net_payload(src, 1)
    assert ui._dnet_file_reads == reads
    assert first["rows"][0]["symbols"][0]["net"] == 3_000_000
    assert second["rows"][0]["symbols"][0]["unk"] == 1_000_000


def test_http_daily_net_and_bad_days(tmp_path, monkeypatch):
    _isolate(tmp_path, monkeypatch)
    monkeypatch.setattr(lw, "kick_market_refresh", lambda: None)
    day = "2026-12-30"
    st.merge_prints(tmp_path / "dpim", day, [
        {"symbol": "QQQ", "ns": 1, "trade_id": "b", "price": 400.0, "size": 5000, "notional": 2_000_000,
         "front": "BUY", "grade": "A", "side": 1},
        {"symbol": "QQQ", "ns": 2, "trade_id": "s", "price": 400.0, "size": 5000, "notional": 5_000_000,
         "front": "SELL", "grade": "A", "side": -1},
        {"symbol": "QQQ", "ns": 3, "trade_id": "u", "price": 400.0, "size": 5000, "notional": 3_000_000,
         "front": "?", "grade": "U", "side": 0},
    ])
    monkeypatch.setattr(ui, "_et_today", lambda: "2026-12-31")
    monkeypatch.setattr(ui, "_last_weekdays", lambda n, end=None: ["2026-12-29", day])
    srv = lw.server(_Src(tmp_path / "dark"), 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        host = f"127.0.0.1:{srv.server_port}"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        data = json.loads(opener.open(urllib.request.Request(
            f"http://{host}/api/dark/daily_net?days=2", headers={"Host": host}), timeout=10).read())
        assert data["days"] == 2 and len(data["rows"]) == 2
        missing, hit = data["rows"]
        assert missing["day"] == "2026-12-29" and missing["missing"] is True
        qqq = next(x for x in hit["symbols"] if x["symbol"] == "QQQ")
        assert qqq["net"] == -3_000_000 and qqq["unk"] == 3_000_000
        try:
            opener.open(urllib.request.Request(
                f"http://{host}/api/dark/daily_net?days=99", headers={"Host": host}), timeout=10)
            raise AssertionError("days=99 must fail")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
    finally:
        srv.shutdown()
        srv.server_close()
        lw.stop_data_publisher()


def test_html_dark_page_has_new_sections_and_direction_filters():
    html = (ROOT / "scripts" / "live_window_new.html").read_text(encoding="utf-8")
    assert "暗池价位" in html and "异常大单" in html and "多日趋势" in html and "和期权对照" in html
    assert "['all','全部'],['BUY','BULL'],['SELL','BEAR'],['MID','MID'],['res','分辨率']" in html
    assert "big.textContent" not in html
    assert "['?','? '" not in html
    assert "big','异常'" in html
    assert "分辨率 " in html and "optResText" in html
    assert "mem.set('dfilter'" in html and "mem.set('ddir'" in html
    assert "/api/dark/daily_net?days=5" in html
    assert "filter(r=>darkDir" not in html
    assert "A买" not in html and "A卖" not in html
    assert "同向" in html and "分歧" in html
