"""GB44：仓库历史 CSV → 实时窗口「每日记录」底图（只读桥接）。"""
from __future__ import annotations

import json
import sys
import threading
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import live_flow_view as fv  # noqa: E402

OPT_HDR = ("session_date,ticker,call_volume,put_volume,pc_volume,call_premium,put_premium,pc_premium,big_trades,"
           "big_premium,big_call_premium,big_put_premium,ultra_trades,multileg_premium,multileg_share,"
           "single_call_premium,single_put_premium\n")
DARK_HDR = ("session_date,ticker,source,scope,off_trades,off_volume,off_notional,estimated_buy_notional,"
            "estimated_sell_notional,unknown_notional,complete,quality_status\n")


def _opt(root: Path, name: str, rows: list[str], header: str = OPT_HDR) -> None:
    d = root / "data" / "option_flow"
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(header + "".join(r + "\n" for r in rows), encoding="utf-8")


def _dark(root: Path, rows: list[str], header: str = DARK_HDR) -> None:
    d = root / "data" / "darkpool"
    d.mkdir(parents=True, exist_ok=True)
    (d / "direction_daily.csv").write_text(header + "".join(r + "\n" for r in rows), encoding="utf-8")


def test_option_csv_aggregates_by_date_and_drops_index_noise(tmp_path):
    _opt(tmp_path, "SPY.csv", ["2026-12-22,SPY,1,1,1,9,9,1,1,9,100,40,0,0,0,0,0",
                               "2026-12-23,SPY,1,1,1,9,9,1,1,9,200,50,0,0,0,0,0"])
    _opt(tmp_path, "TSLA.csv", ["2026-12-22,TSLA,1,1,1,9,9,1,1,9,10,5,0,0,0,0,0"])
    _opt(tmp_path, "SPX.csv", ["2026-12-22,SPX,1,1,1,9,9,1,1,9,999999,1,0,0,0,0,0"])
    _opt(tmp_path, "VIX.csv", ["2026-12-22,VIX,1,1,1,9,9,1,1,9,999999,1,0,0,0,0,0"])
    out = fv.repo_option_daily(tmp_path)
    assert sorted(out) == ["2026-12-22", "2026-12-23"]
    d = out["2026-12-22"]
    assert d["net_call"] == 110 and d["net_put"] == 45 and d["net_flow"] == 65
    assert d["tickers"] == 2 and d["source"] == "repo_csv" and d["basis"] == "call_put_premium"
    assert "otm_net_flow" not in d  # CSV 没有 OTM 拆分，不编造


def test_option_csv_missing_columns_or_blank_values_are_not_fabricated(tmp_path):
    # 没有 big_call_premium / big_put_premium 列：整份跳过，不用 call_premium 顶替
    _opt(tmp_path, "A.csv", ["2026-12-22,A,1,1,1,500,600,1"], header="session_date,ticker,call_volume,put_volume,pc_volume,call_premium,put_premium,pc_premium\n")
    # 空值行跳过，不当 0
    _opt(tmp_path, "B.csv", ["2026-12-22,B,1,1,1,9,9,1,1,9,,5,0,0,0,0,0",
                             "2026-12-23,B,1,1,1,9,9,1,1,9,7,3,0,0,0,0,0"])
    out = fv.repo_option_daily(tmp_path)
    assert sorted(out) == ["2026-12-23"]
    assert out["2026-12-23"]["net_call"] == 7 and out["2026-12-23"]["tickers"] == 1


def test_dark_direction_csv_aggregates_genuine_buy_sell(tmp_path):
    _dark(tmp_path, ["2026-11-20,AMD,x,y,1,1,1,100,40,5,True,ok",
                     "2026-11-20,NVDA,x,y,1,1,1,50,80,5,True,ok",
                     "2026-11-23,TSLA,x,y,1,1,1,10,10,5,False,ok",
                     "2026-11-24,TSLA,x,y,1,1,1,10,10,5,True,bad"])
    out = fv.repo_dark_daily(tmp_path)
    assert sorted(out) == ["2026-11-20"]
    d = out["2026-11-20"]
    assert d["dark_buy"] == 150 and d["dark_sell"] == 120 and d["net_flow"] == 30
    assert d["tickers"] == ["AMD", "NVDA"] and d["source"] == "repo_csv"


def test_dark_unsigned_volume_only_yields_nothing(tmp_path):
    d = tmp_path / "data" / "darkpool"
    d.mkdir(parents=True)
    (d / "SPY.csv").write_text("weekStartDate,暗池股数,暗池笔数,平均每笔股数\n2026-11-30,46035171,398573,115.5\n", encoding="utf-8")
    # 方向文件存在但没有买卖列：不把无方向成交额拆成买卖
    _dark(tmp_path, ["2026-11-20,AMD,x,1,1000,5000"], header="session_date,ticker,source,off_trades,off_volume,off_notional\n")
    assert fv.repo_dark_daily(tmp_path) == {}


def test_missing_folders_are_safe(tmp_path):
    assert fv.repo_option_daily(tmp_path) == {}
    assert fv.repo_dark_daily(tmp_path) == {}
    (tmp_path / "data" / "option_flow").mkdir(parents=True)
    (tmp_path / "data" / "option_flow" / "bad.csv").write_bytes(b"\xff\xfe\x00broken")
    assert isinstance(fv.repo_option_daily(tmp_path), dict)


def test_live_json_overrides_csv_baseline_and_sorted_last_30():
    base = {f"2026-10-{i:02d}": {"date": f"2026-10-{i:02d}", "net_flow": -1.0, "source": "repo_csv"} for i in range(1, 32)}
    base["2026-11-02"] = {"date": "2026-11-02", "net_flow": -5.0, "source": "repo_csv"}
    live = [{"date": "2026-11-02", "net_flow": 77.0}, {"date": "2026-11-03", "net_flow": 3.0}]
    out = fv.merge_daily_history(base, live)
    assert len(out) == 30
    dates = [r["date"] for r in out]
    assert dates == sorted(dates)
    by = {r["date"]: r for r in out}
    assert by["2026-11-02"]["net_flow"] == 77.0 and by["2026-11-02"]["source"] == "live"
    assert by["2026-11-03"]["source"] == "live"
    assert "2026-10-01" not in by and "2026-10-02" not in by
    assert fv.merge_daily_history({}, []) == []


def _get(port, path):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers={"Host": f"127.0.0.1:{port}"})
    return json.loads(urllib.request.urlopen(req, timeout=20).read())


def test_window_merges_repo_csv_and_demo_stays_isolated(tmp_path, monkeypatch):
    import live_window as lw
    from quant_lab import live_tape as lt
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    (root / "scripts" / "live_window.html").write_bytes((ROOT / "scripts" / "live_window.html").read_bytes())
    _opt(root, "SPY.csv", ["2026-12-22,SPY,1,1,1,9,9,1,1,9,100,40,0,0,0,0,0",
                           "2026-12-24,SPY,1,1,1,9,9,1,1,9,300,100,0,0,0,0,0"])
    _dark(root, ["2026-11-20,AMD,x,y,1,1,1,100,40,5,True,ok"])
    live_opt = tmp_path / "live_opt.json"
    live_opt.write_text(json.dumps({"days": {"2026-12-24": {"date": "2026-12-24", "net_call": 1.0, "net_put": 2.0,
                                                            "net_flow": -1.0, "order_count": 3}}}), encoding="utf-8")
    monkeypatch.setattr(lw, "ROOT", root)
    monkeypatch.setenv("LIVE_WINDOW_FLOW_HISTORY_PATH", str(live_opt))
    monkeypatch.setenv("LIVE_WINDOW_DARK_FLOW_HISTORY_PATH", str(tmp_path / "live_dark.json"))
    lw._flow_history.clear()
    lw._dark_flow_history.clear()

    tape = lt.Tape(lw.dark_names())
    tape.opt_day = None
    f = lw.flow_payload(tape, {})
    assert [r["date"] for r in f["history"]] == ["2026-12-22", "2026-12-24"]
    assert f["history"][0]["source"] == "repo_csv" and f["history"][0]["net_flow"] == 60
    assert f["history"][1]["net_flow"] == -1.0 and f["history"][1]["source"] == "live"
    dk = lw.dark_flow_payload(tape)
    assert [r["date"] for r in dk["history"]] == ["2026-11-20"] and dk["history"][0]["dark_buy"] == 100

    srv = lw.server(lw.Demo(), 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        d = _get(srv.server_port, "/data")
        assert d["flow"]["history"] == [] and d["dark_flow"]["history"] == []
        assert _get(srv.server_port, "/api/flow_history") == {"history": []}
        assert _get(srv.server_port, "/api/dark_flow_history") == {"history": []}
    finally:
        srv.shutdown()
    lw._flow_history.clear()
    lw._dark_flow_history.clear()


def test_window_without_repo_data_folders(tmp_path, monkeypatch):
    import live_window as lw
    from quant_lab import live_tape as lt
    monkeypatch.setattr(lw, "ROOT", tmp_path / "fresh-windows-install")
    monkeypatch.setenv("LIVE_WINDOW_FLOW_HISTORY_PATH", str(tmp_path / "o.json"))
    monkeypatch.setenv("LIVE_WINDOW_DARK_FLOW_HISTORY_PATH", str(tmp_path / "d.json"))
    lw._flow_history.clear()
    lw._dark_flow_history.clear()
    tape = lt.Tape(lw.dark_names())
    assert lw.flow_payload(tape, {})["history"] == []
    assert lw.dark_flow_payload(tape)["history"] == []
    lw._flow_history.clear()
    lw._dark_flow_history.clear()


def test_real_repo_baseline_counts():
    o = fv.repo_option_daily(ROOT)
    d = fv.repo_dark_daily(ROOT)
    assert all(v["source"] == "repo_csv" for v in list(o.values()) + list(d.values()))
    assert all(abs(v["net_flow"] - (v["net_call"] - v["net_put"])) < 0.02 for v in o.values())
    assert all(abs(v["net_flow"] - (v["dark_buy"] - v["dark_sell"])) < 0.02 for v in d.values())
