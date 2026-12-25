import pandas as pd
import pytest

from quant_lab import sip_sessions as sip
from scripts import block_trades_report, flow_backfill


DAY = pd.Timestamp("2026-11-27")
OPEN = pd.Timestamp("2026-11-27 09:30", tz=sip.ad.NY)
CLOSE = pd.Timestamp("2026-11-27 13:00", tz=sip.ad.NY)


def test_completed_sessions_use_exchange_close_and_sip_delay(monkeypatch):
    monkeypatch.setattr(sip.ad, "market_calendar",
                        lambda start, end: [{"date": str(DAY.date()), "open": "09:30", "close": "13:00"}])
    schedule = sip.session_schedule(DAY, DAY)
    assert schedule == {DAY: (OPEN, CLOSE)}
    now = CLOSE + pd.Timedelta(minutes=15)
    monkeypatch.setattr(sip.ad, "_default_end", lambda: now - pd.Timedelta(minutes=16))
    assert sip.completed_sessions(schedule) == {}
    assert sip.completed_sessions(schedule, CLOSE) == schedule


def test_session_trade_keeps_final_minute_and_excludes_after_close(monkeypatch):
    ticks = pd.DataFrame({
        "price": [100, 101, 102], "size": [3000, 3000, 3000],
        "exchange": ["Q", "Q", "Q"], "conditions": [[], [], []],
    }, index=[OPEN, CLOSE - pd.Timedelta(seconds=1), CLOSE])

    def trades(ticker, start, end):
        assert (ticker, start, end) == ("AAPL", OPEN, CLOSE + pd.Timedelta(seconds=1))
        return ticks

    monkeypatch.setattr(sip.ad, "trades", trades)
    data = sip.session_trades("AAPL", (OPEN, CLOSE))
    assert data["price"].tolist() == [100, 101, 102]
    assert data["side"].tolist() == [0, 1, 0]
    assert data["closing_auction"].tolist() == [False, False, True]


def test_backfill_exact_day_never_persists_missing_as_zero(monkeypatch, tmp_path, capsys):
    import importlib
    import sys

    monkeypatch.syspath_prepend(str(flow_backfill.ROOT / "scripts"))
    mf = importlib.import_module("main_force_report")
    monkeypatch.setenv("FLOW_START", str(DAY.date()))
    monkeypatch.setenv("FLOW_END", str(DAY.date()))
    monkeypatch.setattr(sip.ad, "has_keys", lambda: True)
    monkeypatch.setattr(sip.ad, "_default_end", lambda: CLOSE)
    monkeypatch.setattr(sip, "session_schedule", lambda a, b: {DAY: (OPEN, CLOSE)})
    monkeypatch.setattr(flow_backfill, "DEST", tmp_path)
    calls = []

    def stats(ticker, day, step, *, bounds):
        assert day == DAY and bounds == (OPEN, CLOSE)
        calls.append(ticker)
        if ticker == "MISS":
            return None
        return {"日期": DAY.date(), **dict.fromkeys(flow_backfill.COLS, 1)}, None

    monkeypatch.setattr(mf, "day_stats", stats)
    monkeypatch.setattr(flow_backfill, "wait_for_alpaca_capacity", lambda *a, **k: None)  # 收盘后让路时段会真的等下去
    with pytest.raises(SystemExit) as exc:
        flow_backfill.main(["AAPL", "MISS"])
    assert exc.value.code == 1
    assert list(flow_backfill.load("AAPL").index) == [DAY]
    assert not (tmp_path / "MISS.csv").exists()
    assert "MISS" in capsys.readouterr().out
    flow_backfill.main(["AAPL"])
    assert calls == ["AAPL", "MISS"]


def test_block_report_does_not_query_incomplete_day(monkeypatch, tmp_path):
    monkeypatch.setattr(block_trades_report.ad, "has_keys", lambda: True)
    monkeypatch.setattr(block_trades_report, "ROOT", tmp_path)
    monkeypatch.setattr(sip.ad, "_default_end", lambda: CLOSE - pd.Timedelta(seconds=1))
    monkeypatch.setattr(sip, "session_schedule", lambda a, b: {DAY: (OPEN, CLOSE)})
    monkeypatch.setattr(block_trades_report, "stock_blocks", lambda _: pytest.fail("incomplete day requested"))
    monkeypatch.setattr(block_trades_report, "option_unusual", lambda: pytest.fail("historical options not aligned"))
    block_trades_report.main(str(DAY.date()))
    report = (tmp_path / "shared" / "大宗日报.md").read_text(encoding="utf-8")
    assert "完整交易时段尚不可取" in report
    assert "历史回补仅含股票逐笔汇总" in report


def test_sixa_flow_marks_stale_and_does_not_score_large_trades(monkeypatch, tmp_path):
    from quant_lab import signals
    from scripts import sixa_report, sixa_v2

    monkeypatch.setattr(sixa_report, "ROOT", tmp_path)
    folder = tmp_path / "data" / "flow"
    folder.mkdir(parents=True)
    pd.DataFrame(
        {"大单净买": [20_000_000, 100_000_000], "成交额": [300_000_000, 200_000_000]},
        index=pd.to_datetime(["2026-12-03", "2026-12-07"]),
    ).to_csv(folder / "AAPL.csv")
    marks = []
    stale = sixa_report.ma_block("AAPL", marks, {"moneyflow": 95}, cutoff="2026-12-04")
    assert stale["逐笔状态"] == "当日缺数据"
    assert stale["逐笔汇总日期"] == "2026-12-03"
    assert "当日大单净买估算(百万美元)" not in stale
    current = sixa_report.ma_block("AAPL", marks, None, cutoff="2026-12-07")
    assert current["逐笔状态"] == "当日已更新"
    assert current["当日大单净买估算(百万美元)"] == 100
    assert marks == []

    monkeypatch.setattr(sixa_v2, "ROOT", tmp_path)
    monkeypatch.setattr(sixa_v2, "ARCHIVE", tmp_path / "backtests/results")
    monkeypatch.setattr(signals, "DIR", tmp_path / "data/signals")
    for date, status, as_of in [("2026-12-04", "missing", "2026-12-03"),
                                ("2026-12-07", "observation", "2026-12-07")]:
        now = pd.Timestamp(f"{date} 17:00", tz="America/New_York")
        snapshot = sixa_v2.make_snapshot(["AAPL"], now, live=False)
        row = snapshot["instruments"]["AAPL"]
        assert row["dimensions"]["MA"]["status"] == status
        assert row["dimensions"]["MA"]["as_of"] == as_of
        assert row["formal_score"] is None



def test_history_relay_keeps_old_days_for_every_list_and_does_not_fail(monkeypatch, tmp_path):
    """长历史接力：第二层股票也不受“最近 120 天”限制；个别日期缺数据不算失败。"""
    import importlib

    monkeypatch.syspath_prepend(str(flow_backfill.ROOT / "scripts"))
    mf = importlib.import_module("main_force_report")
    old = [pd.Timestamp("2024-03-04"), pd.Timestamp("2024-03-05")]
    monkeypatch.setenv("FLOW_START", "2024-03-04")
    monkeypatch.setenv("FLOW_END", "2024-03-05")
    monkeypatch.setenv("FLOW_RELAY", "1")
    monkeypatch.setenv("FLOW_ALLOW_DURING_QUIET_HOUR", "1")
    monkeypatch.setattr(sip.ad, "has_keys", lambda: True)
    monkeypatch.setattr(sip, "session_schedule", lambda a, b: {d: (OPEN, CLOSE) for d in old})
    monkeypatch.setattr(sip, "completed_sessions", lambda s: s)
    days = pd.DataFrame({"Close": 1.0}, index=[*old, pd.Timestamp("2026-12-22")])
    monkeypatch.setattr(sip.ad, "daily", lambda t, s: days)
    monkeypatch.setattr(flow_backfill, "DEST", tmp_path)
    monkeypatch.setattr(mf, "day_stats", lambda t, d, step, bounds: None if t == "KO" and d == old[0]
                        else ({"日期": d.date(), **dict.fromkeys(flow_backfill.COLS, 1)}, None))
    assert "COST" in flow_backfill.TIER2
    flow_backfill.main(["COST", "KO"])
    assert list(flow_backfill.load("COST").index) == old
    assert list(flow_backfill.load("KO").index) == [old[1]]
