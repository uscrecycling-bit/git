"""私库大单明细自愈：审计、只合并回补、去重、休市跳过、限额续跑。"""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from quant_lab import archive_repair as ar
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT
from scripts import dark_trades_store as dst
from scripts import option_trades_store as ost

ET = ZoneInfo("America/New_York")
DAY = "2026-12-31"
WATCH_DARK = ar.dark_watchlist()


def _opt_row(day, clock="10:00:00.000", code="NVDA", trade_id="", bid=4.8):
    row = dict.fromkeys(ost.WRITE_COLS)
    row.update(日期=day, 时间=clock, 代码=code, 合约=f"{code}270115C00140000", 价格=5.0, 张数=10,
               成交额=5000, 买价=bid, 卖价=None if bid is None else 5.0, 推断方向="不明" if bid is None else "看多",
               成交编号=trade_id)
    return row


def _dark_row(day, code="SPY", clock="10:00:00.000", trade_id="", bid=699.9, size=2000):
    row = dict.fromkeys(dst.WRITE_COLS)
    row.update(日期=day, 时间=clock, 代码=code, 时段="盘中", 价格=700.0, 股数=size, 成交额=1_400_000,
               买价=bid, 卖价=None if bid is None else 700.1, 推断方向="偏买", 方向来源="NBBO", 成交编号=trade_id)
    return row


def _write_complete_day(folder, day, option_n=20, dark_n=20):
    (folder / "option_trades").mkdir(parents=True, exist_ok=True)
    (folder / "darkpool_trades").mkdir(parents=True, exist_ok=True)
    pd.DataFrame([_opt_row(day, clock=f"10:{i:02d}:00.000") for i in range(option_n)]).to_csv(
        folder / "option_trades" / f"{day}.csv", index=False)
    rows = []
    for i, sym in enumerate(WATCH_DARK):
        for j in range(max(1, dark_n // len(WATCH_DARK))):
            rows.append(_dark_row(day, code=sym, clock=f"11:{i:02d}:{j:02d}.000"))
    pd.DataFrame(rows).to_csv(folder / "darkpool_trades" / f"{day}.csv", index=False)


def test_holiday_and_weekend_skipped():
    days = ar.recent_trading_days("2027-01-02", 5, include_asof=True)
    assert "2027-01-01" not in days and "2027-01-02" not in days
    assert days[0] == "2026-12-31"
    assert days == ["2026-12-31", "2026-12-30", "2026-12-29", "2026-12-28", "2026-12-24"]
    assert ar.is_trading_day("2027-01-01") is False
    now = datetime(2026, 12, 31, 11, 0, tzinfo=ET)
    assert ar.in_backfill_blackout(now) is True
    assert ar.in_backfill_blackout(datetime(2026, 12, 31, 16, 41, tzinfo=ET)) is False
    assert ar.in_backfill_blackout(datetime(2027, 1, 1, 12, 0, tzinfo=ET)) is False


def test_audit_detects_missing_option_and_dark_symbols(tmp_path):
    for day in ("2026-12-30", "2026-12-29", "2026-12-28"):
        _write_complete_day(tmp_path, day)
    (tmp_path / "darkpool_trades").mkdir(exist_ok=True)
    partial = [_dark_row(DAY, code=s) for s in ("QQQ", "SPY", "IWM", "TSLA", "NVDA")]
    pd.DataFrame(partial).to_csv(tmp_path / "darkpool_trades" / f"{DAY}.csv", index=False)
    days = ["2026-12-31", "2026-12-30", "2026-12-29", "2026-12-28"]
    got = ar.audit_day(tmp_path, DAY, days)
    assert got["ok"] is False
    assert got["option_missing"] is True
    assert "期权文件缺失" in got["reasons"]
    assert "SPX" not in got["missing_dark"]
    assert "MU" in got["missing_dark"] and "META" in got["missing_dark"]
    assert "SPY" not in got["missing_dark"]


def test_audit_flags_implausibly_low_row_counts(tmp_path):
    for day in ("2026-12-30", "2026-12-29", "2026-12-28"):
        _write_complete_day(tmp_path, day, option_n=40, dark_n=42)
    _write_complete_day(tmp_path, DAY, option_n=2, dark_n=42)
    got = ar.audit_day(tmp_path, DAY, [DAY, "2026-12-30", "2026-12-29", "2026-12-28"])
    assert any("期权笔数偏低" in r for r in got["reasons"])


def test_merge_only_never_deletes_or_shortens(tmp_path):
    old = pd.DataFrame([_dark_row(DAY, "SPY", "10:00:00.000"), _dark_row(DAY, "QQQ", "10:01:00.000")])
    assert dst.store(tmp_path, DAY, old)
    worse = pd.DataFrame([_dark_row(DAY, "SPY", "10:00:00.000")])
    dst.store(tmp_path, DAY, worse)
    got = pd.read_csv(tmp_path / "darkpool_trades" / f"{DAY}.csv")
    assert len(got) == 2
    extra = pd.DataFrame([_dark_row(DAY, "NVDA", "10:02:00.000")])
    assert dst.store(tmp_path, DAY, extra)
    again = pd.read_csv(tmp_path / "darkpool_trades" / f"{DAY}.csv")
    assert len(again) == 3
    assert set(again["代码"]) == {"SPY", "QQQ", "NVDA"}


def test_dedupe_by_trade_id_then_fallback_key(tmp_path):
    first = pd.DataFrame([_opt_row(DAY, trade_id="T1"), _opt_row(DAY, clock="10:05:00.000", trade_id="")])
    assert ost.store(tmp_path, DAY, first)
    again = pd.DataFrame([
        _opt_row(DAY, clock="10:00:01.000", trade_id="T1", bid=4.9),  # 同一成交编号，不新增
        _opt_row(DAY, clock="10:05:00.000", trade_id="T2"),  # 旧行没有编号，按成交键合并并补编号
        _opt_row(DAY, clock="11:00:00.000", trade_id="T3"),
    ])
    ost.store(tmp_path, DAY, again)
    got = pd.read_csv(tmp_path / "option_trades" / f"{DAY}.csv")
    assert len(got) == 3
    assert set(got[ost.ID_COL].astype(str)) == {"T1", "T2", "T3"}
    dark = pd.DataFrame([_dark_row(DAY, trade_id="D1")])
    assert dst.store(tmp_path, DAY, dark)
    dst.store(tmp_path, DAY, pd.DataFrame([_dark_row(DAY, clock="10:00:09.000", trade_id="D1")]))
    assert len(pd.read_csv(tmp_path / "darkpool_trades" / f"{DAY}.csv")) == 1


def test_backfill_is_merge_only_and_fills_1231_gap(tmp_path, monkeypatch):
    for day in ("2026-12-30", "2026-12-29"):
        _write_complete_day(tmp_path, day)
    (tmp_path / "darkpool_trades").mkdir(exist_ok=True)
    kept = [_dark_row(DAY, code=s) for s in ("QQQ", "SPY", "IWM", "TSLA", "NVDA")]
    pd.DataFrame(kept).to_csv(tmp_path / "darkpool_trades" / f"{DAY}.csv", index=False)
    monkeypatch.setattr(ar, "_session_bounds", lambda day: (
        pd.Timestamp(f"{day} 09:30", tz="America/New_York"),
        pd.Timestamp(f"{day} 16:00", tz="America/New_York"),
    ))

    def fetch_option(ticker, day, bounds, multi, void, quotes):
        return [_opt_row(day, code=ticker, trade_id=f"O-{ticker}")]

    def fetch_dark(symbol, day, bounds):
        return [_dark_row(day, code=symbol, trade_id=f"D-{symbol}")]

    now = datetime(2026, 12, 31, 21, 7, tzinfo=ET)
    got = ar.run_repair(
        tmp_path, now=now, audit_days=3, request_cap=80, alert_after=3,
        fetch_option=fetch_option, fetch_dark=fetch_dark, send=lambda m: None,
        allow_backfill=True,
    )
    dark = pd.read_csv(tmp_path / "darkpool_trades" / f"{DAY}.csv")
    opt = pd.read_csv(tmp_path / "option_trades" / f"{DAY}.csv")
    assert set(WATCH_DARK) <= set(dark["代码"])
    assert len(dark) >= 5 + (len(WATCH_DARK) - 5)
    assert (tmp_path / "option_trades" / f"{DAY}.csv").is_file() and len(opt) >= 1
    # 原来的 5 只还在
    assert set(["QQQ", "SPY", "IWM", "TSLA", "NVDA"]) <= set(dark["代码"])
    assert got["audit"]["ok"] is True
    summary = (tmp_path / "archive_repair" / "audit.json").read_text(encoding="utf-8")
    assert "成交额" not in summary and "700.0" not in summary


def test_rate_limit_resume_across_runs(tmp_path, monkeypatch):
    (tmp_path / "darkpool_trades").mkdir()
    pd.DataFrame([_dark_row(DAY, "SPY")]).to_csv(tmp_path / "darkpool_trades" / f"{DAY}.csv", index=False)
    (tmp_path / "option_trades").mkdir()
    pd.DataFrame([_opt_row(DAY)]).to_csv(tmp_path / "option_trades" / f"{DAY}.csv", index=False)
    monkeypatch.setattr(ar, "_session_bounds", lambda day: (
        pd.Timestamp(f"{day} 09:30", tz="America/New_York"),
        pd.Timestamp(f"{day} 16:00", tz="America/New_York"),
    ))
    calls = []

    def fetch_dark(symbol, day, bounds):
        calls.append(symbol)
        if len(calls) == 2:
            raise ar.BudgetExceeded("cap")
        return [_dark_row(day, code=symbol, trade_id=f"D-{symbol}")]

    now = datetime(2026, 12, 31, 21, 7, tzinfo=ET)
    first = ar.run_repair(
        tmp_path, now=now, audit_days=1, request_cap=80, alert_after=9,
        fetch_option=lambda *a, **k: [], fetch_dark=fetch_dark, send=lambda m: None,
    )
    assert first["filled"]["stopped"] is True
    state = ar.load_state(tmp_path)
    assert state["cursor"]["kind"] == "dark"
    mid = pd.read_csv(tmp_path / "darkpool_trades" / f"{DAY}.csv")
    assert "SPY" in set(mid["代码"])
    n_after_first = len(mid)

    def fetch_rest(symbol, day, bounds):
        calls.append(symbol)
        return [_dark_row(day, code=symbol, trade_id=f"D-{symbol}-2")]

    second = ar.run_repair(
        tmp_path, now=now, audit_days=1, request_cap=80, alert_after=9,
        fetch_option=lambda *a, **k: [], fetch_dark=fetch_rest, send=lambda m: None,
    )
    done = pd.read_csv(tmp_path / "darkpool_trades" / f"{DAY}.csv")
    assert len(done) >= n_after_first
    assert set(WATCH_DARK) <= set(done["代码"]) | set(ar.load_state(tmp_path).get("checked_empty", {}).get(DAY, {}).get("dark") or [])
    assert second["filled"]["stopped"] is False
    assert PRODUCTION_WEIGHT == 0.0


def test_alert_only_after_consecutive_incomplete_runs(tmp_path):
    sent = []
    now = datetime(2026, 12, 31, 21, 7, tzinfo=ET)
    kwargs = dict(now=now, audit_days=1, alert_after=3, allow_backfill=False, send=sent.append,
                  fetch_option=lambda *a, **k: [], fetch_dark=lambda *a, **k: [])
    ar.run_repair(tmp_path, **kwargs)
    ar.run_repair(tmp_path, **kwargs)
    assert sent == []
    ar.run_repair(tmp_path, **kwargs)
    assert len(sent) == 1 and DAY in sent[0] and "不完整" in sent[0]
    ar.run_repair(tmp_path, **kwargs)
    assert len(sent) == 1  # 同一天只报一次
    _write_complete_day(tmp_path, DAY)
    ar.run_repair(tmp_path, **kwargs)
    assert len(sent) == 2 and "已补齐" in sent[1]


def test_market_hours_skip_backfill(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(ar, "_session_bounds", lambda day: (
        pd.Timestamp(f"{day} 09:30", tz="America/New_York"),
        pd.Timestamp(f"{day} 16:00", tz="America/New_York"),
    ))
    now = datetime(2026, 12, 31, 11, 0, tzinfo=ET)
    got = ar.run_repair(
        tmp_path, now=now, audit_days=1, allow_backfill=True,
        fetch_option=lambda *a, **k: called.append("opt") or [],
        fetch_dark=lambda *a, **k: called.append("dark") or [],
        send=lambda m: None,
    )
    assert got["filled"]["skipped"] == "market_hours"
    assert called == []
    # 盘中不把当天算进审计窗口
    assert DAY not in got["days"]
