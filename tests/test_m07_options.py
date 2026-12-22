from pathlib import Path

import numpy as np
import pandas as pd

from quant_lab.m06_flow import analyze as analyze_flow
from quant_lab.m06_flow import horizon_trends, incremental_study
from quant_lab.m07_options import WEIGHT, analyze, validate_universe, write_charts


def _sessions(start: str, count: int) -> list[pd.Timestamp]:
    from quant_lab.m06_flow import _session_bounds

    days = []
    cursor = pd.Timestamp(start).date()
    while len(days) < count:
        if _session_bounds(cursor)[0] is not None:
            days.append(pd.Timestamp(cursor))
        cursor = cursor.fromordinal(cursor.toordinal() + 1)
    return days


def test_open_gap_is_not_filled_by_a_later_session():
    days = _sessions("2026-06-01", 12)
    missing = days[5]
    kept = [day for day in days if day != missing]
    frame = pd.DataFrame({
        "日期": kept,
        "收盘": np.arange(len(kept)) + 10.0,
        "开盘": np.arange(len(kept)) + 10.0,
        "成交额": np.full(len(kept), 1_000_000.0),
        "大单净买": np.full(len(kept), 1_000.0),
    })
    study = incremental_study(frame, horizon=1, min_n=5)
    signal_day = days[4]
    row = frame.index[frame["日期"].eq(signal_day)][0]
    # The next session open is missing, so that signal cannot use the open after the gap.
    forward = incremental_study(frame, horizon=1, min_n=1)
    assert forward["open_source"] == "supplied_open"
    assert study["entry"] == "next_session_open"
    assert pd.isna(_manual_gap_check(frame, signal_day))


def _manual_gap_check(frame, signal_day):
    from quant_lab.m06_flow import _next_open_returns

    book = frame[["日期", "开盘"]]
    values = _next_open_returns(frame, book, 1)
    position = frame.index[frame["日期"].eq(signal_day)][0]
    return values.loc[position]


def test_horizon_windows_reject_a_missing_session():
    days = _sessions("2026-06-01", 70)
    frame = pd.DataFrame({
        "日期": days,
        "收盘": np.linspace(100, 120, len(days)),
        "成交额": np.full(len(days), 1_000_000.0),
        "大单净买": np.full(len(days), 100.0),
    })
    full = horizon_trends(frame)
    for key in ("1", "3", "5", "10", "20", "60"):
        assert full["windows"][key]["enough"] is True
        assert full["windows"][key]["cumulative_large_net"] == 100.0 * int(key)
        assert full["windows"][key]["gaps"] == 0
    gappy = frame.drop(index=frame.index[-5]).reset_index(drop=True)
    broken = horizon_trends(gappy)
    assert broken["windows"]["60"]["enough"] is False
    assert broken["windows"]["60"]["reason"] == "trading_day_gap"


def test_option_volume_is_not_a_large_order(tmp_path: Path):
    root = tmp_path / "data"
    hist = root / "options_hist"
    hist.mkdir(parents=True)
    days = _sessions("2026-01-05", 40)
    pd.DataFrame({
        "日期": days,
        "看涨成交": np.full(len(days), 1000),
        "看跌成交": np.full(len(days), 800),
        "ATM_IV": np.linspace(0.2, 0.4, len(days)),
        "IV到期天数": np.full(len(days), 30),
    }).to_csv(hist / "TSLA.csv", index=False)
    chain = root / "options_chain"
    chain.mkdir()
    pd.DataFrame({
        "日期": [days[-1], pd.Timestamp("2026-12-22")],
        "GEX": [10.0, 999.0],
        "Call墙": [100.0, 1.0],
        "Put墙": [90.0, 1.0],
    }).to_csv(chain / "TSLA.csv", index=False)
    result = analyze("TSLA", as_of="2026-06-15 16:00:00", root=root)
    assert result["large_orders"]["available"] is False
    assert result["premium"]["available"] is False
    assert result["greeks"]["vanna"] is None
    assert result["greeks"]["max_pain"] is None
    assert result["greeks"]["gex"] == 10.0
    assert result["iv"]["uses_future"] is False
    assert result["analysis_result"]["schema"] == "sqrc.analysis_result.v1"
    assert result["analysis_result"]["vote_weight"] == 0
    assert result["analysis_result"]["probability"] is None
    assert result["weight"] == WEIGHT
    text = result["report_zh"]
    assert "不是逐笔大单" in text or "不是大单" in text
    written = write_charts(tmp_path / "charts", result)
    assert "没有逐笔" in Path(written["option_large_orders.svg"]).read_text(encoding="utf-8")
    future = days + [pd.Timestamp("2026-12-22")]
    poisoned = pd.read_csv(hist / "TSLA.csv")
    poisoned.loc[len(poisoned)] = [future[-1], 1000, 800, 5.0, 30]
    # The engine must ignore IV after as_of. Re-run against a file that includes it.
    poisoned.to_csv(hist / "TSLA.csv", index=False)
    again = analyze("TSLA", as_of="2026-06-15 16:00:00", root=root)
    assert again["iv"]["atm_iv"] == result["iv"]["atm_iv"]


def test_repo_option_validation_does_not_invent_prints():
    report = validate_universe("data", "2026-12-22")
    assert report["live_fetch"] is False
    found = {row["ticker"]: row for row in report["names"]}
    assert set(found) == {"TSLA", "NVDA", "SPY", "QQQ", "SPCX", "VST"}
    for row in found.values():
        assert row["weight"] == 0
        assert row["vote_weight"] == 0
        assert row["large_orders"] is False
        assert row["premium"] is False
        assert row["vanna"] is None
        assert row["charm"] is None
        assert row["max_pain"] is None
        assert row["probability"] is None
        assert row["schema"] == "sqrc.analysis_result.v1"
    module = Path("quant_lab/m07_options.py").read_text(encoding="utf-8")
    assert "os.environ" not in module
    assert "place_order" not in module


def test_flow_analysis_result_fields_stay_complete():
    days = _sessions("2026-06-01", 30)
    frame = pd.DataFrame({
        "日期": days,
        "收盘": np.linspace(10, 12, len(days)),
        "成交额": np.full(len(days), 100.0),
        "大单净买": np.full(len(days), 1.0),
    })
    result = analyze_flow(frame, ticker="SPY", as_of="2026-08-01")
    item = result["analysis_result"]
    assert item["schema"] == "sqrc.analysis_result.v1"
    assert item["score"] is None
    assert item["probability"] is None
    assert item["vote_weight"] == 0
    assert "coverage" in item and "missing" in item
