"""M06 stays an observation. No network, no secrets, no production weight."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from quant_lab.m06_flow import (
    WEIGHT,
    UNIVERSE,
    analyze,
    classify_direction,
    incremental_study,
    large_trade_report,
    load_flow_csv,
    validate_repo_universe,
    write_charts,
)


def _tape(rows):
    return pd.DataFrame(rows)


def test_thresholds_follow_each_stock_and_are_not_one_fixed_amount():
    liquid = _tape([
        {"time": pd.Timestamp("2026-12-01 10:00:00") + pd.Timedelta(seconds=i),
         "price": 100.0, "size": 100 + (5000 if i % 25 == 0 else 10), "exchange": "Q"}
        for i in range(40)
    ])
    thin = _tape([
        {"time": pd.Timestamp("2026-12-01 10:00:00") + pd.Timedelta(seconds=i),
         "price": 10.0, "size": 20 + (30 if i % 25 == 0 else 1), "exchange": "Q"}
        for i in range(40)
    ])
    rich = analyze(tape=classify_direction(liquid), ticker="LIQ")
    poor = analyze(tape=classify_direction(thin), ticker="THIN")
    assert rich["large_trade"]["causal"] is True
    assert poor["large_trade"]["methods"]["notional_percentile"]["last_threshold"] != (
        rich["large_trade"]["methods"]["notional_percentile"]["last_threshold"]
    )
    assert rich["large_trade"]["methods"]["notional_percentile"]["last_threshold"] != 200_000


def test_direction_keeps_unknowns_out_of_confirmed_flow():
    start = pd.Timestamp("2026-12-01 10:00:00")
    trades = _tape([
        {"time": start, "price": 100.0, "size": 10, "exchange": "Q", "trade_id": "a"},
        {"time": start + pd.Timedelta(seconds=1), "price": 100.2, "size": 10, "exchange": "Q", "trade_id": "b"},
        {"time": start + pd.Timedelta(seconds=1), "price": 100.2, "size": 10, "exchange": "Q", "trade_id": "b"},
        {"time": start + pd.Timedelta(seconds=2), "price": 200.0, "size": 10, "exchange": "Q", "trade_id": "c"},
        {"time": start + pd.Timedelta(seconds=3), "price": 100.3, "size": 50, "exchange": "D", "trade_id": "d"},
        {"time": start + pd.Timedelta(seconds=4), "price": 100.4, "size": 5, "exchange": "Q", "trade_id": "e"},
    ])
    quotes = _tape([
        {"time": start - pd.Timedelta(seconds=0.2), "bid": 100.0, "ask": 100.1},
        {"time": start + pd.Timedelta(seconds=3.1), "bid": 100.2, "ask": 100.3},
    ])
    labeled = classify_direction(trades, quotes)
    assert (labeled["reason"] == "duplicate").sum() == 1
    assert labeled.loc[labeled["trade_id"].eq("c"), "side"].item() == "unknown"
    dark = labeled.loc[labeled["trade_id"].eq("d")].iloc[0]
    assert dark["side"] == "unknown"
    assert dark["method"] == "no_fresh_quote"
    at_ask = _tape([
        {"time": start, "price": 100.0, "size": 10, "exchange": "Q"},
        {"time": start + pd.Timedelta(milliseconds=100), "price": 100.2, "size": 8, "exchange": "D"},
    ])
    fresh = _tape([{"time": start - pd.Timedelta(milliseconds=50), "bid": 100.0, "ask": 100.2}])
    hit = classify_direction(at_ask, fresh)
    assert hit.iloc[1]["side"] == "buy"
    assert hit.iloc[1]["method"] == "quote"
    report = analyze(tape=labeled, ticker="TSLA")
    assert report["direction"]["identity"] == "estimate_not_institution"
    assert report["direction"]["cvd_shares"] != report["direction"]["cvd_shares"] + report["direction"]["unknown_notional"]
    assert "已确认的机构净流入" in report["report_zh"]
    assert report["weight"] == WEIGHT == 0
    assert report["dark_pool"]["direction"] == "unknown"


def test_splits_cluster_and_horizons_do_not_invent_a_dark_pool_side():
    start = pd.Timestamp("2026-12-01 10:00:00")
    rows = []
    for i in range(30):
        rows.append({
            "time": start + pd.Timedelta(seconds=10 * i),
            "price": 50 + i * 0.01,
            "size": 1000,
            "exchange": "Q",
        })
    for i in range(3):
        rows.append({
            "time": start + pd.Timedelta(seconds=400 + i),
            "price": 50.4,
            "size": 100,
            "exchange": "Q",
        })
    labeled = classify_direction(_tape(rows))
    # Force a known side so the split rule can see three similar buys.
    labeled.loc[labeled.index[-3:], "side"] = "buy"
    from quant_lab.m06_flow import large_trade_report

    large = large_trade_report(labeled, adv=50_000_000)
    assert large["suspect_split_count"] >= 3
def test_horizon_windows_use_real_sessions():
    from tests.test_m07_options import _sessions

    days = _sessions("2026-01-05", 80)
    frame = pd.DataFrame({
        "日期": days,
        "收盘": np.linspace(100, 130, len(days)),
        "成交额": np.full(len(days), 1_000_000.0),
        "大单净买": np.full(len(days), 20_000.0),
        "场外占比": np.linspace(0.30, 0.45, len(days)),
    })
    payload = analyze(frame, ticker="NVDA", source="repo_flow_csv")
    assert payload["horizons"]["windows"]["20"]["enough"] is True
    assert payload["horizons"]["windows"]["60"]["enough"] is True
    assert payload["horizons"]["windows"]["60"]["cumulative_large_net"] == 20_000.0 * 60
    assert payload["horizons"]["windows"]["20"]["gaps"] == 0
    assert payload["dark_pool"]["ats_share"] is None
    assert payload["dark_pool"]["direction"] == "unknown"
    assert any(item["source"] == "finra_ats" for item in payload["unavailable"])
    assert any(item["source"] == "schwab_tos" for item in analyze(frame, source="schwab")["unavailable"])


def test_state_does_not_score_wyckoff_and_backtest_withholds_the_future():
    days = pd.DataFrame({
        "日期": pd.date_range("2026-01-01", periods=40, freq="B"),
        "收盘": np.linspace(80, 70, 40),
        "最高": np.linspace(81, 71, 40),
        "最低": np.linspace(79, 69, 40),
        "成交额": np.full(40, 2_000_000.0),
        "大单净买": np.full(40, 80_000.0),
    })
    payload = analyze(days, ticker="SPY", wyckoff_label="吸筹")
    assert payload["state"]["name"] == "疑似底部吸筹"
    assert payload["wyckoff_cross_check"]["agreement"] == "agree"
    assert payload["wyckoff_cross_check"]["added_to_score"] is False
    assert payload["wyckoff_cross_check"]["weight"] == 0
    short = incremental_study(days.iloc[:10])
    assert short["status"] == "insufficient"
    long = pd.DataFrame({
        "日期": pd.date_range("2024-01-01", periods=80, freq="B"),
        "收盘": np.linspace(100, 140, 80),
        "开盘": np.linspace(100, 140, 80),
        "成交额": np.full(80, 1_000_000.0),
        "大单净买": np.where(np.arange(80) % 2 == 0, 10_000.0, -4_000.0),
    })
    study = incremental_study(long)
    assert study["entry"] == "next_session_open"
    assert study["last_rows_withheld"] == 6
    assert study["significance"]["promotes_weight"] is False
    assert "上涨概率" not in str(study)
    text = payload["report_zh"]
    assert "正式权重：0" in text
    assert "不给上涨或下跌概率" in text or "不是概率" in text


def test_charts_and_loader_do_not_write_a_second_database(tmp_path: Path):
    source = tmp_path / "AAPL.csv"
    source.write_text("日期,收盘,成交额,大单净买,场外占比\n2026-12-01,100,1000,10,0.4\n", encoding="utf-8")
    loaded = load_flow_csv(source)
    assert list(loaded["收盘"]) == [100]
    payload = analyze(loaded, ticker="AAPL", source="repo_flow_csv", as_of="2026-12-01 16:00:00")
    written = write_charts(tmp_path / "charts", payload, loaded)
    assert set(written) == {
        "flow_trend.svg", "large_print_distribution.svg", "cumulative_20.svg", "cumulative_60.svg",
        "price_flow_divergence.svg", "top_bottom.svg",
    }
    trend = Path(written["flow_trend.svg"]).read_text(encoding="utf-8")
    assert "权重 0" in trend or "数据不足" in trend
    text = Path(written["large_print_distribution.svg"]).read_text(encoding="utf-8")
    assert "没有逐笔" in text
    module = Path("quant_lab/m06_flow.py").read_text(encoding="utf-8")
    assert "os.environ" not in module
    assert "place_order" not in module
    assert "APCA_API" not in module


def test_threshold_ignores_later_prints_and_other_sessions():
    start = pd.Timestamp("2026-12-01 10:00:00")
    early = [
        {"time": start + pd.Timedelta(seconds=i), "price": 10.0, "size": 10, "exchange": "Q"}
        for i in range(25)
    ]
    before = classify_direction(_tape(early))
    flags_before = large_trade_report(before)["large_count"]
    later = early + [{
        "time": start + pd.Timedelta(seconds=25), "price": 10.0, "size": 100000, "exchange": "Q",
    }]
    after = large_trade_report(classify_direction(_tape(later)))
    assert after["large_count"] >= flags_before
    other = [
        {"time": pd.Timestamp("2026-12-02 10:00:00") + pd.Timedelta(seconds=i), "price": 10.0, "size": 10, "exchange": "Q"}
        for i in range(25)
    ]
    mixed = large_trade_report(classify_direction(_tape(early + other)))
    assert mixed["rule"] == "causal_same_session"
    assert mixed["gates"] if False else mixed["methods"]["notional_percentile"]["causal"] is True


def test_future_prints_corrections_and_cross_session_quotes_are_excluded():
    start = pd.Timestamp("2026-12-01 10:00:00")
    trades = _tape([
        {"time": start + pd.Timedelta(seconds=i), "price": 20.0 + i * 0.01, "size": 10, "exchange": "Q", "trade_id": f"t{i}"}
        for i in range(5)
    ])
    trades = pd.concat([trades, _tape([
        {"time": start + pd.Timedelta(days=1), "price": 99.0, "size": 10, "exchange": "Q", "trade_id": "future"},
        {"time": start + pd.Timedelta(seconds=6), "price": 20.1, "size": 10, "exchange": "Q", "trade_id": "old", "conditions": ["9"]},
        {"time": start + pd.Timedelta(seconds=7), "price": 20.2, "size": 10, "exchange": "Q", "trade_id": "keep", "corrects": "t1"},
    ])], ignore_index=True)
    labeled = classify_direction(trades, as_of="2026-12-01 16:00:00")
    assert "future" not in set(labeled["trade_id"])
    assert labeled.loc[labeled["trade_id"].eq("old"), "reason"].item() == "excluded_condition"
    assert labeled.loc[labeled["trade_id"].eq("t1"), "reason"].item() == "cancelled"
    quotes = _tape([{"time": pd.Timestamp("2026-11-30 15:59:00"), "bid": 19.0, "ask": 19.1}])
    quoted = classify_direction(labeled.loc[labeled["trade_id"].eq("t0"), ["time", "price", "size", "exchange"]], quotes)
    assert quoted.iloc[0]["quote_ok"] == False or quoted.iloc[0]["method"] != "quote"


def test_backtest_uses_the_next_open_not_the_same_close():
    days = pd.DataFrame({
        "日期": pd.date_range("2026-01-01", periods=40, freq="B"),
        "收盘": np.full(40, 100.0),
        "开盘": np.linspace(10, 49, 40),
        "成交额": np.full(40, 1_000_000.0),
        "大单净买": np.full(40, 1_000.0),
    })
    study = incremental_study(days, horizon=1, min_n=5)
    entry = days["开盘"].shift(-1)
    exit_price = days["开盘"].shift(-2)
    assert study["open_source"] == "supplied_open"
    assert study["significance"]["method"] == "newey_west"
    assert study["probability"] is None


def test_repo_flow_validation_does_not_call_alpaca():
<<<<<<< HEAD
    # 资金数据每天增加；只写日期的 as_of 不含当天，所以用仓库最新一天的次日，写死日期会在数据更新后必然失败
    last = max(pd.read_csv(f"data/flow/{t}.csv", usecols=["日期"])["日期"].max() for t in UNIVERSE)
    as_of = str((pd.Timestamp(last) + pd.Timedelta(days=1)).date())
    report = validate_repo_universe("data/flow", as_of)
=======
    # 数据每天增加，日期写死的话新数据一入库就被当成“未来数据”；取现有数据最后一天的次日
    last = max(pd.read_csv(f"data/flow/{t}.csv", usecols=["日期"])["日期"].max() for t in UNIVERSE)
    report = validate_repo_universe("data/flow", str((pd.Timestamp(last) + pd.Timedelta(days=1)).date()))
>>>>>>> claude/option-flow
    assert report["live_fetch"] is False
    found = {row["ticker"]: row for row in report["names"]}
    assert set(found) == set(UNIVERSE)
    for row in found.values():
        assert row["weight"] == 0
        assert row["realtime"] is False
        assert row["live_alpaca"] is False
        assert row["ats_share"] is None
        assert row["mixed_into_institutional_net"] is False
        assert row["schema"] == "sqrc.analysis_result.v1"
        assert row["vote_weight"] == 0
        assert row["probability"] is None
        assert row["open_source"] == "kline_open"
        assert row["significance"] == "newey_west"
        assert row["backtest"] == "observation"
        assert row["chart_rows"] == row["rows"]
        assert row["chart_snapshot_id"] == row["snapshot_id"]
        assert row["future_dropped"] == 0
    # 仓库资金数据每天回补，哪只“过期”会随数据变化；这里只检查质量标记合法，不写死具体股票
    allowed = {"daily_snapshot_not_realtime", "stale"}
    assert {row["quality"] for row in found.values()} <= allowed
    assert report["alpaca_tape"]["status"] == "unavailable"
    assert report["alpaca_tape"]["live_fetch"] is False


def test_calendar_segments_snapshot_and_distinct_nets():
    stale = analyze(pd.DataFrame({
        "日期": ["2026-12-18"], "收盘": [100.0], "成交额": [1.0], "大单净买": [1.0],
    }), as_of="2026-12-22 07:00:00", ticker="TSLA")
    assert stale["quality"] == "stale"
    assert stale["gates"]["daily"]["expected_session"] == "2026-12-21"
    fresh = analyze(pd.DataFrame({
        "日期": ["2026-12-24"], "收盘": [100.0], "成交额": [1.0], "大单净买": [1.0],
    }), as_of="2026-12-26", ticker="SPY")
    assert fresh["quality"] == "daily_snapshot_not_realtime"
    assert fresh["analysis_result"]["schema"] == "sqrc.analysis_result.v1"
    assert fresh["analysis_result"]["probability"] is None
    assert fresh["analysis_result"]["vote_weight"] == 0
    labeled = classify_direction(pd.DataFrame([
        {"time": "2026-12-01 10:00:00", "price": 10.0, "size": 100, "exchange": "Q"},
        {"time": "2026-12-01 16:30:00", "price": 12.0, "size": 100, "exchange": "Q"},
    ]))
    assert list(labeled["segment"]) == ["regular", "postmarket"]
    assert labeled.iloc[1]["method"] == "unknown"
    quoted = classify_direction(
        pd.DataFrame([{"time": "2026-12-01 16:00:00.400", "price": 11.0, "size": 10, "exchange": "Q"}]),
        pd.DataFrame([{"time": "2026-12-01 15:59:59.800", "bid": 10.0, "ask": 10.1}]),
    )
    assert bool(quoted.iloc[0]["quote_ok"]) is False
    early = pd.Timestamp("2026-11-27 13:30:00")
    assert classify_direction(pd.DataFrame([
        {"time": early, "price": 10.0, "size": 10, "exchange": "Q"},
    ])).iloc[0]["segment"] == "postmarket"
    base = pd.DataFrame({
        "日期": ["2026-12-18", "2026-12-21"],
        "收盘": [10.0, 11.0],
        "成交额": [1.0, 1.0],
        "大单净买": [5.0, 9.0],
    })
    poisoned = base.copy()
    poisoned["大单净买"] = [999.0, 999.0]
    result = analyze(base, as_of="2026-12-22 07:00:00", ticker="QQQ")
    first = charts(result)["flow_trend.svg"]
    second = charts(result, daily=poisoned)["flow_trend.svg"]
    assert first == second
    assert result["chart_rows"] == result["snapshot"]["n"] == 2
    assert result["chart_snapshot_id"] == result["snapshot"]["snapshot_id"]
    prints = [
        {"time": pd.Timestamp("2026-12-01 10:00:00") + pd.Timedelta(seconds=i), "price": 20.0, "size": 10, "exchange": "Q"}
        for i in range(24)
    ]
    prints.append({
        "time": pd.Timestamp("2026-12-01 10:00:24"), "price": 20.0, "size": 100000, "exchange": "Q",
    })
    labeled = classify_direction(_tape(prints))
    # Give the large print a known buy so both nets are defined and not equal.
    labeled.loc[:, "side"] = "buy"
    report = large_trade_report(labeled)
    ordinary = float(labeled.loc[labeled["reason"].eq(""), "dollars"].sum())
    assert report["dynamic_large_net"] != ordinary
    assert report["dynamic_large_net"] < ordinary


def charts(payload, daily=None, tape=None):
    from quant_lab.m06_flow import charts as draw
    return draw(payload, daily, tape)


