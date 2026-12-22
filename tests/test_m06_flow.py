"""M06 stays an observation. No network, no secrets, no production weight."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from quant_lab.m06_flow import (
    WEIGHT,
    analyze,
    classify_direction,
    incremental_study,
    load_flow_csv,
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
    assert rich["large_trade"]["fixed_dollar_threshold"] is None
    assert poor["large_trade"]["methods"]["notional_percentile"]["threshold"] != (
        rich["large_trade"]["methods"]["notional_percentile"]["threshold"]
    )
    assert rich["large_trade"]["methods"]["notional_percentile"]["threshold"] != 200_000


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
    days = pd.DataFrame({
        "日期": pd.date_range("2026-01-01", periods=60, freq="B"),
        "收盘": np.linspace(100, 130, 60),
        "成交额": np.full(60, 1_000_000.0),
        "大单净买": np.concatenate([np.full(40, 20_000.0), np.full(20, -30_000.0)]),
        "场外占比": np.linspace(0.30, 0.45, 60),
    })
    payload = analyze(days, ticker="NVDA", source="repo_flow_csv")
    assert payload["horizons"]["windows"]["20"]["enough"] is True
    assert payload["horizons"]["windows"]["60"]["enough"] is True
    assert payload["horizons"]["windows"]["20"]["divergence"] == "price_up_flow_down"
    assert payload["dark_pool"]["ats_share"] is None
    assert payload["dark_pool"]["direction"] == "unknown"
    assert any(item["source"] == "finra_ats" for item in payload["unavailable"])
    assert any(item["source"] == "schwab_tos" for item in analyze(days, source="schwab")["unavailable"])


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
        "成交额": np.full(80, 1_000_000.0),
        "大单净买": np.where(np.arange(80) % 2 == 0, 10_000.0, -4_000.0),
    })
    study = incremental_study(long)
    assert study["last_rows_withheld"] == 5
    assert study["n_signal"] <= study["n_valid"]
    assert "上涨概率" not in str(study)
    text = payload["report_zh"]
    assert "正式权重：0" in text
    assert "不给上涨或下跌概率" in text or "不是概率" in text


def test_charts_and_loader_do_not_write_a_second_database(tmp_path: Path):
    source = tmp_path / "AAPL.csv"
    source.write_text("日期,收盘,成交额,大单净买,场外占比\n2026-12-01,100,1000,10,0.4\n", encoding="utf-8")
    loaded = load_flow_csv(source)
    assert list(loaded["收盘"]) == [100]
    payload = analyze(loaded, ticker="AAPL", source="repo_flow_csv", as_of="2026-12-01")
    written = write_charts(tmp_path / "charts", payload, loaded)
    assert set(written) == {
        "flow_trend.svg", "large_print_distribution.svg", "cumulative_20.svg", "cumulative_60.svg",
    }
    trend = Path(written["flow_trend.svg"]).read_text(encoding="utf-8")
    assert "权重 0" in trend or "数据不足" in trend
    text = Path(written["large_print_distribution.svg"]).read_text(encoding="utf-8")
    assert "没有逐笔" in text
    module = Path("quant_lab/m06_flow.py").read_text(encoding="utf-8")
    assert "os.environ" not in module
    assert "place_order" not in module
    assert "api_key" not in module.lower() or "api_key" not in module
