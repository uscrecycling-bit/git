"""Regression tests for P1 4D deep reports/charts (Technical, Multi-Window Flow, Sentiment, Valuation)
and P2 real-data-only stock/option block orders and anomaly alerts."""
from pathlib import Path

import pandas as pd
import pytest

from apps.sqrc_quant_bot.analysis import AnalysisService, compute_snapshot_hash
from apps.sqrc_quant_bot.block_alerts import (
    BlockAlertConfig,
    BlockOrderAnomalyDetector,
    render_block_anomaly_report,
    scan_eod_block_anomalies,
)
from apps.sqrc_quant_bot.charting import render_card, validate_chart_png
from apps.sqrc_quant_bot.conversation import detailed_report, format_valuation_summary, parse_intent, validate_intent
from apps.sqrc_quant_bot.data import RepositoryReader


def test_real_repo_4d_analysis_and_four_validated_charts(tmp_path: Path):
    """Verify real committed repo data produces 4D snapshot, consistent hash, and 4 valid PNG charts."""
    root = Path(__file__).resolve().parents[1]
    reader = RepositoryReader(root)
    if not (root / "data" / "kline" / "TSLA.csv").is_file():
        pytest.skip("real TSLA kline unavailable in checkout")

    service = AnalysisService(reader)
    card, history = service.analyze_with_history("TSLA")
    assert card["result_status"] == "snapshot"
    assert history is not None and not history.empty
    assert len(card["snapshot_hash"]) == 64
    assert card["snapshot_hash"] == compute_snapshot_hash(card)

    # Multi-window flow from data/flow/TSLA.csv (if present in repo)
    if (root / "data" / "flow" / "TSLA.csv").is_file():
        assert "1d" in card["flow"].get("windows", {})
        assert "5d" in card["flow"].get("windows", {})

    # Valuation from real data/cashflow_flags.csv (if TSLA present)
    assert "valuation" in card and "options_unusual" in card
    report = detailed_report(card)
    assert "## ① 技术面（优先）" in report
    assert "## ② 主力资金（多周期）与 ③ 市场情绪" in report
    assert "## ④ 估值、期权、基本面及宏观" in report
    assert "非实时" in report and "正式权重 0" in report

    # Render all 4 charts from the exact same immutable snapshot
    rendered = render_card(service, "TSLA", tmp_path, card=card, history=history, include_4d_chart=True)
    assert len(rendered["charts"]) == 4
    assert rendered["charts_valid"] is True
    assert rendered["snapshot_hash"] == card["snapshot_hash"]
    for chart_path in rendered["charts"]:
        ok, _ = validate_chart_png(chart_path)
        assert ok


def test_4d_synthetic_valuation_and_options_loaders_without_fabrication(tmp_path: Path):
    (tmp_path / "data" / "kline").mkdir(parents=True)
    (tmp_path / "data" / "flow").mkdir(parents=True)
    (tmp_path / "data" / "fear_greed").mkdir(parents=True)
    (tmp_path / "data" / "w3data").mkdir(parents=True)
    (tmp_path / "data" / "options_unusual").mkdir(parents=True)

    # Minimal valid cashflow_flags.csv + w3data/latest.json + options_unusual + aaii
    (tmp_path / "data" / "cashflow_flags.csv").write_text(
        "代码,状态,经营现金流,净利润,F分数,F项数,申报日\nAAPL,正常,145000000000,132000000000,9,9,2026-11-03\n",
        encoding="utf-8",
    )
    (tmp_path / "data" / "w3data" / "latest.json").write_text(
        '{"日期":"2026-12-18","价值前20":{"计算日":"2026-12-18","名单":["AAPL"]},"好公司":{"计算日":"2026-12-18","分数":{"AAPL":{"便宜":0.82,"盈利能力":0.95,"应计质量":0.74}}}}',
        encoding="utf-8",
    )
    (tmp_path / "data" / "options_unusual" / "2026-12-18.csv").write_text(
        "代码,方向,行权价,到期,到期天数,虚值%,量/仓,成交额(百万$)\nAAPL,看涨,260.0,01-15,28,2.1,12.5,9.40\n",
        encoding="utf-8",
    )
    (tmp_path / "data" / "aaii.csv").write_text(
        "week_ending,bullish,neutral,bearish\n2026-12-16,38.2,21.0,40.8\n",
        encoding="utf-8",
    )

    reader = RepositoryReader(tmp_path)
    val_ds = reader.valuation("AAPL")
    assert val_ds.status == "snapshot" and val_ds.frame is not None
    assert reader.valuation("MISSING").status == "missing"

    opt_ds = reader.options_unusual("AAPL")
    assert opt_ds.frame is not None and len(opt_ds.frame) == 1
    assert reader.options_unusual("MISSING").status == "missing"

    aaii_ds = reader.market_sentiment()
    assert aaii_ds.status == "snapshot" and aaii_ds.as_of == "2026-12-16"

    summary = format_valuation_summary({"ticker": "MISSING", "valuation": {"status": "missing"}})
    assert "数据不足" in summary and "不推测" in summary


def test_p1_chinese_routing_supports_valuation_and_p2_anomalies():
    v = validate_intent(parse_intent("美光估值怎么样"))
    assert (v.tool, v.ticker) == ("valuation", "MU")
    v_follow = validate_intent(parse_intent("现金流和F分数呢", "AAPL"))
    assert (v_follow.tool, v_follow.ticker) == ("valuation", "AAPL")
    a = validate_intent(parse_intent("查一下TSLA期权大单"))
    assert (a.tool, a.ticker) == ("anomaly", "TSLA")
    a2 = validate_intent(parse_intent("有没有股票大单或异常预警", "NVDA"))
    assert (a2.tool, a2.ticker) == ("anomaly", "NVDA")


def test_p2_live_block_order_and_anomaly_detector_is_fail_closed():
    detector = BlockOrderAnomalyDetector(BlockAlertConfig())
    # Regular NYSE session: 2026-12-18 15:00:00Z = 10:00:00 EST
    t_event = "2026-12-18T15:00:00Z"
    t_recv = "2026-12-18T15:00:02Z"

    # 1) Verified live stock block trade fires once and deduplicates
    stock_event = {
        "T": "t", "S": "TSLA", "i": "trade-1", "p": 400.0, "s": 1000,
        "bid": 399.9, "ask": 400.0, "t": t_event, "_received_at": t_recv,
        "_feed": "sip", "_feed_verified": True, "_entitlement_verified": True,
    }
    alerts = detector.on_event(stock_event)
    assert len(alerts) == 1
    assert alerts[0]["alert_type"] == "stock_block_trade"
    assert alerts[0]["is_realtime"] is True
    assert alerts[0]["notional_usd"] == 400_000.0
    assert alerts[0]["quote_side"] == "ask_side"
    assert detector.on_event(stock_event) == []  # deduplicated

    # 2) Verified live option block trade fires
    opt_event = {
        "T": "ot", "S": "NVDA", "i": "opt-1", "option_symbol": "NVDA260116C00150000",
        "right": "CALL", "strike": 150.0, "expiry": "2026-01-16",
        "p": 5.0, "s": 300, "oi": 80, "t": t_event, "_received_at": t_recv,
        "_feed": "opra_live", "_feed_verified": True, "_entitlement_verified": True,
    }
    opt_alerts = detector.on_event(opt_event)
    assert len(opt_alerts) == 1
    assert opt_alerts[0]["alert_type"] == "option_block_trade"
    assert opt_alerts[0]["notional_usd"] == 150_000.0
    assert opt_alerts[0]["vol_oi_ratio"] == 3.75

    # 3) Verified live bar price/volume anomaly fires
    bar_event = {
        "T": "b", "S": "MU", "o": 100.0, "c": 104.5, "v": 300_000, "avg_volume": 100_000,
        "t": t_event, "_received_at": t_recv,
        "_feed": "sip", "_feed_verified": True, "_entitlement_verified": True,
    }
    bar_alerts = detector.on_event(bar_event)
    assert len(bar_alerts) == 1
    assert bar_alerts[0]["alert_type"] == "price_volume_anomaly"
    assert len(bar_alerts[0]["reasons"]) == 2

    # 4) Fail-closed gates: delayed, unverified, unentitled, stale, future, backfill, off-hours ALL blocked
    blocked_cases = [
        {**stock_event, "i": "d1", "_feed": "delayed_sip"},
        {**stock_event, "i": "d2", "_feed": "simulated"},
        {**stock_event, "i": "d3", "_feed_verified": False},
        {**stock_event, "i": "d4", "_entitlement_verified": False},
        {**stock_event, "i": "d5", "_received_at": "2026-12-18T15:05:00Z"},  # 300s stale
        {**stock_event, "i": "d6", "t": "2026-12-18T15:01:00Z"},  # 58s future
        {**stock_event, "i": "d7", "_backfill": True},
        {**stock_event, "i": "d8", "t": "2026-12-18T23:30:00Z", "_received_at": "2026-12-18T23:30:01Z"},  # off-hours
    ]
    for bad in blocked_cases:
        assert detector.on_event(bad) == []


def test_p2_eod_anomaly_scanner_reads_real_snapshot_and_discloses_non_realtime(tmp_path: Path):
    (tmp_path / "data" / "kline").mkdir(parents=True)
    (tmp_path / "data" / "flow").mkdir(parents=True)
    (tmp_path / "data" / "options_unusual").mkdir(parents=True)

    # 22 valid NYSE sessions in Oct 2026 (no NYSE holidays) with +6.5% jump and 3.2x RVOL spike
    dates = pd.bdate_range("2026-10-01", periods=22)
    last_day = dates[-1].date().isoformat()
    rows = ["Date,Open,High,Low,Close,Volume"]
    for idx, dt in enumerate(dates):
        close = 100.0 if idx < 21 else 106.5
        vol = 1_000_000 if idx < 21 else 3_200_000
        rows.append(f"{dt.date().isoformat()},{close-1},{close+1},{close-2},{close},{vol}")
    (tmp_path / "data" / "kline" / "TSLA.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (tmp_path / "data" / "flow" / "TSLA.csv").write_text(
        f"日期,收盘,大单净买,特大单净买,场外大宗\n{last_day},106.5,85000000,62000000,40000000\n",
        encoding="utf-8",
    )
    (tmp_path / "data" / "options_unusual" / f"{last_day}.csv").write_text(
        "代码,方向,行权价,到期,到期天数,虚值%,量/仓,成交额(百万$)\nTSLA,看涨,450.0,01-16,32,5.0,15.0,11.2\n",
        encoding="utf-8",
    )

    result = scan_eod_block_anomalies(RepositoryReader(tmp_path), "TSLA")
    assert result["is_realtime"] is False
    assert result["live_feed_status"] == "not_connected"
    kinds = {item["kind"] for item in result["anomalies"]}
    assert {"eod_price_move", "eod_volume_spike", "eod_stock_large_order", "eod_stock_xlarge_order", "eod_option_unusual"}.issubset(kinds)
    rendered = render_block_anomaly_report(result)
    assert "非实时" in rendered and "不构成交易指令" in rendered and "期权异动" in rendered
