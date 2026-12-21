from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from apps.sqrc_quant_bot.data import RepositoryReader, normalize_symbol
from apps.sqrc_quant_bot.discord_adapter import parse_chinese_query
from apps.sqrc_quant_bot.stream import FEEDS, FlowAccumulator, probe_feed


def test_normalize_symbol_and_reject_invalid():
    assert normalize_symbol("brk.b") == "BRK-B"
    with pytest.raises(ValueError):
        normalize_symbol("../token")


def test_reader_marks_freshness_and_missing_rows(tmp_path: Path):
    (tmp_path / "data/kline").mkdir(parents=True)
    pd.DataFrame([{"Date": "2026-12-18", "Open": 10, "High": 11, "Low": 9,
                   "Close": 10.5, "Volume": 100}]).to_csv(tmp_path / "data/kline/MU.csv", index=False)
    (tmp_path / "data/flow").mkdir(parents=True)
    pd.DataFrame([{"日期": "2026-12-18", "主动净流入": 123}]).to_csv(tmp_path / "data/flow/MU.csv", index=False)
    reader = RepositoryReader(tmp_path)
    assert reader.history("MU").as_of == "2026-12-18"
    assert reader.flow("MU").detail.startswith("每日派生")
    assert reader.history("NOPE").status == "missing"


def test_flow_accumulator_labels_auction_and_off_exchange_separately():
    flow = FlowAccumulator()
    # A regular eligible trade establishes tick direction.
    flow.add({"p": 10, "s": 100, "t": "2026-12-18T20:59:59.000Z", "c": [], "x": "P"})
    flow.add({"p": 10.1, "s": 100, "t": "2026-12-18T20:59:59.500Z", "c": [], "x": "P"})
    before = flow.snapshot()["active_tick_net"]
    closing = flow.add({"p": 10.2, "s": 1000, "t": "2026-12-18T21:00:00.000Z", "c": [], "x": "P"})
    assert closing["closing_auction_turnover"] == pytest.approx(10200)
    assert closing["active_tick_net"] == before
    dark = flow.add({"p": 10.3, "s": 100, "t": "2026-12-18T21:00:01.000Z", "c": [], "x": "D"})
    assert dark["off_exchange_turnover"] == pytest.approx(1030)
    assert dark["status"] == "provisional_intraday"


def test_flow_accumulator_uses_new_york_trading_date():
    flow = FlowAccumulator()
    first = flow.add({"p": 2, "s": 2, "t": "2026-12-19T01:00:00Z", "c": [], "x": "P"})
    assert first["session"] == "2026-12-18"


def test_chinese_query_routes_without_external_ai():
    assert parse_chinese_query("看 MU 波浪") == ("wave", "MU")
    assert parse_chinese_query("TSLA 海龟 S2") == ("turtle", "TSLA")
    assert parse_chinese_query("查看状态") == ("status", "")
    assert parse_chinese_query("看 MU 主力资金和情绪") == ("flow", "MU")


def test_feed_probe_requires_credentials(monkeypatch):
    monkeypatch.delenv("APCA_API_KEY_ID", raising=False)
    monkeypatch.delenv("APCA_API_SECRET_KEY", raising=False)
    assert probe_feed("overnight")["state"] == "credentials_missing"
    with pytest.raises(ValueError):
        probe_feed("unsupported")


@pytest.mark.parametrize("ticker", ["MU", "SPCX", "TSLA", "VST"])
def test_real_repository_snapshot_cards(ticker):
    root = Path(__file__).resolve().parents[1]
    reader = RepositoryReader(root)
    dataset = reader.history(ticker)
    if dataset.frame is None:
        pytest.skip(f"real historical file unavailable in checkout: {ticker}")
    from apps.sqrc_quant_bot.analysis import AnalysisService

    card = AnalysisService(reader).analyze(ticker)
    assert card["result_status"] == "snapshot"
    assert card["data_source"] == f"data/kline/{ticker}.csv"
    assert card["as_of"] == dataset.as_of
    assert card["formal_weight"] == 0
    assert card["validated_status"] == "观察"
    assert "status" in card["flow"] and "status" in card["sentiment"]
    assert "S1" in card["turtle"] and "S2" in card["turtle"]
    assert isinstance(card["elliott"], dict)


def test_real_snapshot_chart_rendering(tmp_path: Path):
    from apps.sqrc_quant_bot.analysis import AnalysisService
    from apps.sqrc_quant_bot.charting import render_card

    root = Path(__file__).resolve().parents[1]
    result = render_card(AnalysisService(RepositoryReader(root)), "MU", tmp_path)
    if result["card"].get("result_status") != "snapshot":
        pytest.skip("MU snapshot unavailable in checkout")
    assert len(result["charts"]) == 2
    assert all(Path(chart).is_file() and Path(chart).stat().st_size > 1000 for chart in result["charts"])


def test_probe_feed_table_is_explicit():
    assert {"sip", "iex", "boats", "overnight"}.issubset(FEEDS)

