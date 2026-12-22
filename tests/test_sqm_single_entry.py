import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from quant_lab import unified_model as um

from quant_lab.unified_model import (current_result, expected_completed_session, format_formal_sqm,
                                     latest_exchange_session, load_formal_results, shared_analysis_result, format_shared_analysis)
from apps.sqrc_quant_bot.discord_adapter import append_sqm_result
from scripts.scorecard import sqm_fields
from scripts.sixa_v2 import default_tickers, sqm_payload, v3_bundle_status


def test_formal_results_are_shared_and_fail_closed_on_stale_sessions(tmp_path):
    path = tmp_path / "resonance_board.csv"
    pd.DataFrame([
        {"代码": "TSLA", "price_as_of": "2026-12-04", "统一结论": "✅ 买（价值因子）", "统一仓位": 0.1, "正式状态": "current"},
        {"代码": "NVDA", "price_as_of": "2026-12-03", "统一结论": "— 数据日期不符（不进正式名单）", "统一仓位": 0.0, "正式状态": "stale"},
        {"代码": "SPCX", "price_as_of": "2026-12-04", "统一结论": "— 观察（未验证信号 0 权重）", "统一仓位": 0.0, "正式状态": "current"},
        {"代码": "PG", "price_as_of": "2026-12-04", "统一结论": "⏳ 等（大盘闸门关闭）", "统一仓位": 0.0, "正式状态": "current"},
    ]).to_csv(path, index=False)
    results = load_formal_results(path)
    assert current_result(results, "TSLA", "2026-12-04")["conclusion"] == "✅ 买（价值因子）"
    assert current_result(results, "NVDA", "2026-12-04") == {
        "status": "stale", "as_of": "2026-12-03", "conclusion": None, "position": 0.0}
    assert sqm_fields(results, "SPCX", "2026-12-04") == {
        "formal_conclusion": "— 观察（未验证信号 0 权重）", "formal_position_pct": 0.0,
        "sqm_status": "current", "sqm_as_of": "2026-12-04"}
    assert sqm_fields(results, "PG", "2026-12-03")["formal_conclusion"] is None


def test_sixa_default_tickers_include_all_focus_and_watchlist_symbols(tmp_path):
    (tmp_path / "focus.txt").write_text("TSLA\nSPCX\n", encoding="utf-8")
    (tmp_path / "watchlist.txt").write_text("PG\n", encoding="utf-8")
    tickers = default_tickers(tmp_path)
    assert {"TSLA", "SPCX", "PG", "SPY", "NVDA"} <= set(tickers)
    assert len(tickers) == len(set(tickers))


def test_missing_sqm_result_does_not_create_a_formal_recommendation(tmp_path):
    fields = sqm_fields(load_formal_results(tmp_path / "missing.csv"), "TSLA", "2026-12-04")
    assert fields == {"formal_conclusion": None, "formal_position_pct": 0.0,
                      "sqm_status": "missing", "sqm_as_of": None}

def test_four_acceptance_tickers_share_the_exact_published_sqm_result(tmp_path):
    day = "2026-12-04"
    board = pd.DataFrame({
        "代码": ["TSLA", "NVDA", "SPCX", "PG"],
        "price_as_of": [day] * 4,
        "顶部结论": ["", "", "", "🔴 离场"],
        "止损%": [-0.08] * 4,
    })
    decisions = um.SQM.evaluate(board, {"TSLA"}, {"状态": "开放", "仓位上限": 0.4}, as_of=day)
    decisions["正式状态"] = "current"
    path = tmp_path / "resonance_board.csv"
    decisions.to_csv(path, index=False)
    results = load_formal_results(path)
    for ticker in ("TSLA", "NVDA", "SPCX", "PG"):
        sixa = sqm_payload(results, ticker, day)
        card = sqm_fields(results, ticker, day)
        assert sixa["conclusion"] == card["formal_conclusion"]
        assert sixa["position_pct"] == card["formal_position_pct"]
        assert sixa["status"] == card["sqm_status"] == "current"
    assert sqm_payload(results, "TSLA", day)["conclusion"].startswith("✅")
    assert sqm_payload(results, "PG", day)["conclusion"].startswith("🔴")

def test_stale_source_status_cannot_be_promoted_by_matching_consumer_date(tmp_path):
    path = tmp_path / "resonance_board.csv"
    pd.DataFrame([{"代码": "NVDA", "price_as_of": "2026-12-04",
                   "统一结论": "— 数据日期不符（不进正式名单）", "统一仓位": 0.0,
                   "正式状态": "stale"}]).to_csv(path, index=False)
    result = current_result(load_formal_results(path), "NVDA", "2026-12-04")
    assert result["status"] == "stale" and result["conclusion"] is None and result["position"] == 0.0



def test_nyse_calendar_weekend_holiday_and_stale_source(tmp_path):
    assert latest_exchange_session("2026-12-06") == "2026-12-04"  # Sunday
    assert latest_exchange_session("2026-11-26") == "2026-11-25"  # Thanksgiving
    assert expected_completed_session("2026-12-06T12:00:00-05:00") == "2026-12-04"
    assert expected_completed_session("2026-11-27T12:59:00-05:00") == "2026-11-25"  # before early close
    assert expected_completed_session("2026-11-27T13:00:00-05:00") == "2026-11-27"  # early close

    path = tmp_path / "data" / "resonance_board.csv"
    path.parent.mkdir()
    pd.DataFrame([{"代码": "TSLA", "price_as_of": "2026-12-04",
                   "统一结论": "✅ 买（价值因子）", "统一仓位": 0.08,
                   "正式状态": "current"}]).to_csv(path, index=False)
    assert current_result(load_formal_results(path), "TSLA", "2026-12-06")["status"] == "current"
    assert current_result(load_formal_results(path), "TSLA", "2026-12-07") == {
        "status": "stale", "as_of": "2026-12-04", "conclusion": None, "position": 0.0}


def test_website_sixa_discord_and_report_share_one_formal_result(tmp_path):
    day = expected_completed_session()
    tickers = ["TSLA", "NVDA", "SPCX", "PG"]
    conclusions = ["✅ 买（价值因子）", "🟠 减仓", "— 观察（未验证信号 0 权重）", "🔴 离场"]
    positions = [0.08, 0.04, 0.0, 0.0]
    path = tmp_path / "data" / "resonance_board.csv"
    path.parent.mkdir()
    pd.DataFrame([{"代码": ticker, "price_as_of": day, "统一结论": conclusion,
                   "统一仓位": position, "正式状态": "current"}
                  for ticker, conclusion, position in zip(tickers, conclusions, positions)]).to_csv(path, index=False)
    results = load_formal_results(path)
    domain_ids = ("market_regime", "trend", "bottom", "top", "breakout_growth",
                  "capital_flow", "options", "sentiment", "valuation", "risk_control")
    domains = {name: {"domain": name, "domain_zh": f"域-{name}", "direction": "neutral",
                      "score": 50.0, "vote_weight": 0.0, "probability": None,
                      "data_quality_status": "ok", "signal_time": day, "evidence": []}
               for name in domain_ids}
    docs = tmp_path / "docs"
    docs.mkdir()
    sixa_path = docs / "sixa.json"
    sixa_path.write_text(json.dumps({
        "schema_version": "2.0",
        "instruments": {ticker: {"analysis": {"schema_version": "sqrc.analysis_bundle.v1",
                                                   "status": "current", "as_of": day,
                                                   "source": "quant_lab.v3.run_all_domains",
                                                   "domains": domains}}
                        for ticker in tickers},
    }), encoding="utf-8")
    for ticker in tickers:
        website = sqm_fields(results, ticker, day)
        sixa = sqm_payload(results, ticker, day)
        discord = append_sqm_result("分析正文", tmp_path, ticker)
        report = format_formal_sqm(tmp_path, ticker, day) + "\n" + format_shared_analysis(tmp_path, ticker, day)
        shared = shared_analysis_result(tmp_path, ticker, day)
        assert website["formal_conclusion"] in discord and website["formal_conclusion"] in report
        assert f"{website['formal_position_pct']:.1f}%" in discord
        assert "V3 十域观察（零票；非正式权重）" in discord
        assert "域-market_regime" in discord and "域-risk_control" in discord
        assert sixa["conclusion"] == website["formal_conclusion"]
        assert sixa["position_pct"] == website["formal_position_pct"]
        assert sixa["status"] == website["sqm_status"] == "current"
        assert set(shared["domains"]) == set(domain_ids)
        assert shared["domains"] == json.loads(sixa_path.read_text(encoding="utf-8"))["instruments"][ticker]["analysis"]["domains"]

    html = (Path(__file__).resolve().parents[1] / "docs" / "index.html").read_text(encoding="utf-8")
    assert 'fetch("sixa.json?' in html
    assert 'ANALYSIS=s.instruments||{}' in html
    assert 'v3data?.status==="current"' in html

def test_v3_publication_rejects_future_and_empty_domain_evidence():
    day = "2026-12-21"
    snap = SimpleNamespace(as_of=day)
    bundle = SimpleNamespace(get=lambda name: snap if name == "kline" else None,
                             snapshots={"kline": snap, "market_context": snap})
    current = {"trend": {"signal_time": day, "evidence": [{"as_of": day}]}}
    future = {"trend": {"signal_time": day, "evidence": [{"as_of": "2026-12-22"}]}}
    assert v3_bundle_status(bundle, current, day) == "current"
    assert v3_bundle_status(bundle, future, day) == "stale"
    assert v3_bundle_status(bundle, {}, day) == "unavailable"
