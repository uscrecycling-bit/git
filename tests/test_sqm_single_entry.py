import pandas as pd

from quant_lab import unified_model as um

from quant_lab.unified_model import current_result, load_formal_results
from scripts.scorecard import sqm_fields
from scripts.sixa_v2 import default_tickers, sqm_payload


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
