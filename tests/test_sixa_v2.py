import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from quant_lab import sector_rotation, signals, sixa
from scripts import sixa_report, sixa_v2, volume_report


def test_only_approved_current_validated_evidence_scores(tmp_path, monkeypatch):
    monkeypatch.setattr(signals, "DIR", tmp_path / "signals")
    day = date(2026, 12, 4)
    rows = pd.DataFrame([
        ["价值因子", "AAPL", "多", "有效", "2026-12-03"],
        ["价值因子", "AAPL", "多", "有效", "2026-12-03"],
        ["价值因子", "MSFT", "多", "有效", "2026-12-03"],
        ["价值因子", "AAPL", "空", "有效", "2026-12-05"],
        ["价值因子", "TSLA", "多", "观察", "2026-12-04"],
        ["价值因子", "AMZN", "多", "部分有效", "2026-12-04"],
        ["ML v3", "AAPL", "空", "有效", "2026-12-04"],
        ["共振", "SPY", "多", "观察", "2026-12-04"],
    ], columns=["模型", "代码", "方向", "状态", "日期"])
    roster = {"价值前20": {"计算日": "2026-12-03", "名单": ["AAPL"]}}
    scores = sixa.approved_votes(rows, roster, day)
    assert list(scores) == ["AAPL"]
    assert scores["AAPL"]["net_votes"] == 2
    assert scores["AAPL"]["scope"] == "validated long-horizon selection"
    roster["价值前20"]["名单"] = []
    assert sixa.approved_votes(rows, roster, day) == {}


def test_snapshot_has_six_dimensions_and_keeps_observation_out_of_score(tmp_path, monkeypatch):
    for module in (sixa_v2, sixa_report):
        monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(sixa_v2, "ARCHIVE", tmp_path / "backtests/results")
    monkeypatch.setattr(signals, "DIR", tmp_path / "data/signals")
    monkeypatch.setattr(sixa_v2.news_features, "load", lambda: pd.DataFrame())
    sixa.write_json(tmp_path / "docs/scorecard.json", {"data_date": "2026-12-03", "rows": [
        {"ticker": "SPY", "price": 739.18, "sup": 734, "fg": 15, "moneyflow": 80,
         "dp_dir": "偏空", "p_sup10": 91}]})
    sixa.write_json(tmp_path / "data/w3data/latest.json", {"日期": "2026-12-03", "共振": {"看多": 5, "风险": 0}})
    snapshot = sixa_v2.make_snapshot(["SPY"], pd.Timestamp("2026-12-04 11:00", tz="America/New_York"), live=False)
    spy = snapshot["instruments"]["SPY"]
    assert snapshot["schema_version"] == "2.0"
    assert snapshot["training_status"]["p0_training"] == "paused"
    assert set(spy["dimensions"]) == {"FA", "TA", "MA", "SA", "PA", "EA"}
    assert spy["formal_score"] is None
    assert spy["dimensions"]["SA"]["signals"] and not any(s["score_eligible"] for s in spy["dimensions"]["SA"]["signals"])
    assert spy["dimensions"]["EA"]["status"] == "missing"
    assert snapshot["market"]["resonance"]["看多"] == 5
    assert spy["key_levels"]["touch_10d_random_walk"]["p_sup10"] == .91
    out = tmp_path / "docs/sixa.json"
    sixa.write_json(out, snapshot)
    before = out.read_bytes()
    sixa.write_json(out, snapshot)
    assert before == out.read_bytes()
    assert json.loads(before)["instruments"]["SPY"]["price"] == 739.18


def test_maturity_and_future_cutoff_for_probability_snapshot(tmp_path):
    dates = pd.bdate_range("2024-01-01", periods=40)
    archive = pd.DataFrame({"预测上涨20": .60, "基准上涨20": .55, "预测大跌20": .27, "基准大跌20": .20,
                            "预测波动20": .19, "上涨20": 1., "大跌20": 0.}, index=dates)
    archive.loc[dates[39], "预测上涨20"] = .99
    path = tmp_path / "spy_oos.csv"
    archive.to_csv(path)
    result = sixa.market_probabilities(path, dates[35].date())
    assert result["up"] == .60 and result["not_up"] == .40
    assert result["down_over_5pct"] == .27
    assert result["historical"]["up"]["sample_count"] == 15
    assert result["historical"]["up"]["last_signal"] == dates[14]


def test_sip_flow_ignores_premarket_after_early_close_and_partial_bar():
    zone = "America/New_York"
    stamp = lambda t: pd.Timestamp(f"2026-11-27 {t}", tz=zone)
    idx = pd.DatetimeIndex([stamp(t) for t in ("09:25", "09:30", "12:50", "12:55", "13:00")])
    frame = pd.DataFrame({"Open": [8, 10, 10, 10, 1], "High": [9, 12, 11, 12, 100], "Low": [8, 10, 9, 10, 1],
                          "Close": [9, 12, 9, 12, 100], "Volume": [999, 20, 30, 999, 999]}, index=idx)
    windows = {date(2026, 11, 27): (stamp("09:30"), stamp("13:00"))}
    cutoff = stamp("12:59")
    out = volume_report.summarize_intraday_flow(frame, windows, cutoff).iloc[-1]
    assert out["行情时间"] == stamp("12:55")
    assert out["大单净流入"] == pytest.approx(-(11 + 9 + 9) / 3 * 30)
    closed = volume_report.summarize_intraday_flow(frame, windows, stamp("13:10")).iloc[-1]
    assert closed["行情时间"] == stamp("13:00")
    assert closed["全部净流入"] > 0


def test_gex_archive_and_sector_rotation_reuse_real_date(tmp_path):
    path = tmp_path / "data/options_daily/2026-12-03.csv"
    path.parent.mkdir(parents=True)
    path.write_text("日期,代码,GEX,翻转位,call墙,put墙\n2026-12-03,SPY,1500000000,730,745,710\n", encoding="utf-8")
    assert sixa.option_snapshot(tmp_path, "SPY", date(2026, 12, 2)) == {}
    assert sixa.option_snapshot(tmp_path, "SPY", date(2026, 12, 4))["gex_usd_per_1pct"] == 1.5e9
    dates = pd.bdate_range("2025-01-01", "2026-04-15")
    prices = pd.DataFrame({"XLK": np.linspace(100, 160, len(dates)), "XLF": np.linspace(100, 120, len(dates))}, index=dates)
    snapshot = sector_rotation.latest(prices)
    assert snapshot["as_of"] == date(2026, 4, 15)
    assert [r["ticker"] for r in snapshot["rows"]] == ["XLK", "XLF"]
    assert sixa.clean({"x": np.nan, "y": np.inf}) == {"x": None, "y": None}


def test_partial_refresh_replaces_old_flow_without_touching_score():
    snapshot = {"instruments": {"SPY": {"formal_score": {"net_votes": 2}, "dimensions": {"MA": {"intraday": {"as_of": "old"}}}}}}
    sixa.attach_intraday(snapshot, {"status": "missing", "rows": {}})
    assert snapshot["instruments"]["SPY"]["formal_score"]["net_votes"] == 2
    assert snapshot["instruments"]["SPY"]["dimensions"]["MA"]["intraday"] is None


def test_live_composition_wires_technical_rotation_events_and_flow(tmp_path, monkeypatch):
    stamp = pd.Timestamp("2026-12-04 17:00", tz="America/New_York")
    sessions = pd.bdate_range("2024-01-01", "2026-12-04")
    close = pd.DataFrame({"NVDA": np.linspace(100, 150, len(sessions)),
                          "XLK": np.linspace(100, 175, len(sessions))}, index=sessions)
    tape = {"Open": close - 1, "High": close + 2, "Low": close - 2, "Close": close, "Volume": close * 1000}
    for module in (sixa_v2, sixa_report):
        monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(sixa_v2, "ARCHIVE", tmp_path)
    monkeypatch.setattr(signals, "DIR", tmp_path / "signals")
    monkeypatch.setattr(sixa_v2.news_features, "load", lambda: pd.DataFrame())
    monkeypatch.setattr(sixa_v2, "market_tape", lambda day, tickers: tape)
    monkeypatch.setattr(sixa_v2, "credit_context", lambda day: {"as_of": day, "spread_pct": 2.1})
    monkeypatch.setattr(sixa_report, "ea_block", lambda ticker, items, **kwargs: {"下次财报": "2027-01-20"})
    monkeypatch.setattr(sixa_v2.economic_calendar, "upcoming", lambda now: {})
    monkeypatch.delenv("FINNHUB_API_KEY", raising=False)
    monkeypatch.setattr(sixa_v2, "intraday_flow", lambda *a: {
        "status": "observation", "rows": {"NVDA": {"status": "observation", "large_bar_net_usd": 500}}})
    result = sixa_v2.make_snapshot(["NVDA"], stamp)
    row = result["instruments"]["NVDA"]
    assert row["price"] == 150 and row["price_as_of"] == stamp.date()
    assert row["dimensions"]["TA"]["metrics"]["SMA200"] < 150
    assert row["dimensions"]["EA"]["metrics"]["下次财报"] == "2027-01-20"
    assert row["dimensions"]["MA"]["intraday"]["large_bar_net_usd"] == 500
    assert result["market"]["sector_rotation"]["rows"][0]["ticker"] == "XLK"
    assert result["market"]["credit"]["spread_pct"] == 2.1
    assert row["formal_score"] is None
