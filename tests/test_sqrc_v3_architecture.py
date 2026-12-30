"""SQRC V3.0 Unified Core Architecture: Unit, Compatibility, and Data Consistency Tests.

Covers Requirements 1–8 from PR #164 / #165:
1. DataSnapshot & SnapshotBundle (reusing existing data center; content_hash independent of delivery timestamps)
2. AnalysisResult & all 10 professional analysis domains (unvalidated=observation/0 weight; uncalibrated probability=None)
3. SQMFacade as sole authoritative formal scoring entry (bit-for-bit parity with quant_lab.unified_model; frozen weights)
4. Master algorithms registry & legacy composite models deprecation + full file preservation
5. AQMRE & SEE research validation bridge (sealed-period guard, NW-t, Holm, champion vs challenger, SEE feedback)
6. Mandatory provenance (source, time, coverage, quality status) verified via `audit_provenance_completeness`
7. Backward compatibility (`to_sixa_compat_view`, legacy module imports, frozen `data/simons/weights.json`)
8. Deterministic data consistency on real repository snapshots (`TSLA`, `NVDA`, `SPCX`, `VST`, `SPY`, `QQQ`)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from apps.sqrc_quant_bot.data import RepositoryReader
from scripts.sixa_v2 import make_snapshot
from quant_lab.research_protocol import SEAL_START, SealedDataError
from quant_lab.unified_model import market_gate, panic_subsiding, unified_calls, vol_factor
from quant_lab.v3 import (
    ANALYSIS_RESULT_SCHEMA,
    DATA_SNAPSHOT_SCHEMA,
    DOMAIN_IDS,
    LEGACY_MODELS,
    MASTER_ALGORITHMS,
    SQM_RESULT_SCHEMA,
    TEN_DOMAINS,
    AnalysisResult,
    DataCenterAdapter,
    DataQuality,
    DataSnapshot,
    SQMFacade,
    SnapshotBundle,
    audit_provenance_completeness,
    build_legacy_comparison_record,
    compare_champion_vs_challenger,
    compute_content_hash,
    list_masters_by_domain,
    run_all_domains,
    to_sixa_compat_view,
    verify_legacy_preservation,
)

ROOT = Path(__file__).resolve().parents[1]


def test_data_snapshot_content_hash_excludes_delivery_timestamps():
    """Two agents reading the exact same market content at different times get identical snapshot_id & content_hash."""
    q1 = DataQuality(status="ok", coverage=1.0, missing_fields=(), reason="fresh", checked_at="2026-12-22T01:00:00Z")
    q2 = DataQuality(status="ok", coverage=1.0, missing_fields=(), reason="fresh", checked_at="2026-12-22T05:30:00Z")
    common = dict(
        instrument_id="US:EQUITY:TSLA", symbol="TSLA", asset_class="equity",
        dataset="kline", frequency="1d", session="regular_close",
        timezone="America/New_York", calendar_version="NYSE:pandas_market_calendars",
        as_of="2026-12-18", event_time="2026-12-18T21:00:00Z", available_at="2026-12-18T21:00:00Z",
        source="data/kline/TSLA.csv", provider="alpaca_repository_snapshot",
        feed="historical_eod_snapshot", license_scope="internal_readonly_derived",
        adjustment="split_adjusted_unknown_dividend", units="USD/shares",
        corporate_action_version="provider_adjusted", manifest_version="prices_manifest:test",
        payload={"close": 420.5, "volume": 50_000_000},
    )
    snap_a = DataSnapshot(generated_at="2026-12-22T01:00:00Z", quality=q1, **common)
    snap_b = DataSnapshot(generated_at="2026-12-22T05:30:00Z", quality=q2, **common)
    assert snap_a.schema_version == DATA_SNAPSHOT_SCHEMA
    assert snap_a.content_hash == snap_b.content_hash
    assert snap_a.snapshot_id == snap_b.snapshot_id

    # Changing actual market content MUST change content_hash & snapshot_id
    snap_c = DataSnapshot(generated_at="2026-12-22T05:30:00Z", quality=q2, **{**common, "payload": {"close": 421.0, "volume": 50_000_000}})
    assert snap_c.content_hash != snap_a.content_hash
    assert snap_c.snapshot_id != snap_a.snapshot_id

    ok, issues = audit_provenance_completeness(snap_a)
    assert ok and not issues


def test_analysis_result_enforces_ten_domains_zero_observation_weight_and_calibrated_probability():
    assert len(TEN_DOMAINS) == 10
    assert len(DOMAIN_IDS) == 10
    expected_zh = {
        "市场环境", "趋势识别", "底部识别", "顶部识别", "突破成长",
        "主力资金", "期权分析", "市场情绪", "智能估值", "风险控制",
    }
    assert {zh for _, zh in TEN_DOMAINS} == expected_zh

    base = dict(
        domain="trend", instrument_id="US:EQUITY:SPY", symbol="SPY",
        signal_time="2026-12-18", snapshot_ids=("snap:kline:SPY:2026-12-18:abc",),
        algorithm_id="test.algo", algorithm_version="1.0.0", parameters_hash="1234",
        status="observation", direction="bullish", score=72.0,
        probability=None, confidence=None, evidence=(),
        valid_until="2026-12-18", invalidation="close < SMA60",
        coverage=1.0, missing_fields=(), data_quality_status="ok",
        provenance={"sources": ["data/kline/SPY.csv"], "as_of": "2026-12-18", "coverage": 1.0, "quality_status": "ok"},
    )
    res = AnalysisResult(**base)
    assert res.schema_version == ANALYSIS_RESULT_SCHEMA
    assert res.domain_zh == "趋势识别"
    assert res.vote_weight == 0.0
    ok, issues = audit_provenance_completeness(res)
    assert ok and not issues

    # Observation result CANNOT carry non-zero vote_weight
    with pytest.raises(ValueError, match="vote_weight=0.0"):
        AnalysisResult(**{**base, "vote_weight": 0.25})

    # Uncalibrated score CANNOT be placed in probability
    with pytest.raises(ValueError, match="uncalibrated probability"):
        AnalysisResult(**{**base, "probability": 0.72, "probability_calibrated": False})

    # Unknown domain rejected
    with pytest.raises(ValueError, match="unknown V3 analysis domain"):
        AnalysisResult(**{**base, "domain": "made_up_domain"})


def test_ten_domains_handle_missing_data_honestly_without_zero_fill(tmp_path: Path):
    """When all datasets are missing, all 10 domains fail closed as unavailable with coverage=0 and vote_weight=0."""
    adapter = DataCenterAdapter(root=tmp_path)
    bundle = adapter.load_bundle("TSLA")
    assert all(snap.quality.status == "missing" for snap in bundle.snapshots.values())
    assert all(snap.quality.coverage == 0.0 for snap in bundle.snapshots.values())
    assert all(snap.quality.is_realtime is False for snap in bundle.snapshots.values())

    results = run_all_domains(bundle)
    assert set(results.keys()) == set(DOMAIN_IDS)
    for dom_id, res in results.items():
        assert res.status == "unavailable", dom_id
        assert res.direction == "unavailable", dom_id
        assert res.score is None and res.probability is None
        assert res.vote_weight == 0.0
        assert res.coverage == 0.0
        ok, issues = audit_provenance_completeness(res)
        assert ok, (dom_id, issues)


def test_bundle_replay_excludes_future_flow_and_latest_only_snapshots(tmp_path):
    """A newer data job must not lend tomorrow's inputs to the price replay."""
    data = tmp_path / "data"
    for sub in ("kline", "flow", "options_unusual"):
        (data / sub).mkdir(parents=True)
    (data / "kline/TSLA.csv").write_text(
        "日期,Open,High,Low,Close,Volume\n2026-12-28,10,11,9,10,100\n", encoding="utf-8")
    (data / "flow/TSLA.csv").write_text(
        "日期,大单净买,主动净流入\n2026-12-28,7,8\n2026-12-29,-999,-999\n", encoding="utf-8")
    (data / "options_unusual/2026-12-29.csv").write_text(
        "代码,方向,成交额(百万$)\nTSLA,看空,999\n", encoding="utf-8")
    adapter = DataCenterAdapter(root=tmp_path)
    bundle = adapter.load_bundle("TSLA")
    flow = bundle.get("flow")
    assert flow.as_of == "2026-12-28"
    assert flow.payload["values"]["大单净买"] == 7
    assert len(bundle.raw_frames["flow"]) == 1
    assert bundle.raw_frames["flow"]["大单净买"].tolist() == [7]
    options = bundle.get("options_unusual")
    assert options.as_of is None and options.payload == {}
    assert options.quality.status == "missing" and options.quality.coverage == 0
    assert bundle.raw_frames["options_unusual"] is None
    assert bundle.snapshot_ids == adapter.load_bundle("TSLA").snapshot_ids
    assert run_all_domains(bundle)["options"].status == "unavailable"
    # No older rows: fail closed rather than invent a flow snapshot.
    (data / "flow/TSLA.csv").write_text(
        "日期,大单净买,主动净流入\n2026-12-29,-999,-999\n", encoding="utf-8")
    missing = adapter.load_bundle("TSLA")
    assert missing.get("flow").as_of is None
    assert missing.get("flow").quality.status == "missing"
    assert missing.raw_frames["flow"] is None
    assert run_all_domains(missing)["capital_flow"].status == "unavailable"


def test_sqm_facade_exact_parity_with_unified_model_and_frozen_weights(tmp_path: Path):
    """Compatibility test: SQMFacade.evaluate produces bit-for-bit identical output to unified_calls and keeps weights frozen."""
    weights_file = ROOT / "data" / "simons" / "weights.json"
    assert json.loads(weights_file.read_text(encoding="utf-8")) == {"价值因子": 1.0}

    # Build a deterministic market context + synthetic bundles
    dates = pd.bdate_range("2026-10-01", periods=30)
    vf = pd.DataFrame({"VIX": [18.0] * len(dates), "VIX3M": [21.0] * len(dates)}, index=dates)
    fc = pd.DataFrame({"预测波动20": [0.16] * len(dates), "基准波动20": [0.16] * len(dates)}, index=dates)
    mkt_snap = DataSnapshot(
        instrument_id="US:MARKET:SPY", symbol="SPY", asset_class="market_index",
        dataset="market_context", frequency="1d", session="regular_close",
        timezone="America/New_York", calendar_version="NYSE:pandas_market_calendars",
        as_of=dates[-1].date().isoformat(), event_time=f"{dates[-1].date().isoformat()}T21:00:00Z",
        available_at=f"{dates[-1].date().isoformat()}T21:00:00Z", generated_at="2026-12-22T00:00:00Z",
        source="data/macro/vol_family.csv+data/forecast/spy_oos.csv+data/w3data/latest.json",
        provider="sqrc_repository_macro_center", feed="historical_eod_snapshot",
        license_scope="internal_readonly_derived", adjustment="not_applicable",
        units="mixed", corporate_action_version="not_applicable", manifest_version="test",
        quality=DataQuality(status="ok", coverage=1.0),
        payload={"above_200d": 0.65, "breadth_flush": False},
    )
    bundles = [
        SnapshotBundle(
            instrument_id=f"US:EQUITY:{sym}", symbol=sym,
            snapshots={"market_context": mkt_snap},
            raw_frames={"market_context": {"vol_family": vf, "spy_forecast": fc}},
        )
        for sym in ("AAPL", "TSLA", "MU")
    ]
    board = pd.DataFrame({
        "代码": ["AAPL", "TSLA", "MU"],
        "顶部结论": ["", "🔴 离场", ""],
        "止损%": [-0.05, -0.08, -0.06],
        "price_as_of": [mkt_snap.as_of, mkt_snap.as_of, mkt_snap.as_of],
    })
    picks = {"AAPL", "TSLA"}
    oneil = {"状态": "确认上升", "派发日": 2}

    # Direct legacy unified_model call
    expected_gate = market_gate(
        0.65, False,
        panic_subsiding(vf, asof=mkt_snap.as_of),
        vol_factor(fc, asof=mkt_snap.as_of),
        oneil=oneil,
    )
    expected_df = unified_calls(board, picks, expected_gate)

    # V3 SQMFacade call
    facade = SQMFacade(root=ROOT)
    sqm_res = facade.evaluate(
        bundles, value_picks=picks, board_overrides=board, oneil=oneil, as_of=mkt_snap.as_of, run_domains=True,
    )
    assert sqm_res.schema_version == SQM_RESULT_SCHEMA
    assert sqm_res.model_id == "SQM"
    assert sqm_res.frozen_weights == {"价值因子": 1.0}
    assert sqm_res.provenance["date_gate_enforced"] is True
    assert sqm_res.provenance["date_gate_excluded_symbols"] == []
    assert sqm_res.gate["状态"] == expected_gate["状态"]
    assert sqm_res.gate["仓位上限"] == expected_gate["仓位上限"]

    actual_by_sym = {d["代码"]: d for d in sqm_res.official_decisions}
    for _, row in expected_df.iterrows():
        sym = row["代码"]
        assert actual_by_sym[sym]["选股分"] == pytest.approx(float(row["选股分"]))
        assert actual_by_sym[sym]["统一结论"] == row["统一结论"]
        assert actual_by_sym[sym]["统一仓位"] == pytest.approx(float(row["统一仓位"]))

    # All 10 observation domains remain 0 weight and isolated
    for sym in ("AAPL", "TSLA", "MU"):
        assert set(sqm_res.observations[sym].keys()) == set(DOMAIN_IDS)
        assert all(d["vote_weight"] == 0.0 for d in sqm_res.observations[sym].values())

    # Backward-compatible docs/sixa.json view
    compat = to_sixa_compat_view(sqm_res)
    assert compat["schema_version"] == "sixa.compat.v2_from_v3"
    assert "formal_model_registry" in compat and "价值因子" in compat["formal_model_registry"]
    assert compat["market"]["gate_state"] == expected_gate["状态"]
    assert set(compat["instruments"].keys()) == {"AAPL", "TSLA", "MU"}

    ok, issues = audit_provenance_completeness(sqm_res)
    assert ok and not issues


def test_sqm_facade_delegates_strictly_to_pr167_sqm_evaluate(monkeypatch):
    """Requirement 6: When PR #167 SQM.evaluate is present, V3 SQMFacade calls SQM.evaluate directly (no 2nd scoring path)."""
    import quant_lab.unified_model as unified_model

    captured: dict[str, object] = {}

    class _FakePR167SQM:
        @staticmethod
        def evaluate(board: pd.DataFrame, picks: set, gate: dict, *, as_of=None) -> pd.DataFrame:
            captured["columns"] = list(board.columns)
            captured["picks"] = set(picks)
            captured["as_of"] = as_of
            captured["gate_state"] = gate.get("状态")
            return pd.DataFrame({
                "代码": ["AAPL"],
                "选股分": [100.0],
                "统一结论": ["✅ 买"],
                "统一仓位": [0.10],
                "price_as_of": ["2026-12-18"],
            })

    monkeypatch.setattr(unified_model, "SQM", _FakePR167SQM, raising=False)

    dates = pd.bdate_range("2026-10-01", periods=30)
    vf = pd.DataFrame({"VIX": [18.0] * len(dates), "VIX3M": [21.0] * len(dates)}, index=dates)
    fc = pd.DataFrame({"预测波动20": [0.16] * len(dates), "基准波动20": [0.16] * len(dates)}, index=dates)
    mkt_snap = DataSnapshot(
        instrument_id="US:MARKET:SPY", symbol="SPY", asset_class="market_index",
        dataset="market_context", frequency="1d", session="regular_close",
        timezone="America/New_York", calendar_version="NYSE:pandas_market_calendars",
        as_of="2026-12-18", event_time="2026-12-18T21:00:00Z", available_at="2026-12-18T21:00:00Z",
        generated_at="2026-12-22T00:00:00Z", source="test", provider="test",
        feed="historical_eod_snapshot", license_scope="internal_readonly_derived",
        adjustment="not_applicable", units="mixed", corporate_action_version="not_applicable",
        manifest_version="test", quality=DataQuality(status="ok", coverage=1.0),
        payload={"above_200d": 0.65, "breadth_flush": False},
    )
    k_snap = DataSnapshot(
        instrument_id="US:EQUITY:AAPL", symbol="AAPL", asset_class="equity",
        dataset="kline", frequency="1d", session="regular_close",
        timezone="America/New_York", calendar_version="NYSE:pandas_market_calendars",
        as_of="2026-12-18", event_time="2026-12-18T21:00:00Z", available_at="2026-12-18T21:00:00Z",
        generated_at="2026-12-22T00:00:00Z", source="data/kline/AAPL.csv", provider="test",
        feed="historical_eod_snapshot", license_scope="internal_readonly_derived",
        adjustment="split_adjusted_unknown_dividend", units="USD/shares",
        corporate_action_version="provider_adjusted", manifest_version="test",
        quality=DataQuality(status="ok", coverage=1.0), payload={"close": 230.0},
    )
    bundle = SnapshotBundle(
        instrument_id="US:EQUITY:AAPL", symbol="AAPL",
        snapshots={"market_context": mkt_snap, "kline": k_snap},
        raw_frames={"market_context": {"vol_family": vf, "spy_forecast": fc}},
    )

    res = SQMFacade(root=ROOT).evaluate([bundle], value_picks={"AAPL"}, as_of="2026-12-18", run_domains=False)
    assert res.provenance["sqm_entrypoint"] == "quant_lab.unified_model.SQM.evaluate"
    assert captured["as_of"] == "2026-12-18"
    assert "price_as_of" in captured["columns"]
    assert captured["picks"] == {"AAPL"}
    assert res.official_decisions[0]["选股分"] == 100.0
    assert res.official_decisions[0]["price_as_of"] == "2026-12-18"


def test_sqm_date_gate_forbids_missing_or_stale_dates_from_bypassing():
    """Fail-closed date gate: missing as_of, missing price_as_of column, or missing/stale row dates NEVER bypass."""
    dates = pd.bdate_range("2026-10-01", periods=30)
    vf = pd.DataFrame({"VIX": [18.0] * len(dates), "VIX3M": [21.0] * len(dates)}, index=dates)
    fc = pd.DataFrame({"预测波动20": [0.16] * len(dates), "基准波动20": [0.16] * len(dates)}, index=dates)
    mkt_snap = DataSnapshot(
        instrument_id="US:MARKET:SPY", symbol="SPY", asset_class="market_index",
        dataset="market_context", frequency="1d", session="regular_close",
        timezone="America/New_York", calendar_version="NYSE:pandas_market_calendars",
        as_of="2026-12-18", event_time="2026-12-18T21:00:00Z", available_at="2026-12-18T21:00:00Z",
        generated_at="2026-12-22T00:00:00Z", source="test", provider="test",
        feed="historical_eod_snapshot", license_scope="internal_readonly_derived",
        adjustment="not_applicable", units="mixed", corporate_action_version="not_applicable",
        manifest_version="test", quality=DataQuality(status="ok", coverage=1.0),
        payload={"above_200d": 0.65, "breadth_flush": False},
    )
    bundle_fresh = SnapshotBundle(
        instrument_id="US:EQUITY:AAPL", symbol="AAPL",
        snapshots={
            "market_context": mkt_snap,
            "kline": DataSnapshot(
                instrument_id="US:EQUITY:AAPL", symbol="AAPL", asset_class="equity",
                dataset="kline", frequency="1d", session="regular_close",
                timezone="America/New_York", calendar_version="NYSE:pandas_market_calendars",
                as_of="2026-12-18", event_time="2026-12-18T21:00:00Z", available_at="2026-12-18T21:00:00Z",
                generated_at="2026-12-22T00:00:00Z", source="test", provider="test",
                feed="historical_eod_snapshot", license_scope="internal_readonly_derived",
                adjustment="split_adjusted_unknown_dividend", units="USD/shares",
                corporate_action_version="provider_adjusted", manifest_version="test",
                quality=DataQuality(status="ok", coverage=1.0), payload={"close": 230.0},
            ),
        },
        raw_frames={"market_context": {"vol_family": vf, "spy_forecast": fc}},
    )
    bundle_missing_date = SnapshotBundle(
        instrument_id="US:EQUITY:TSLA", symbol="TSLA",
        snapshots={"market_context": mkt_snap},
        raw_frames={"market_context": {"vol_family": vf, "spy_forecast": fc}},
    )
    facade = SQMFacade(root=ROOT)

    # 1) Missing price_as_of column on board_overrides MUST raise ValueError (never bypass!)
    bad_board = pd.DataFrame({"代码": ["AAPL"], "顶部结论": [""], "止损%": [-0.08]})
    with pytest.raises(ValueError, match="price_as_of"):
        facade.evaluate([bundle_fresh], value_picks={"AAPL"}, board_overrides=bad_board, as_of="2026-12-18", run_domains=False)

    # 2) Missing as_of across both arg and snapshots MUST raise ValueError (never bypass!)
    no_date_bundle = SnapshotBundle(instrument_id="US:EQUITY:NVDA", symbol="NVDA", snapshots={}, raw_frames={})
    with pytest.raises(ValueError, match="as_of"):
        facade.evaluate([no_date_bundle], value_picks={"NVDA"}, run_domains=False)

    # 3) Bundle missing kline.as_of MUST be excluded by date gate (only fresh AAPL passes!)
    res = facade.evaluate([bundle_fresh, bundle_missing_date], value_picks={"AAPL", "TSLA"}, as_of="2026-12-18", run_domains=False)
    assert [d["代码"] for d in res.official_decisions] == ["AAPL"]
    assert res.provenance["date_gate_enforced"] is True
    assert res.provenance["date_gate_excluded_symbols"] == ["TSLA"]

    # 4) Stale/missing price_as_of rows on board_overrides are strictly excluded (never enter official_decisions)
    mixed_board = pd.DataFrame({
        "代码": ["AAPL", "TSLA", "MU"],
        "顶部结论": ["", "", ""],
        "止损%": [-0.08, -0.08, -0.08],
        "price_as_of": ["2026-12-18", "2026-12-10", None],
    })
    res2 = facade.evaluate([bundle_fresh], value_picks={"AAPL", "TSLA", "MU"}, board_overrides=mixed_board, as_of="2026-12-18", run_domains=False)
    assert [d["代码"] for d in res2.official_decisions] == ["AAPL"]
    assert set(res2.provenance["date_gate_excluded_symbols"]) == {"TSLA", "MU"}


def test_masters_integration_and_legacy_models_retirement_and_preservation():
    """Requirement 4 & 7: Master algorithms mapped to V3 domains; legacy models preserved & retired from formal scoring."""
    assert len(MASTER_ALGORITHMS) >= 8
    assert len(list_masters_by_domain("trend")) >= 2
    assert len(list_masters_by_domain("valuation")) >= 2

    # All legacy composite models have formal_authority=False and vote_weight=0.0
    ids = {m.model_id for m in LEGACY_MODELS}
    assert {"legacy.dadao_zhijian", "legacy.six_a", "legacy.pro_model", "legacy.lucky_model"} <= ids
    for entry in LEGACY_MODELS:
        assert entry.formal_authority is False
        assert entry.vote_weight == 0.0
        assert entry.can_write_weights is False
        assert entry.rollback_retained is True

    # Historical code files on disk are NOT deleted
    preserved = verify_legacy_preservation(ROOT)
    assert preserved["all_preserved"] is True

    # Legacy modules remain importable for historical reproducibility
    import quant_lab.four_masters
    import quant_lab.master_screens
    import quant_lab.pro_model
    import quant_lab.six_a
    import quant_lab.sixa
    assert hasattr(quant_lab.six_a, "build") and hasattr(quant_lab.sixa, "formal_votes")
    assert hasattr(quant_lab.four_masters, "master_votes") and hasattr(quant_lab.master_screens, "scores")

    cmp_rec = build_legacy_comparison_record(
        legacy_model_id="legacy.six_a", symbol="SPY", as_of="2026-12-18",
        legacy_signal={"score": 68}, sqm_decision={"选股分": 0.0, "统一结论": "— 观察", "统一仓位": 0.0},
    )
    assert cmp_rec["formal_authority"] is False and cmp_rec["vote_weight"] == 0.0


def test_aqmre_see_research_bridge_enforces_sealed_period_and_compares_models():
    """Requirement 5: AQMRE sealed-period guard + NW-t/Holm champion-vs-challenger + SEE feedback."""
    # 1) Touching sealed period (>= SEAL_START) without final_review raises SealedDataError
    sealed_dates = pd.bdate_range(SEAL_START, periods=40)
    s1 = pd.Series(0.001, index=sealed_dates)
    with pytest.raises(SealedDataError):
        compare_champion_vs_challenger(family="v3_test", champion_returns=s1, challenger_returns=s1)

    # 2) Valid pre-seal research window runs NW-t, Holm, DSR, and generates SEE feedback
    pre_dates = pd.bdate_range("2024-01-02", periods=120)
    rng = np.random.default_rng(42)
    champ = pd.Series(rng.normal(0.0005, 0.01, len(pre_dates)), index=pre_dates)
    chall = champ + pd.Series(rng.normal(0.0040, 0.004, len(pre_dates)), index=pre_dates)
    report = compare_champion_vs_challenger(
        family="v3_ewt_vs_sqm",
        champion_returns=champ,
        challenger_returns=chall,
        champion_id="SQM_Champion",
        challenger_id="EWT_V2_Challenger",
        domain="trend",
        n_trials=3,
    )
    assert report.champion.n_obs == 120 and report.challenger.n_obs == 120
    assert report.spread_mean is not None and report.spread_mean > 0
    assert report.spread_nw_t is not None and report.spread_nw_t > 2.5
    assert report.spread_p_holm is not None and report.spread_p_holm >= report.spread_p_raw
    assert report.promotion_eligible is True
    assert len(report.see_feedback) == 1
    assert report.see_feedback[0].can_auto_upgrade_weights is False

    # 3) Insufficient sample triggers DME feedback and blocks promotion
    short_dates = pd.bdate_range("2024-06-03", periods=10)
    short_report = compare_champion_vs_challenger(
        family="v3_short",
        champion_returns=pd.Series(0.001, index=short_dates),
        challenger_returns=pd.Series(0.002, index=short_dates),
    )
    assert short_report.promotion_eligible is False
    assert short_report.see_feedback[0].target_engine == "DME"


@pytest.mark.parametrize("ticker", ["TSLA", "NVDA", "SPCX", "VST", "SPY", "QQQ"])
def test_real_repo_data_consistency_and_deterministic_replay(ticker: str):
    """Data consistency test: DataCenterAdapter matches RepositoryReader and replays deterministically across all 10 domains."""
    kline_file = ROOT / "data" / "kline" / f"{ticker}.csv"
    if not kline_file.is_file():
        pytest.skip(f"real historical file unavailable in checkout: {ticker}")

    reader = RepositoryReader(ROOT)
    direct = reader.history(ticker)
    adapter = DataCenterAdapter(root=ROOT)

    bundle_1 = adapter.load_bundle(ticker)
    bundle_2 = adapter.load_bundle(ticker)

    # Exact deterministic snapshot_id & content_hash across independent loads
    assert bundle_1.snapshot_ids == bundle_2.snapshot_ids
    for ds_name in bundle_1.snapshots:
        assert bundle_1.snapshots[ds_name].content_hash == bundle_2.snapshots[ds_name].content_hash
        ok, issues = audit_provenance_completeness(bundle_1.snapshots[ds_name])
        assert ok, (ticker, ds_name, issues)

    # Exact consistency between V3 DataCenterAdapter and existing RepositoryReader
    k_snap = bundle_1.get("kline")
    assert k_snap is not None
    assert k_snap.as_of == direct.as_of
    assert k_snap.source == direct.source
    if direct.frame is not None and not direct.frame.empty:
        assert k_snap.payload["close"] == pytest.approx(float(direct.frame["Close"].iloc[-1]))

    # Deterministic 10-domain replay plus per-domain look-ahead guard
    res_1 = run_all_domains(bundle_1)
    res_2 = run_all_domains(bundle_2)
    assert set(res_1.keys()) == set(DOMAIN_IDS)
    target_date = k_snap.as_of[:10]
    for snap_name, snap in bundle_1.snapshots.items():
        if snap.as_of:
            assert snap.as_of[:10] <= target_date, (ticker, snap_name, snap.as_of, target_date)
    for dom_id in DOMAIN_IDS:
        r1, r2 = res_1[dom_id], res_2[dom_id]
        assert r1.direction == r2.direction
        assert r1.score == r2.score
        assert r1.snapshot_ids == r2.snapshot_ids
        assert r1.vote_weight == 0.0
        assert r1.probability is None
        if r1.signal_time:
            assert r1.signal_time[:10] <= target_date, (ticker, dom_id, r1.signal_time, target_date)
        for item in r1.evidence:
            if item.as_of:
                assert item.as_of[:10] <= target_date, (ticker, dom_id, item.name, item.as_of, target_date)
        ok, issues = audit_provenance_completeness(r1)
        assert ok, (ticker, dom_id, issues)

    # Real repository bundle -> ten domains -> sole formal SQM entry -> compatibility view.
    sqm = SQMFacade(root=ROOT).evaluate(bundle_1, as_of=target_date)
    assert sqm.provenance["sqm_entrypoint"] == "quant_lab.unified_model.SQM.evaluate"
    assert len(sqm.official_decisions) == 1
    official = sqm.official_decisions[0]
    assert official["代码"].upper() == ticker
    assert official["price_as_of"][:10] == target_date
    assert set(sqm.observations[ticker]) == set(DOMAIN_IDS)
    assert all(result["vote_weight"] == 0.0 for result in sqm.observations[ticker].values())
    compat = to_sixa_compat_view(sqm)
    assert compat["instruments"][ticker]["formal_call"] == official["统一结论"]
    assert compat["instruments"][ticker]["formal_position"] == official["统一仓位"]
    assert set(compat["instruments"][ticker]["observation_domains"]) == set(DOMAIN_IDS)

    # Exercise the production sixa snapshot producer using repository data, then compare its exact domain bundle.
    published = make_snapshot([ticker], pd.Timestamp(f"{target_date}T22:00:00Z"), live=False)
    published_analysis = published["instruments"][ticker]["analysis"]
    assert published_analysis["status"] == "current"
    assert published_analysis["as_of"] == target_date
    assert set(published_analysis["domains"]) == set(DOMAIN_IDS)
    assert all(result["vote_weight"] == 0.0 for result in published_analysis["domains"].values())
    assert all(
        item["direction"] == sqm.observations[ticker][domain]["direction"]
        and item["score"] == sqm.observations[ticker][domain]["score"]
        for domain, item in published_analysis["domains"].items()
    )
