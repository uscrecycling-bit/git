"""SQRC V3.1 治理：SSD 每日质检 + 独立验证与晋级门禁 测试。

全部使用合成数据或临时目录，不读取、不修改仓库正式数据，不跑历史回测。
"""
from __future__ import annotations

import importlib.util
import json
import math
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant_lab import promotion_gate as pg  # noqa: E402
from quant_lab.promotion_gate import (  # noqa: E402
    PRODUCTION_WEIGHT,
    PromotionRedlines,
    apply_smc_gate,
    check_see_demotion,
    deflated_sharpe_ratio,
    evaluate_promotion_gate,
    max_drawdown,
)

_spec = importlib.util.spec_from_file_location("ssd_data_audit", ROOT / "scripts" / "ssd_data_audit.py")
ssd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ssd)


# ---------------------------------------------------------------------------
# SSD 质检
# ---------------------------------------------------------------------------
OF_HEADER = ("session_date,ticker,call_volume,put_volume,pc_volume,call_premium,put_premium,pc_premium,"
             "big_trades,big_premium,big_call_premium,big_put_premium,ultra_trades,multileg_premium,"
             "multileg_share,single_call_premium,single_put_premium\n")
DP_HEADER = ("session_date,ticker,source,scope,off_trades,off_volume,off_notional,estimated_buy_notional,"
             "estimated_sell_notional,unknown_notional,inside_spread_notional,invalid_quote_notional,"
             "classified_notional_fraction,net_aggressor_estimate,block_buy_notional,block_sell_notional,"
             "quote_age_median_ms,quote_age_p95_ms,max_quote_age_s,complete,quality_status,available_at,"
             "quotes_n,runtime_s\n")
def _trading_dates(end: str, n: int) -> list[str]:
    """生成以 end 结尾的 n 个工作日（测试区间内无休市日）。"""
    import datetime as _dt
    d, out = _dt.date.fromisoformat(end), []
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d -= _dt.timedelta(days=1)
    return sorted(out)


DATES = _trading_dates("2026-12-24", 35)


def _write_repo(root: Path, *, sixa_stale: bool = False) -> Path:
    (root / "data" / "option_flow").mkdir(parents=True)
    (root / "data" / "darkpool").mkdir(parents=True)
    (root / "data" / "kline").mkdir(parents=True)
    (root / "docs").mkdir(parents=True)
    of = OF_HEADER + "".join(
        f"{d},SPY,1000,900,0.9,50000,45000,0.9,3,1000,600,400,1,200,0.2,300,100\n" for d in DATES)
    (root / "data" / "option_flow" / "SPY.csv").write_text(of, encoding="utf-8")
    dp = DP_HEADER + "".join(
        f"{d},{t},alpaca,TRF,100,2000.0,50000.0,20000.0,18000.0,12000.0,11000.0,1000.0,0.7,-2000.0,"
        f"100.0,100.0,10,20,1.0,True,ok,{d} 16:16:00-05:00,100,1.0\n"
        for d in DATES for t in ("AMD", "NVDA", "TSLA"))
    (root / "data" / "darkpool" / "direction_daily.csv").write_text(dp, encoding="utf-8")
    for t in ("SPY", "AAPL"):
        kl = "日期,Open,High,Low,Close,Volume\n" + "".join(
            f"{d},100.0,102.0,99.0,101.0,1000000.0\n" for d in DATES)
        (root / "data" / "kline" / f"{t}.csv").write_text(kl, encoding="utf-8")
    rb = "代码,price_as_of,收盘,正式状态\n" + "".join(f"T{i},2026-12-24,{10 + i}.5,current\n" for i in range(5))
    (root / "data" / "resonance_board.csv").write_text(rb, encoding="utf-8")
    status = "stale" if sixa_stale else "current"
    sixa = {
        "schema_version": "2.0",
        "generated_at": "2026-12-24T22:00:00-05:00",
        "last_allowed_close": "2026-12-24",
        "instruments": {t: {"sqm": {"status": status, "as_of": "2026-12-23" if sixa_stale else "2026-12-24"}}
                        for t in ("SPY", "QQQ", "AAPL")},
    }
    (root / "docs" / "sixa.json").write_text(json.dumps(sixa, ensure_ascii=False), encoding="utf-8")
    return root


def _check(report, dataset, name):
    return next(c for c in report["checks"] if c["dataset"] == dataset and c["check"] == name)


def test_ssd_healthy_repo_passes(tmp_path):
    root = _write_repo(tmp_path)
    rep = ssd.run_audit(root)
    assert rep["overall"] == "PASS", [c for c in rep["checks"] if c["status"] != "PASS"]
    assert rep["counts"]["FAIL"] == 0 and rep["counts"]["WARN"] == 0
    assert rep["production_weight"] == 0.0
    assert ssd.main(["--repo-root", str(root), "--json-out", str(tmp_path / "out.json"), "--quiet"]) == 0
    saved = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert saved["overall"] == "PASS"


def test_ssd_utf16_and_nul_corruption_caught(tmp_path):
    root = _write_repo(tmp_path)
    p = root / "data" / "option_flow" / "SPY.csv"
    p.write_bytes(p.read_text(encoding="utf-8").encode("utf-16"))
    rep = ssd.run_audit(root)
    assert _check(rep, "option_flow", "encoding")["status"] == "FAIL"
    assert rep["overall"] == "FAIL"
    assert ssd.main(["--repo-root", str(root), "--quiet"]) == 1

    root2 = _write_repo(tmp_path / "nul")
    k = root2 / "data" / "kline" / "AAPL.csv"
    k.write_bytes(k.read_bytes() + b"\x00")
    rep2 = ssd.run_audit(root2)
    assert _check(rep2, "kline", "encoding")["status"] == "FAIL"


def test_ssd_negative_price_caught(tmp_path):
    root = _write_repo(tmp_path)
    k = root / "data" / "kline" / "SPY.csv"
    k.write_text(k.read_text(encoding="utf-8").replace("2026-12-22,100.0,102.0,99.0,101.0",
                                                        "2026-12-22,100.0,102.0,99.0,-101.0"), encoding="utf-8")
    rep = ssd.run_audit(root)
    chk = _check(rep, "kline", "values")
    assert chk["status"] == "FAIL"
    assert any("Close" in m for m in chk["messages"])

    root2 = _write_repo(tmp_path / "zero")
    k2 = root2 / "data" / "kline" / "SPY.csv"
    k2.write_text(k2.read_text(encoding="utf-8").replace("2026-12-23,100.0,102.0,99.0,101.0",
                                                         "2026-12-23,100.0,102.0,99.0,0"), encoding="utf-8")
    assert _check(ssd.run_audit(root2), "kline", "values")["status"] == "FAIL"


def test_ssd_negative_notional_caught(tmp_path):
    root = _write_repo(tmp_path)
    p = root / "data" / "darkpool" / "direction_daily.csv"
    p.write_text(p.read_text(encoding="utf-8").replace(",100,2000.0,50000.0,", ",100,2000.0,-50000.0,", 1),
                 encoding="utf-8")
    assert _check(ssd.run_audit(root), "darkpool_direction", "values")["status"] == "FAIL"


def test_ssd_missing_column_caught(tmp_path):
    root = _write_repo(tmp_path)
    p = root / "data" / "option_flow" / "SPY.csv"
    lines = p.read_text(encoding="utf-8").splitlines()
    header = lines[0].split(",")
    i = header.index("put_premium")
    out = [",".join(h for j, h in enumerate(line.split(",")) if j != i) for line in lines]
    p.write_text("\n".join(out) + "\n", encoding="utf-8")
    rep = ssd.run_audit(root)
    chk = _check(rep, "option_flow", "schema")
    assert chk["status"] == "FAIL"
    assert any("put_premium" in m for m in chk["messages"])


def test_ssd_non_monotonic_dates_caught(tmp_path):
    root = _write_repo(tmp_path)
    k = root / "data" / "kline" / "AAPL.csv"
    lines = k.read_text(encoding="utf-8").splitlines()
    lines[3], lines[4] = lines[4], lines[3]
    k.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert _check(ssd.run_audit(root), "kline", "values")["status"] == "FAIL"


def test_ssd_stale_sixa_caught(tmp_path):
    root = _write_repo(tmp_path, sixa_stale=True)
    rep = ssd.run_audit(root)
    chk = _check(rep, "sixa_json", "freshness")
    assert chk["status"] == "WARN"
    assert rep["datasets"]["sixa_json"]["stale_total"] == 3
    assert rep["datasets"]["sixa_json"]["sqm_stale_instruments"] == 3
    assert rep["overall"] == "WARN"
    assert ssd.main(["--repo-root", str(root), "--quiet"]) == 0
    assert ssd.main(["--repo-root", str(root), "--quiet", "--strict"]) == 1


def test_ssd_missing_dataset_fails(tmp_path):
    root = _write_repo(tmp_path)
    (root / "data" / "darkpool" / "direction_daily.csv").unlink()
    rep = ssd.run_audit(root)
    assert _check(rep, "darkpool_direction", "schema")["status"] == "FAIL"


# ---------------------------------------------------------------------------
# 晋级门禁
# ---------------------------------------------------------------------------
def _series(seed=7, n=250):
    rng = random.Random(seed)
    spy = [rng.gauss(0.0004, 0.010) for _ in range(n)]
    strong = [0.0009 + 0.3 * s + rng.gauss(0, 0.004) for s in spy]
    prod = [rng.gauss(0.0003, 0.008) for _ in range(n)]
    return spy, strong, prod


def test_production_weight_constant_is_zero():
    assert PRODUCTION_WEIGHT == 0.0
    assert pg.PRODUCTION_WEIGHT == 0.0


def test_redlines_match_document_constants():
    r = PromotionRedlines()
    assert r.min_oos_days == 60
    assert r.min_trades == 30
    assert r.max_dd_ratio_vs_spy == 0.50
    assert r.hard_dd_cap_when_spy_tiny == 0.15
    assert r.min_sharpe == 1.0
    assert r.min_dsr == 0.95
    assert r.max_abs_corr_with_production == 0.65
    assert r.see_dd_breach_vs_oos == 1.2
    assert r.see_dd_breach_vs_spy == 0.6


def test_strong_low_dd_uncorrelated_strategy_passes_with_zero_weight():
    spy, strong, prod = _series()
    v = evaluate_promotion_gate(strong, spy, prod, trade_count=45, n_trials=1,
                                no_lookahead=True, costs_included=True, candidate_id="strong")
    assert v.status == "PASS", v.skb_record["failure_reasons"]
    assert v.production_weight == 0.0
    assert v.failed_rules == []
    assert v.human_approval_required is True
    assert v.production_upgrade_allowed is False
    assert v.skb_record["production_weight"] == 0.0
    assert v.metrics["candidate_max_drawdown"] <= 0.5 * v.metrics["spy_max_drawdown"]


def test_high_drawdown_fails():
    spy, strong, prod = _series()
    bad = list(strong)
    # 制造一段深回撤
    for i in range(100, 110):
        bad[i] = -0.025
    for i in range(110, 130):
        bad[i] = 0.012
    v = evaluate_promotion_gate(bad, spy, prod, trade_count=45, no_lookahead=True, costs_included=True)
    assert v.metrics["candidate_max_drawdown"] > 0.5 * v.metrics["spy_max_drawdown"]
    assert "max_drawdown" in v.failed_rules
    assert v.status == "REJECT"


def test_high_correlation_fails():
    spy, strong, prod = _series()
    corr_prod = [0.95 * c + 0.05 * p for c, p in zip(strong, prod)]
    v = evaluate_promotion_gate(strong, spy, corr_prod, trade_count=45, no_lookahead=True, costs_included=True)
    assert abs(v.metrics["correlation_with_production"]) > 0.65
    assert "correlation_with_production" in v.failed_rules
    assert v.status == "REJECT"


def test_missing_production_stream_fails_correlation_rule():
    spy, strong, _ = _series()
    v = evaluate_promotion_gate(strong, spy, None, trade_count=45, no_lookahead=True, costs_included=True)
    assert "correlation_with_production" in v.failed_rules


def test_insufficient_oos_days_fails():
    spy, strong, prod = _series(n=250)
    v = evaluate_promotion_gate(strong[:50], spy[:50], prod[:50], trade_count=45,
                                no_lookahead=True, costs_included=True)
    assert "min_oos_days" in v.failed_rules
    assert v.status == "REJECT"
    v2 = evaluate_promotion_gate(strong, spy, prod, trade_count=45, oos_days=59,
                                 no_lookahead=True, costs_included=True)
    assert "min_oos_days" in v2.failed_rules


def test_insufficient_trades_fails():
    spy, strong, prod = _series()
    v = evaluate_promotion_gate(strong, spy, prod, trade_count=12, no_lookahead=True, costs_included=True)
    assert "min_trades" in v.failed_rules


def test_multiple_testing_penalty_rejects_inflated_sharpe():
    rng = random.Random(3)
    n = 250
    spy = [rng.gauss(0.0004, 0.010) for _ in range(n)]
    prod = [rng.gauss(0.0003, 0.008) for _ in range(n)]
    # 年化 Sharpe 约 1.3：单次试验 DSR 可通过，大量试验后应被惩罚
    cand = [0.0009 + rng.gauss(0, 0.006) for _ in range(n)]
    one = evaluate_promotion_gate(cand, spy, prod, trade_count=45, n_trials=1,
                                  no_lookahead=True, costs_included=True)
    many = evaluate_promotion_gate(cand, spy, prod, trade_count=45, n_trials=5000,
                                   no_lookahead=True, costs_included=True)
    assert one.metrics["candidate_sharpe"] >= 1.0
    assert one.metrics["deflated_sharpe_ratio"] > many.metrics["deflated_sharpe_ratio"]
    assert "deflated_sharpe" not in one.failed_rules, one.metrics
    assert "deflated_sharpe" in many.failed_rules, many.metrics
    assert many.status == "REJECT"
    assert deflated_sharpe_ratio(cand, 1) >= deflated_sharpe_ratio(cand, 100)


def test_lookahead_or_missing_costs_rejects():
    spy, strong, prod = _series()
    v = evaluate_promotion_gate(strong, spy, prod, trade_count=45, no_lookahead=False, costs_included=True)
    assert v.status == "REJECT" and "no_lookahead" in v.failed_rules
    v = evaluate_promotion_gate(strong, spy, prod, trade_count=45, no_lookahead=True, costs_included=False)
    assert v.status == "REJECT" and "costs_included" in v.failed_rules
    # 默认不声明 = 不通过
    v = evaluate_promotion_gate(strong, spy, prod, trade_count=45)
    assert {"no_lookahead", "costs_included"} <= set(v.failed_rules)


def test_negative_excess_return_fails():
    spy, strong, prod = _series()
    weak = [s - 0.0005 for s in spy]
    v = evaluate_promotion_gate(weak, spy, prod, trade_count=45, no_lookahead=True, costs_included=True)
    assert "excess_return" in v.failed_rules


def test_skb_record_includes_failure_reasons_on_reject():
    spy, strong, prod = _series()
    v = evaluate_promotion_gate(strong[:40], spy[:40], prod[:40], trade_count=5)
    assert v.status == "REJECT"
    rec = v.skb_record
    assert rec["status"] == "REJECT"
    assert rec["failed_rules"] == v.failed_rules and len(rec["failed_rules"]) >= 3
    assert len(rec["failure_reasons"]) == len(rec["failed_rules"])
    assert all(isinstance(x, str) and x for x in rec["failure_reasons"])
    assert rec["production_weight"] == 0.0
    json.dumps(rec, ensure_ascii=False)  # 可序列化归档


def test_see_demotion_triggers_on_drawdown_breach():
    live = [0.001] * 40 + [-0.02] * 6 + [0.001] * 10
    res = check_see_demotion(live, oos_max_drawdown=0.04, spy_rolling_max_drawdown=0.05)
    assert res["demote"] is True
    assert "rolling_dd_vs_oos" in res["triggers"]
    assert res["recommended_weight"] == 0.0
    assert res["skb_record"]["failure_reasons"]


def test_see_demotion_other_triggers_and_clean_case():
    flat = [0.0005] * 60
    ok = check_see_demotion(flat, oos_max_drawdown=0.05, spy_rolling_max_drawdown=0.05,
                            rolling_excess_return=0.01)
    assert ok["demote"] is False and ok["triggers"] == []
    neg = check_see_demotion(flat, oos_max_drawdown=0.05, rolling_excess_return=-0.05)
    assert "rolling_negative_alpha" in neg["triggers"]
    ssd_fail = check_see_demotion(flat, oos_max_drawdown=0.05, ssd_critical_failure=True)
    assert "ssd_critical_failure" in ssd_fail["triggers"]
    assert ssd_fail["production_weight"] == 0.0


def test_smc_gate_reduces_drawdown():
    rets = [0.01, -0.02, -0.03, -0.04, 0.01, 0.02, -0.05, 0.03]
    regimes = ["risk_on", "risk_on", "stress", "risk_off", "risk_off", "stress", "risk_on", "risk_on"]
    out = apply_smc_gate(rets, regimes)
    assert out["gated_max_drawdown"] < out["raw_max_drawdown"]
    assert out["gated_returns"][3] == 0.0
    assert out["gated_returns"][2] == pytest.approx(-0.015)
    assert out["production_weight"] == 0.0
    assert max_drawdown(rets) == pytest.approx(out["raw_max_drawdown"])


def test_cli_runs_and_writes_skb(tmp_path):
    spy, strong, prod = _series()
    for name, s in (("cand", strong), ("spy", spy), ("prod", prod)):
        (tmp_path / f"{name}.csv").write_text("return\n" + "\n".join(f"{x:.8f}" for x in s) + "\n",
                                             encoding="utf-8")
    spec = importlib.util.spec_from_file_location("run_promotion_gate", ROOT / "scripts" / "run_promotion_gate.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    skb = tmp_path / "skb.json"
    code = cli.main(["--candidate", str(tmp_path / "cand.csv"), "--spy", str(tmp_path / "spy.csv"),
                     "--baseline", str(tmp_path / "prod.csv"), "--trades", "45",
                     "--no-lookahead", "--costs-included", "--skb-out", str(skb)])
    rec = json.loads(skb.read_text(encoding="utf-8"))
    assert code == 0 and rec["status"] == "PASS"
    assert rec["production_weight"] == 0.0
    code2 = cli.main(["--candidate", str(tmp_path / "cand.csv"), "--spy", str(tmp_path / "spy.csv"),
                      "--baseline", str(tmp_path / "prod.csv"), "--trades", "45"])
    assert code2 == 1
