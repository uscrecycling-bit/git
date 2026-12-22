import json
from dataclasses import replace
from pathlib import Path

import pytest

from quant_lab.valuation import evaluate
from quant_lab.valuation import methods as M
from quant_lab.valuation.classify import classify, is_cyclical
from quant_lab.valuation.engine import implied_growth, to_analysis_result
from quant_lab.valuation.facts import Facts, load
from quant_lab.valuation.report import render

ROOT = Path(__file__).resolve().parents[1]
INPUTS = sorted((ROOT / "data" / "valuation" / "inputs").glob("*.json"))
BASE = Facts(symbol="T", name="测试", business="corp", price=100, price_as_of="2026-01-10", shares=1.0, period_end="2025-09-30", available_from="2025-11-01", rf=0.04, beta=1.0,
             rev=50, rev_yoy=0.05, rev_cagr3=0.05, gross=25, ebit=10, da=2, ni=7, cash=5, debt=10, equity=30, ebit_margins=(.2,) * 8, revs=tuple(50 * 1.05 ** (i - 7) for i in range(8)), eps_fwd=7.5, dps=3.5)


# ---------- 公式对照已知答案 ----------
def test_zero_growth_equals_perpetuity():
    assert M.fcff_ev(100, 0, .2, .2, .10, .2, gt=0) == pytest.approx(100 * .2 * .79 / .10)
    assert M.fair_pe(0, .10, .2, gt=0) == pytest.approx(10)


def test_constant_growth_equals_gordon():
    assert M.fcff_ev(100, .03, .2, .2, .10, .15, gt=.03) == pytest.approx(100 * 1.03 * .2 * .79 * (1 - .03 / .15) / .07)


def test_discount_rate_must_exceed_growth():
    with pytest.raises(ValueError):
        M.fcff_ev(100, .05, .2, .2, .03, .2, gt=.03)


def test_low_rates_cap_terminal_growth():
    assert M.term_g(replace(BASE, rf=.007)) == .01 and M.term_g(replace(BASE, rf=.05)) == .03


def test_bank_pb_formula():
    b = replace(BASE, business="bank", equity=50, ni=6, ebit=None, cash=None, debt=None)
    r = M.pb_roe(b)
    assert r.values[2] == pytest.approx((.12 - .03) / (.085 - .005 - .03) * 50)


# ---------- 方法选择 ----------
@pytest.mark.parametrize("change,kind", [
    ({}, "稳定盈利"), ({"rev_yoy": .4}, "高成长盈利"), ({"ebit": -1}, "暂时亏损"), ({"ebit": -1, "ebit_margins": (-.2,) * 6}, "亏损成长"), ({"ebit": 1}, "薄利转型"), ({"business": "bank"}, "银行"), ({"business": "reit"}, "REIT"),
    ({"business": "power"}, "发电公用"), ({"ebit": -1, "listed": "2025-10-01"}, "IPO 高成长"), ({"listed": "2025-10-01"}, "稳定盈利"),
    ({"ebit_margins": (.2, .3, .2, .25, -.3, .05, .25, .5)}, "周期"),
    ({"segments": ({"name": "a", "rev": 30, "yoy": .1, "ebit": 3}, {"name": "b", "rev": 20, "yoy": .3, "ebit": 7})}, "多元化")])
def test_routing(change, kind):
    assert classify(replace(BASE, **change))[0] == kind


def test_turnaround_is_not_cyclical():
    assert not is_cyclical((-.05, -.03, .02, .1, .15, .15, .07, .04)) and not is_cyclical((.2, -.1))


# ---------- 不硬算 ----------
def test_loss_makers_get_no_pe_or_peg():
    f = replace(BASE, ni=-3, ebit=-2)
    f = replace(f, eps_yoy=.2)
    assert {M.pe(f).status, M.peg(f).status, M.fcfe(f).status, M.dcf(f).status} == {"不适用"}
    assert evaluate(f)["主方法"] == "利润率正常化" and evaluate(replace(f, ebit_margins=(-.2,) * 6))["主方法"] == "EV/Sales 情景"


def test_bank_and_reit_never_use_ev_methods():
    for b in ("bank", "reit"):
        f = replace(BASE, business=b)
        assert all(m(f).status == "不适用" for m in (M.dcf, M.ev_sales, M.ev_ebitda, M.normalized))


def test_peak_earnings_are_not_extrapolated():
    f = replace(BASE, ebit=30, ni=22, eps_yoy=.3, ebit_margins=(.2, .3, .2, .25, -.3, .05, .25, .6))
    assert M.forward_pe(f).status == M.peg(f).status == "不适用"
    r = evaluate(f)
    assert r["主方法"] == "利润率正常化" and r["区间"][1] < M.pe(f).values[1]


def test_missing_data_is_reported_not_filled():
    r = evaluate(replace(BASE, cash=None, da=None, eps_fwd=None))
    assert r["方法"]["DCF"]["状态"] == "缺数据" and r["方法"]["Forward PE"]["状态"] == "缺数据"
    assert r["主方法"] == "PE" and any("DCF" in x for x in r["扣分"])
    none = evaluate(replace(BASE, cash=None, ni=None, eps_fwd=None, dps=None))
    assert none["区间"] is None and none["方向"] == "unavailable" and "无法估值" in render(BASE, none)


# ---------- 时点、口径 ----------
def test_future_filing_is_rejected():
    with pytest.raises(ValueError, match="未来数据"):
        evaluate(replace(BASE, available_from="2026-02-01"))


def test_currency_and_unknown_fields_rejected(tmp_path):
    with pytest.raises(ValueError, match="美元"):
        evaluate(replace(BASE, currency="EUR"))
    p = tmp_path / "x.json"
    p.write_text(json.dumps({**BASE.to_dict(), "oops": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="oops"):
        load(p)


# ---------- 行为 ----------
def test_ranges_ordered_and_directions(monkeypatch):
    from quant_lab.valuation import params
    monkeypatch.setattr(params, "VALIDATED", ("稳定盈利",))
    r = evaluate(BASE)
    lo, mid, hi = r["区间"]
    assert lo < mid < hi
    assert evaluate(replace(BASE, price=lo * .5))["方向"] == "bullish" and evaluate(replace(BASE, price=hi * 2))["方向"] == "bearish"
    t = r["敏感性"]["表"]
    assert t[0][1] > t[1][1] > t[2][1] and t[1][2] > t[1][1]


def test_no_verdict_where_backtest_shows_bias():
    f = replace(BASE, ebit=-2, ni=-3, price=1000, ebit_margins=(-.1,) * 6)
    r = evaluate(f)
    assert r["类型"] == "亏损成长" and r["方向"] == "unavailable" and "不能据此判断" in r["结论"] and r["区间"]


def test_dilution_lowers_value_per_share():
    assert evaluate(replace(BASE, shares=1.2))["区间"][1] < evaluate(BASE)["区间"][1]


def test_implied_growth_reproduces_price():
    f = replace(BASE, price=250)
    g = implied_growth(f)
    r = M.dcf(f)
    ev = M.fcff_ev(f.rev, g, f.ebit / f.rev, r.inputs["成熟期营业利润率"][1], M.wacc(f), r.inputs["新增投入回报"], gt=M.term_g(f))
    assert ev == pytest.approx(f.mcap + f.net_debt, rel=1e-6)


# ---------- 合同与真实输入 ----------
def test_output_contract_is_observation_only():
    a = to_analysis_result(BASE, evaluate(BASE), "x")
    assert (a["schema_version"], a["domain"], a["status"]) == ("sqrc.analysis_result.v1", "valuation", "observation")
    assert a["vote_weight"] == 0 and a["probability"] is None and a["confidence"] is None


def test_matches_v3_contract_when_available():
    c = pytest.importorskip("quant_lab.v3.contracts")
    from dataclasses import fields
    a = to_analysis_result(BASE, evaluate(BASE), "x")
    ev = tuple(c.EvidenceItem(**e) for e in a["evidence"])
    names = {x.name for x in fields(c.AnalysisResult)}
    kw = {k: tuple(v) if isinstance(v, list) else v for k, v in a.items() if k in names}
    assert c.AnalysisResult(**{**kw, "evidence": ev}).to_dict()["domain_zh"] == "智能估值"


@pytest.mark.parametrize("p", INPUTS, ids=lambda p: p.stem)
def test_real_inputs_deterministic_and_complete(p):
    f = load(p)
    a, b = evaluate(f), evaluate(f)
    assert a == b and a["区间"] and a["区间"][0] <= a["区间"][1] <= a["区间"][2]
    text = render(f, a)
    assert "为什么用这个方法" in text and "不构成投资建议" in text and "nan" not in text.lower()
    assert f.sources and f.available_from <= f.price_as_of


def test_engine_has_no_ticker_specific_rules():
    src = "".join(p.read_text(encoding="utf-8") for p in (ROOT / "quant_lab" / "valuation").glob("*.py"))
    assert not [t for t in ("TSLA", "NVDA", "SPCX", "ANT\"", "AMZN", "Anthropic") if t in src]


# ---------- 审核反例（ChatGPT 2026-12-22） ----------
@pytest.mark.parametrize("bad", [{"price": float("inf")}, {"rf": float("nan")}, {"rf": 4.93}, {"beta": float("nan")}, {"price": 0}, {"available_from": "不是日期"}, {"rev": -5}, {"business": "x"},
                                 {"ebit_margins": (.1, float("nan"))}, {"segments": ({"name": "a", "rev": float("inf"), "yoy": 0, "ebit": 1},)}])
def test_illegal_inputs_are_rejected(bad):
    with pytest.raises(ValueError):
        evaluate(replace(BASE, **bad))


@pytest.mark.parametrize("gap", [{"rev": None}, {"rev": 0}, {"rev": 0.0, "ebit": 0.0}, {"ebit": None}])
def test_missing_or_zero_revenue_fails_closed(gap):
    r = evaluate(replace(BASE, **gap))
    assert r["区间"] is None and r["方向"] == "unavailable" and r["类型"] == "数据不足"
    json.dumps(to_analysis_result(replace(BASE, **gap), r), allow_nan=False)


def test_every_single_missing_field_never_raises_or_returns_nan():
    for k in ("rev", "gross", "ebit", "da", "ni", "cash", "debt", "equity", "eps_fwd", "dps", "rev_yoy", "rev_cagr3", "beta"):
        for b in ("corp", "bank", "reit", "power"):
            f = replace(BASE, business=b, **{k: None})
            json.dumps(to_analysis_result(f, evaluate(f)), allow_nan=False)


def test_missing_cash_or_debt_is_not_treated_as_zero():
    assert evaluate(replace(BASE, debt=None))["方法"]["DCF"]["状态"] == "缺数据" and evaluate(replace(BASE, cash=None))["方法"]["DCF"]["状态"] == "缺数据"


def test_peg_uses_reported_eps_growth_only():
    assert M.peg(BASE).status == "缺数据"
    r = M.peg(replace(BASE, eps_yoy=.2))
    assert r.values[1] == pytest.approx(7 * 20) and M.peg(replace(BASE, eps_yoy=.9)).status == "不适用" and M.peg(replace(BASE, eps_yoy=.05)).status == "不适用"


def test_unvalidated_types_and_fallbacks_never_give_a_direction(monkeypatch):
    from quant_lab.valuation import params
    cheap = replace(BASE, price=1.0)
    assert evaluate(cheap)["方向"] == "unavailable"
    monkeypatch.setattr(params, "VALIDATED", ("稳定盈利",))
    assert evaluate(cheap)["方向"] == "bullish"
    r = evaluate(replace(cheap, debt=None))                       # 主方法缺数据，退到参考方法
    assert r["主方法"] != "DCF" and r["方向"] == "unavailable"


def test_one_broken_method_does_not_break_the_rest(monkeypatch):
    from quant_lab.valuation import engine
    monkeypatch.setitem(engine.METHODS, "PE", lambda f: 1 / 0)
    r = evaluate(BASE)
    assert r["方法"]["PE"]["状态"] == "不适用" and r["区间"]
