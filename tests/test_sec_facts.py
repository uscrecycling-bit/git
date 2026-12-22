import pandas as pd
import pytest

from quant_lab.valuation import sec_facts as sf


def f(start, end, val, filed, form="10-Q", accn=None):
    r = {"end": end, "val": val, "filed": filed, "form": form, "accn": accn or f"a-{filed}"}
    return r | ({"start": start} if start else {})


def facts(rev, assets, **gaap):
    g = {"Revenues": {"units": {"USD": rev}}, "Assets": {"units": {"USD": assets}}}
    g.update({k: {"units": {"USD": v}} for k, v in gaap.items()})
    return {"facts": {"us-gaap": g}}


REV = [f("2024-01-01", "2024-03-31", 10, "2024-05-01"), f("2024-01-01", "2024-12-31", 50, "2025-02-01", "10-K"),
       f("2025-01-01", "2025-03-31", 20, "2025-05-01"), f("2024-01-01", "2024-03-31", 11, "2025-05-01")]
ASSETS = [f(None, "2024-03-31", 1, "2024-05-01"), f(None, "2024-12-31", 1, "2025-02-01", "10-K"), f(None, "2025-03-31", 1, "2025-05-01")]


def test_ttm_is_fy_plus_ytd_minus_prior_ytd_using_values_known_then():
    s = sf.snapshots(facts(REV, ASSETS)).set_index("period_end")
    assert s.at["2024-12-31", "rev"] == 50
    assert s.at["2025-03-31", "rev"] == 50 + 20 - 11          # 用 2025-05 重述后的去年同期
    assert pd.isna(s.at["2024-03-31", "rev"])                    # 凑不齐就留空


def test_later_restatement_does_not_change_past_snapshot():
    before = sf.snapshots(facts(REV, ASSETS))
    after = sf.snapshots(facts(REV + [f("2025-01-01", "2025-03-31", 99, "2026-05-01")], ASSETS))
    pd.testing.assert_frame_equal(before, after)


def test_amendment_does_not_replace_first_filing():
    s = sf.snapshots(facts(REV, ASSETS + [f(None, "2025-03-31", 5, "2025-06-20", "10-Q")]))
    assert list(s["period_end"]).count("2025-03-31") == 1 and s.set_index("period_end").at["2025-03-31", "assets"] == 1


def test_quarter_from_annual_and_yoy():
    k = {("2024-01-01", "2024-12-31"): 100, ("2024-01-01", "2024-09-30"): 70, ("2023-10-01", "2023-12-31"): 20}
    assert sf.quarter(k, "2024-12-31") == 30 and sf.quarter(k, "2024-12-31", 1) == 20


def test_gross_falls_back_to_revenue_minus_cost():
    s = sf.snapshots(facts(REV, ASSETS, CostOfRevenue=[f("2024-01-01", "2024-12-31", 30, "2025-02-01", "10-K")])).set_index("period_end")
    assert s.at["2024-12-31", "gross"] == 20


def test_usable_from_is_next_session_after_acceptance():
    ses = pd.bdate_range("2026-01-01", "2026-01-31")
    assert sf.usable_from("2026-01-07T21:30:00.000Z", ses) == pd.Timestamp("2026-01-08")
    assert sf.usable_from("2026-01-08T02:30:00.000Z", ses) == pd.Timestamp("2026-01-08")   # 美东仍是 1 月 7 日
    assert sf.usable_from("2026-01-09T12:00:00.000Z", ses) == pd.Timestamp("2026-01-12")   # 周五 → 周一
    assert sf.usable_from(None, ses) is None


def test_earnings_8k_needs_item_202_inside_window():
    r = {"form": ["8-K", "8-K", "8-K"], "filingDate": ["2026-04-20", "2026-04-22", "2026-03-01"], "items": ["5.02", "2.02,9.01", "2.02"]}
    assert sf.earnings_8k(r, "2026-03-31", "2026-05-01") == "2026-04-22"
    assert sf.earnings_8k(r, "2026-04-30", "2026-05-01") is None


def test_ttm_from_four_quarters():
    q = {("2024-04-01", "2024-06-30"): 1, ("2024-07-01", "2024-09-30"): 2, ("2024-10-01", "2024-12-31"): 3, ("2025-01-01", "2025-03-31"): 4}
    assert sf.ttm(q, "2025-03-31") == pytest.approx(10)
