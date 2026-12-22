import pandas as pd
import pytest

from quant_lab.valuation import sec_quarterly as sq


def fact(start, end, val, filed, form="10-Q", accn=None):
    r = {"end": end, "val": val, "filed": filed, "form": form, "accn": accn or filed}
    return r | ({"start": start} if start else {})


def company():
    rev = [fact("2023-01-01", "2023-12-31", 400, "2024-02-10", "10-K"), fact("2023-01-01", "2023-03-31", 90, "2023-05-01"), fact("2023-01-01", "2023-06-30", 190, "2023-08-01"),
           fact("2023-04-01", "2023-06-30", 100, "2023-08-01"), fact("2023-01-01", "2023-09-30", 295, "2023-11-01"), fact("2023-07-01", "2023-09-30", 105, "2023-11-01"),
           fact("2024-01-01", "2024-03-31", 120, "2024-05-01"), fact("2024-01-01", "2024-06-30", 250, "2024-08-01"), fact("2024-04-01", "2024-06-30", 130, "2024-08-01"),
           fact("2023-04-01", "2023-06-30", 999, "2024-08-01")]                      # 后来重述去年同期：不能改写历史
    return {"facts": {"us-gaap": {"Revenues": {"units": {"USD": rev}},
                                  "NetIncomeLoss": {"units": {"USD": [dict(x, val=x["val"] / 10) for x in rev]}},
                                  "StockholdersEquity": {"units": {"USD": [fact(None, "2024-06-30", 500, "2024-08-01")]}}}}}


META = {d.replace("-", ""): {"accepted_at": f"{d}T21:30:00.000Z"} for d in ("2023-05-01", "2023-08-01", "2023-11-01", "2024-02-10", "2024-05-01", "2024-08-01")}
SESS = pd.bdate_range("2023-01-01", "2024-12-31")


def snap(facts=None, meta=META):
    return sq.snapshots(facts or company(), meta, SESS, [("2024-07-25", "x")]).set_index("period_end")


def test_ttm_is_fy_plus_ytd_minus_prior_ytd():
    d = snap()
    assert d.loc["2024-03-31", "营收"] == 400 + 120 - 90 and d.loc["2024-06-30", "营收"] == 400 + 250 - 190
    assert d.loc["2023-12-31", "营收"] == 400 and pd.isna(d.loc["2023-06-30", "营收"])      # 历史不够就留空


def test_fourth_quarter_and_prior_year():
    d = snap()
    assert d.loc["2023-12-31", "营收_季"] == 105 and d.loc["2024-06-30", "营收_去年季"] == 100


def test_later_filings_never_change_earlier_rows():
    f = company()
    full = snap(f)
    cut = {"facts": {"us-gaap": {k: {"units": {u: [r for r in v if r["filed"] <= "2024-05-01"] for u, v in c["units"].items()}} for k, c in f["facts"]["us-gaap"].items()}}}
    part = snap(cut)
    cols = ["营收", "净利润", "营收_季", "usable_from"]
    pd.testing.assert_frame_equal(part[cols], full.loc[part.index, cols])


def test_usable_next_session_and_8k_date():
    d = snap()
    assert d.loc["2024-08-01" if False else "2024-06-30", "usable_from"] == pd.Timestamp("2024-08-02")
    assert d.loc["2023-12-31", "usable_from"] == pd.Timestamp("2024-02-12")                  # 周六接受 → 下周一
    assert d.loc["2024-06-30", "业绩公布日_8K"] == pd.Timestamp("2024-07-25") and pd.isna(d.loc["2024-03-31", "业绩公布日_8K"])


def test_no_acceptance_time_no_row():
    assert "2024-06-30" not in snap(meta={k: v for k, v in META.items() if k != "20240801"}).index


def test_missing_is_listed_not_zero():
    r = snap().loc["2024-06-30"]
    assert pd.isna(r["资本支出"]) and pd.isna(r["自由现金流"]) and "资本支出" in r["缺失"] and r["股东权益"] == 500


@pytest.mark.parametrize("sic,b", [("6022", "bank"), ("6798", "reit"), ("4911", "power"), ("6331", "insurance"), ("3674", "corp"), (None, "corp")])
def test_business(sic, b):
    assert sq.business_of(sic) == b


def test_total_revenue_beats_contract_revenue_and_derived_balance_items():
    f = company()
    g = f["facts"]["us-gaap"]
    g["RevenueFromContractWithCustomerExcludingAssessedTax"] = {"units": {"USD": [dict(x, val=1) for x in g["Revenues"]["units"]["USD"]]}}
    i = lambda v: {"units": {"USD": [fact(None, "2024-06-30", v, "2024-08-01")]}}  # noqa: E731
    del g["StockholdersEquity"]
    g |= {"StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest": i(500), "MinorityInterest": i(30), "DebtSecuritiesCurrent": i(24), "EquitySecuritiesFvNi": i(44)}
    r = snap(f).loc["2024-06-30"]
    assert r["营收"] == 460 and r["股东权益"] == 470 and r["短期投资"] == 68


def test_value_without_its_own_filing_metadata_never_leaks_through_another_filing():
    """审核反例：同一期间先由一份查不到接受时间的申报给出，后来又由另一份有元数据的申报给出不同的值。"""
    f = company()
    q = f["facts"]["us-gaap"]["Revenues"]["units"]["USD"]
    q.append(fact("2024-04-01", "2024-06-30", 777, "2024-07-30", accn="unknown"))      # 更早申报，但没有元数据
    r = snap(f).loc["2024-06-30"]
    assert r["营收_季"] == 130 and "unknown" not in r["证据"] and "20240801" in r["证据"]


def test_same_day_later_acceptance_is_not_visible():
    f = company()
    q = f["facts"]["us-gaap"]["StockholdersEquity"]["units"]["USD"]
    q[0] = fact(None, "2024-06-30", 500, "2024-08-01", accn="late")
    m = META | {"late": {"accepted_at": "2024-08-01T21:45:00.000Z"}}
    assert pd.isna(snap(f, m).loc["2024-06-30", "股东权益"])
