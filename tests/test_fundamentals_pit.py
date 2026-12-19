import numpy as np
import pandas as pd

from quant_lab import fundamentals_pit as fp


def _r(start, end, filed, val, form="10-Q"):
    d = {"end": end, "filed": filed, "val": val, "form": form}
    if start:
        d["start"] = start
    return d


def facts():
    eps, ni, assets, gp, ocf = [], [], [], [], []
    for y in range(2015, 2021):
        qs = [(f"{y}-01-01", f"{y}-03-31", f"{y}-05-01"), (f"{y}-04-01", f"{y}-06-30", f"{y}-08-01"),
              (f"{y}-07-01", f"{y}-09-30", f"{y}-11-01")]
        for k, (s, e, f) in enumerate(qs):
            eps.append(_r(s, e, f, 1.0 + 0.1 * (y - 2015) + 0.01 * k))
        eps.append(_r(f"{y}-01-01", f"{y}-12-31", f"{y+1}-02-15", 4.0 + 0.4 * (y - 2015) + 0.2, "10-K"))
        ni.append(_r(f"{y}-01-01", f"{y}-12-31", f"{y+1}-02-15", 100.0 + 10 * (y - 2015), "10-K"))
        gp.append(_r(f"{y}-01-01", f"{y}-12-31", f"{y+1}-02-15", 300.0, "10-K"))
        ocf.append(_r(f"{y}-01-01", f"{y}-12-31", f"{y+1}-02-15", 120.0, "10-K"))
        assets.append(_r(None, f"{y}-12-31", f"{y+1}-02-15", 1000.0 * 1.1 ** (y - 2015), "10-K"))
    # 重述：2016 年净利润后来被改成 999，不应被使用
    ni.append(_r("2016-01-01", "2016-12-31", "2018-02-15", 999.0, "10-K"))
    g = {"EarningsPerShareDiluted": {"units": {"USD/shares": eps}}, "NetIncomeLoss": {"units": {"USD": ni}},
         "Assets": {"units": {"USD": assets}}, "GrossProfit": {"units": {"USD": gp}},
         "NetCashProvidedByUsedInOperatingActivities": {"units": {"USD": ocf}}}
    dei = {"EntityCommonStockSharesOutstanding": {"units": {"shares": [_r(None, "2020-12-31", "2021-02-15", 50.0, "10-K")]}}}
    return {"facts": {"us-gaap": g, "dei": dei}}


def test_quarterly_eps_derives_q4():
    q = fp.quarterly_eps(facts())
    assert len(q) == 24
    q4 = q[q["end"] == pd.Timestamp("2017-12-31")].iloc[0]
    assert q4["filed"] == pd.Timestamp("2018-02-15")
    assert q4["val"] == np.float64(4.0 + 0.8 + 0.2) - (1.2 + 1.21 + 1.22)


def test_delayed_direct_q4_preserves_historical_eps_and_sue():
    baseline = fp.quarterly_eps(facts())
    amended = facts()
    rows = amended["facts"]["us-gaap"]["EarningsPerShareDiluted"]["units"]["USD/shares"]
    rows.append(_r("2020-10-01", "2020-12-29", "2021-04-01", 2.0, "10-K/A"))
    revised = fp.quarterly_eps(amended)
    cutoff = pd.Timestamp("2021-03-01")

    def available(events):
        return events[events["filed"] <= cutoff].reset_index(drop=True)

    pd.testing.assert_frame_equal(available(baseline), available(revised))
    pd.testing.assert_frame_equal(available(fp.sue_events(baseline)), available(fp.sue_events(revised)))
    q4 = revised[revised["end"] == pd.Timestamp("2020-12-31")]
    assert len(q4) == 2
    assert q4.iloc[-1]["val"] == 2.0
    assert q4.iloc[-1]["filed"] == pd.Timestamp("2021-04-01")


def test_sue_events_available_only_after_filing():
    s = fp.sue_events(fp.quarterly_eps(facts()))
    assert not s.empty and s["filed"].min() >= pd.Timestamp("2017-05-01")
    assert np.isfinite(s["SUE"]).all()


def test_annual_events_use_first_report():
    a = fp.annual_events(facts())
    # 每个特征单独一条事件；这里各字段同日申报，合并后检查数值
    row = a[a["filed"] == pd.Timestamp("2017-02-15")].groupby("filed").first().iloc[0]
    assert row["净利润"] == 110.0  # 没被 2018 年的重述值 999 覆盖
    assert row["盈利能力"] == 300.0 / 1100.0
    assert np.isclose(row["资产增长"], -0.1)
    assert np.isclose(row["应计质量"], -(110.0 - 120.0) / 1100.0)


def test_asof_panel_respects_filing_date_and_age():
    ev = {"X": pd.DataFrame({"filed": pd.to_datetime(["2020-02-15"]), "v": [1.0]})}
    dates = pd.to_datetime(["2020-01-31", "2020-02-28", "2021-06-30"])
    p = fp.asof_panel(ev, "v", pd.DatetimeIndex(dates), max_age_days=120)
    assert np.isnan(p.loc["2020-01-31", "X"]) and p.loc["2020-02-28", "X"] == 1.0 and np.isnan(p.loc["2021-06-30", "X"])


def test_asof_panel_mixed_datetime_units():
    ev = {"X": pd.DataFrame({"filed": pd.to_datetime(["2020-02-15"]).astype("datetime64[s]"), "v": [2.0]})}
    dates = pd.DatetimeIndex(pd.to_datetime(["2020-03-31"])).astype("datetime64[us]")
    p = fp.asof_panel(ev, "v", dates, max_age_days=120)
    assert p.iloc[0, 0] == 2.0


def test_asof_panel_uses_verified_usable_session_when_present():
    ev = {"X": pd.DataFrame({
        "filed": pd.to_datetime(["2020-02-15"]),
        "usable_from_session": pd.to_datetime(["2020-02-18"]),
        "v": [1.0],
    })}
    dates = pd.to_datetime(["2020-02-17", "2020-02-18"])
    p = fp.asof_panel(ev, "v", pd.DatetimeIndex(dates), max_age_days=120)
    assert np.isnan(p.loc["2020-02-17", "X"])
    assert p.loc["2020-02-18", "X"] == 1.0

