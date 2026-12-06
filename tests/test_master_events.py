import pandas as pd

from quant_lab import fundamentals_pit as fp


def _d(tag, vals, unit="USD", instant=False, filed_lag=40):
    rows = []
    for y, v in vals.items():
        end = f"{y}-12-31"
        r = {"end": end, "val": v, "form": "10-K", "filed": str((pd.Timestamp(end) + pd.Timedelta(days=filed_lag)).date())}
        if not instant:
            r["start"] = f"{y}-01-01"
        rows.append(r)
    return tag, {"units": {unit: rows}}


def _facts(extra_lag=None):
    years = [2019, 2020, 2021, 2022]
    g = dict([
        _d("NetIncomeLoss", {y: 10 + 5 * i for i, y in enumerate(years)}),
        _d("NetCashProvidedByUsedInOperatingActivities", {y: 20 + 5 * i for i, y in enumerate(years)}),
        _d("Revenues", {y: 100 + 20 * i for i, y in enumerate(years)}),
        _d("GrossProfit", {y: 40 + 10 * i for i, y in enumerate(years)}),
        _d("OperatingIncomeLoss", {y: 15 + 5 * i for i, y in enumerate(years)}),
        _d("Assets", {y: 200 for y in years}, instant=True, filed_lag=extra_lag or 40),
        _d("AssetsCurrent", {y: 60 + 5 * i for i, y in enumerate(years)}, instant=True),
        _d("LiabilitiesCurrent", {y: 40 for y in years}, instant=True),
        _d("LongTermDebtNoncurrent", {y: 50 - 5 * i for i, y in enumerate(years)}, instant=True),
        _d("CashAndCashEquivalentsAtCarryingValue", {y: 30 for y in years}, instant=True),
        _d("PropertyPlantAndEquipmentNet", {y: 80 for y in years}, instant=True),
        _d("StockholdersEquity", {y: 100 for y in years}, instant=True),
        _d("EarningsPerShareDiluted", {y: 1.0 * (1.2 ** i) for i, y in enumerate(years)}, unit="USD/shares"),
        _d("WeightedAverageNumberOfDilutedSharesOutstanding", {y: 10 for y in years}, unit="shares"),
    ])
    return {"facts": {"us-gaap": g}}


def test_fscore_and_growth():
    ev = fp.master_events(_facts())
    f = ev[ev.field == "F分数"].sort_values("filed")
    # 每年都在改善：9 项全满分
    assert len(f) == 3 and (f["value"] == 9).all()
    g = ev[ev.field == "EPS3年增速"]
    assert len(g) == 1 and abs(g["value"].iloc[0] - 0.2) < 1e-9
    assert set(ev.field) >= {"营业利润", "有息负债", "现金", "流动资产", "股东权益", "EPS年"}


def test_filed_is_latest_input():
    # 资产晚申报（滞后 200 天）：F 分数的可用日必须等到资产申报之后
    ev = fp.master_events(_facts(extra_lag=200))
    f = ev[ev.field == "F分数"].sort_values("filed").iloc[0]
    assert f["filed"] >= pd.Timestamp("2020-12-31") + pd.Timedelta(days=200)
