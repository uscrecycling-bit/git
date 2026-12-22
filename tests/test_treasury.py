import pandas as pd
import pytest

from quant_lab import data, treasury

CSV = """Date,"1 Mo","1.5 Month","2 Mo","3 Mo","4 Mo","6 Mo","1 Yr","2 Yr","3 Yr","5 Yr","7 Yr","10 Yr","20 Yr","30 Yr"
12/18/2026,3.70,3.69,3.68,3.66,3.64,3.60,3.50,3.45,3.47,3.60,3.80,4.10,4.60,4.70
12/17/2026,3.71,3.70,3.69,3.67,3.65,3.61,3.51,3.40,3.48,3.61,3.81,4.15,4.61,4.71
"""


def test_parse_yield_csv_maps_columns_and_sorts():
    df = treasury.parse_yield_csv(CSV)
    assert list(df.index) == [pd.Timestamp("2026-12-17"), pd.Timestamp("2026-12-18")]
    assert df.loc["2026-12-18", "DGS10"] == 4.10
    assert df.loc["2026-12-17", "DGS2"] == 3.40
    assert "DGS1MO" in df and "DGS30" in df


def test_load_t10y2y(monkeypatch):
    monkeypatch.setattr(treasury, "yield_curve", lambda start=None: treasury.parse_yield_csv(CSV))
    s = treasury.load("T10Y2Y")
    assert s.loc["2026-12-17"] == pytest.approx(0.75)
    assert s.loc["2026-12-18"] == pytest.approx(0.65)


def test_parse_dts_both_schemas_and_wednesday():
    rows = [
        # 旧口径（2021-10 前）
        {"record_date": "2021-09-29", "account_type": "Federal Reserve Account", "close_today_bal": "100", "open_today_bal": "90"},
        # 新口径：金额在 open_today_bal，close_today_bal 为 null
        {"record_date": "2026-12-15", "account_type": "Treasury General Account (TGA) Closing Balance", "close_today_bal": "null", "open_today_bal": "800000"},
        {"record_date": "2026-12-16", "account_type": "Treasury General Account (TGA) Closing Balance", "close_today_bal": "null", "open_today_bal": "810000"},
        {"record_date": "2026-12-16", "account_type": "Treasury General Account (TGA) Opening Balance", "close_today_bal": "null", "open_today_bal": "1"},
        {"record_date": "2026-12-16", "account_type": "Total TGA Deposits (Table II)", "close_today_bal": "null", "open_today_bal": "5"},
    ]
    daily = treasury.parse_dts(rows)
    assert daily.loc["2021-09-29"] == 100
    assert daily.loc["2026-12-16"] == 810000


def test_week_average_seven_calendar_days():
    # 周四 12-10 至周三 12-16：工作日 100…；周末沿用周五
    daily = pd.Series({pd.Timestamp(d): v for d, v in [
        ("2026-12-10", 70.0), ("2026-12-11", 70.0), ("2026-12-14", 70.0), ("2026-12-15", 70.0), ("2026-12-16", 140.0)]})
    wk = treasury.to_week_average(daily)
    assert list(wk.index) == [pd.Timestamp("2026-12-16")]  # 首周不满 7 天不出
    assert wk.iloc[0] == pytest.approx(80.0)  # 6 天 70 + 1 天 140


def test_load_fred_falls_back_only_for_treasury_series(monkeypatch):
    def boom(*a, **k):
        raise OSError("HTTP Error 403: Forbidden")

    from quant_lab import fed_h41

    monkeypatch.setattr(data, "_load_fred_only", boom)
    monkeypatch.setattr(treasury, "load", lambda sid, start=None: pd.Series([1.0], name=sid))
    monkeypatch.setattr(fed_h41, "load", lambda sid, start=None: pd.Series([2.0], name=sid))
    assert data.load_fred("DGS10").name == "DGS10"
    assert data.load_fred("WALCL").iloc[0] == 2.0  # 已接美联储 H.4.1 备用源
    with pytest.raises(OSError):
        data.load_fred("BAMLH0A0HYM2")  # 无官方备用源：照旧报错，不补造


def test_nyfed_overnight_sum_in_billions():
    from quant_lab import nyfed

    js = {"repo": {"operations": [
        {"operationDate": "2026-12-18", "term": "Overnight", "totalAmtAccepted": 1500000000},
        {"operationDate": "2026-12-18", "term": "Overnight", "totalAmtAccepted": 500000000},
        {"operationDate": "2026-12-18", "term": "7-Day", "totalAmtAccepted": 9000000000},
        {"operationDate": "2026-12-17", "term": "Overnight", "totalAmtAccepted": 0},
        # search 接口真实格式：没有 term 字段
        {"operationDate": "2026-12-16", "operationType": "Reverse Repo", "totalAmtAccepted": 9871000000},
        {"operationDate": "2026-12-16", "operationType": "Repo", "totalAmtAccepted": 1000000000},
    ]}}
    s = nyfed.parse_operations(js)
    assert s.loc["2026-12-18"] == pytest.approx(2.0)
    assert s.loc["2026-12-17"] == 0.0
    assert s.loc["2026-12-16"] == pytest.approx(9.871)


def test_load_fred_rrp_uses_nyfed(monkeypatch):
    from quant_lab import nyfed

    monkeypatch.setattr(data, "_load_fred_only", lambda *a, **k: (_ for _ in ()).throw(OSError("403")))
    monkeypatch.setattr(nyfed, "load", lambda sid, start=None: pd.Series([3.0], name=sid))
    assert data.load_fred("RRPONTSYD").iloc[0] == 3.0


H41_XML = b"""<?xml version="1.0"?>
<message:MessageGroup xmlns:message="m" xmlns:kf="k" xmlns:frb="f">
 <frb:DataSet>
  <kf:Series SERIES_NAME="RESPPA_N.WA" UNIT="Currency"><frb:Obs TIME_PERIOD="2026-12-16" OBS_VALUE="1.0"/></kf:Series>
  <kf:Series SERIES_NAME="RESPPA_N.WW" UNIT="Currency">
   <frb:Obs TIME_PERIOD="2026-12-09" OBS_VALUE="6745000"/>
   <frb:Obs TIME_PERIOD="2026-12-16" OBS_VALUE="6749700"/>
  </kf:Series>
 </frb:DataSet>
</message:MessageGroup>"""


def test_fed_h41_parse_picks_named_series():
    from quant_lab import fed_h41

    s = fed_h41.parse_xml(H41_XML, "RESPPA_N.WW")
    assert len(s) == 2 and s.loc["2026-12-16"] == 6749700


def test_load_fred_vix_falls_back_to_cboe_and_local_csv(monkeypatch, tmp_path):
    from quant_lab import free_data

    monkeypatch.setattr(data, "_load_fred_only", lambda *a, **k: (_ for _ in ()).throw(OSError("403")))

    # 1) Cboe 在线备用成功
    monkeypatch.setattr(
        free_data,
        "cboe",
        lambda sym: pd.Series(
            {"VIX": [17.39, 18.50], "VIX3M": [20.29, 21.00]}[sym],
            index=pd.to_datetime(["2026-12-18", "2026-12-21"]),
            name=sym,
        ),
    )
    s = data.load_fred("VIXCLS", start="2026-12-19")
    assert s.name == "VIXCLS" and list(s.values) == [18.50]
    s3 = data.load_fred("VXVCLS")
    assert s3.name == "VXVCLS" and s3.loc["2026-12-18"] == pytest.approx(20.29)

    # 2) Cboe 在线失败时回退到本地 vol_family.csv
    csv_path = tmp_path / "vol_family.csv"
    csv_path.write_text("DATE,VIX,VIX3M\n2026-12-17,20.38,22.01\n2026-12-18,17.39,20.29\n", encoding="utf-8")
    monkeypatch.setattr(free_data, "cboe", lambda sym: (_ for _ in ()).throw(OSError("network down")))
    s_local = data._load_cboe_vix("VIXCLS", start="2026-12-18", local_path=csv_path)
    assert s_local.name == "VIXCLS" and list(s_local.values) == [17.39]
def _load_script_module(rel_path: str, name: str):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_build_macro_long_preserves_existing_columns_on_partial_failure(monkeypatch, tmp_path):
    bml = _load_script_module("scripts/build_macro_long.py", "test_build_macro_long_mod")

    out = tmp_path / "fred_long.csv"
    out.write_text(
        "日期,VIX,高收益债利差\n2026-12-10,20.0,3.76\n2026-12-11,19.5,3.70\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(bml, "OUT", out)
    monkeypatch.setattr(bml, "SERIES", {"VIXCLS": "VIX", "BAMLH0A0HYM2": "高收益债利差"})

    def fake_load_fred(sid, start=None):
        if sid == "VIXCLS":
            return pd.Series([17.39], index=pd.to_datetime(["2026-12-18"]), name=sid)
        raise OSError("403")

    monkeypatch.setattr(data, "load_fred", fake_load_fred)
    assert bml.main() == 0
    df = pd.read_csv(out, index_col=0, parse_dates=True)
    assert "VIX" in df.columns and df.loc["2026-12-18", "VIX"] == pytest.approx(17.39)
    # 失败列不得被悄悄清空，必须保留历史值
    assert "高收益债利差" in df.columns and df.loc["2026-12-11", "高收益债利差"] == pytest.approx(3.70)


def test_fundamentals_macro_fallback_ticker_csv_contract(tmp_path):
    bf = _load_script_module("scripts/build_fundamentals.py", "test_build_fundamentals_mod")

    headed = tmp_path / "headed.csv"
    headed.write_text("ticker\naapl\nNVDA\n", encoding="utf-8")
    assert bf.tickers_from(headed) == ["AAPL", "NVDA"]

    # 兼容历史无表头单列回退文件（首行标的不得被误吞成表头）
    headerless = tmp_path / "headerless.csv"
    headerless.write_text("A\naapl\nNVDA\n", encoding="utf-8")
    assert bf.tickers_from(headerless) == ["A", "AAPL", "NVDA"]

    bad = tmp_path / "bad.csv"
    bad.write_text("foo,bar\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        bf.tickers_from(bad)
