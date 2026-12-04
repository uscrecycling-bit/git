import numpy as np
import pandas as pd

from quant_lab import free_data as fd


def _rows():
    out = []
    for i, d in enumerate(pd.date_range("2020-01-07", periods=60, freq="W-TUE")):
        out.append({"report_date_as_yyyy_mm_dd": f"{d:%Y-%m-%d}T00:00:00.000", "open_interest_all": "1000",
                    "dealer_positions_long_all": "300", "dealer_positions_short_all": "200",
                    "asset_mgr_positions_long": str(500 + i), "asset_mgr_positions_short": "100",
                    "asset_mgr_positions_long_spread_x": "9",
                    "lev_money_positions_long": "100", "lev_money_positions_short": str(300 + i)})
    return out


def test_cot_parse_net_and_lag():
    rows = _rows()
    reports = pd.DatetimeIndex([r["report_date_as_yyyy_mm_dd"] for r in rows])
    releases = pd.Series(reports + pd.Timedelta(days=3), index=reports)
    d = fd.cot_parse(rows, releases)
    assert d["资管净持仓"].iloc[0] == 400
    assert d["杠杆基金净持仓"].iloc[0] == -200
    assert np.isclose(d["交易商净占比"].iloc[0], 0.1)
    assert (d["可用日"] - d.index == pd.Timedelta(days=3)).all()  # 周二数据，周五可用


def test_cot_release_calendar_handles_holiday_and_shutdown():
    dates = ["2020-01-07", "2025-09-30", "2026-06-16"]
    rows = [{"report_date_as_yyyy_mm_dd": day, "open_interest_all": "100"} for day in dates]
    available = fd.cot_parse(rows)["可用日"]
    assert pd.isna(available.iloc[0])
    assert available.iloc[1] == pd.Timestamp("2025-11-19")
    assert available.iloc[2] == pd.Timestamp("2026-06-22")
    sessions = pd.DatetimeIndex(["2026-06-18", "2026-06-22", "2026-06-23"])
    assert sessions[sessions.searchsorted(available.iloc[2], side="right")] == pd.Timestamp("2026-06-23")


def test_pct_rank_no_future():
    s = pd.Series(np.arange(100, dtype=float))
    a = fd.pct_rank_trailing(s, 60)
    s2 = s.copy(); s2.iloc[80:] = -1e9
    b = fd.pct_rank_trailing(s2, 60)
    assert a.iloc[:80].equals(b.iloc[:80])
