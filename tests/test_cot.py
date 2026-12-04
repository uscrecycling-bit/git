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
    d = fd.cot_parse(_rows())
    assert d["资管净持仓"].iloc[0] == 400
    assert d["杠杆基金净持仓"].iloc[0] == -200
    assert np.isclose(d["交易商净占比"].iloc[0], 0.1)
    lag = d["可用日"] - d.index
    assert (lag >= pd.Timedelta(days=3)).all()  # 周二数据，最早周五可用
    assert d.loc["2020-01-07", "可用日"] == pd.Timestamp("2020-01-10")  # 普通周：周五
    assert d.loc["2020-11-24", "可用日"] == pd.Timestamp("2020-11-30")  # 感恩节周：顺延到周一


def test_pct_rank_no_future():
    s = pd.Series(np.arange(100, dtype=float))
    a = fd.pct_rank_trailing(s, 60)
    s2 = s.copy(); s2.iloc[80:] = -1e9
    b = fd.pct_rank_trailing(s2, 60)
    assert a.iloc[:80].equals(b.iloc[:80])
