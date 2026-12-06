import numpy as np
import pandas as pd

from quant_lab import sbi


def test_rating_uses_only_past_and_maps_seven_levels():
    x = pd.Series(np.arange(300, dtype=float), index=pd.bdate_range("2020-01-01", periods=300))
    pct = sbi.rolling_pct(x, window=200, min_obs=120)
    assert pct.iloc[:119].isna().all()
    assert pct.iloc[-1] > 0.95  # 一直创新高 → 极度看多
    assert sbi.label(sbi.to_score(pct).iloc[-1]) == "极度看多"
    y = pd.concat([x, pd.Series([-1.0], index=[x.index[-1] + pd.offsets.BDay()])])
    assert sbi.label(sbi.to_score(sbi.rolling_pct(y, 200, 120)).iloc[-1]) == "极度看空"


def test_backtest_levels_non_overlapping():
    idx = pd.bdate_range("2020-01-01", periods=200)
    s = pd.DataFrame({"Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.0}, index=idx)
    score = pd.Series(0.0, index=idx)
    bt = sbi.backtest_levels(score, s, horizons=(20,))
    assert bt["样本"].iloc[0] <= 200 // 20 and bt["档位"].iloc[0] == "中性"
