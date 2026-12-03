import numpy as np
import pandas as pd

from quant_lab import news_features as nf


def test_panels_use_only_past_news():
    days = pd.date_range("2020-01-01", "2020-06-30", freq="D")
    rows = [{"date": d, "symbol": "AAA", "n": 1, "sent": 0.5} for d in days[::3]]
    rows.append({"date": pd.Timestamp("2020-06-10"), "symbol": "AAA", "n": 4, "sent": -1.0})
    news = pd.DataFrame(rows)
    dates = pd.DatetimeIndex(["2020-06-09", "2020-06-12"])
    p = nf.panels(news, dates, ["AAA", "BBB"])
    assert p["新闻情绪5"].loc["2020-06-09", "AAA"] == 0.5          # 6/10 的坏消息还不可见
    assert p["新闻情绪5"].loc["2020-06-12", "AAA"] < 0             # 之后可见
    assert np.isnan(p["新闻情绪20"].loc["2020-06-12", "BBB"])
    assert p["新闻热度"].loc["2020-06-12", "AAA"] > 0
