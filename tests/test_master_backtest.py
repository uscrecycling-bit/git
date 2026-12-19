import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import master_backtest as mb  # noqa: E402

from quant_lab import master_screens as ms


def _data(n=320):
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2019-01-01", "2023-12-29")
    tick = [f"T{i}" for i in range(n)] + ["SPY"]
    c = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, .01, (len(idx), len(tick))), axis=0)), index=idx, columns=tick)
    o = c.shift(1).fillna(c)
    rows = []
    for i, t in enumerate(tick[:-1]):
        for y in range(2018, 2024):
            f = pd.Timestamp(f"{y}-02-15")
            q = 1 + (i % 10)
            for k, v in {"营业利润": 1e7 * q, "有息负债": 2e7, "现金": 5e6, "流动资产": 5e7, "流动负债": 3e7, "固定资产": 4e7,
                         "股东权益": 1e8 + 1e5 * i, "净利润": 8e6 * q, "F分数": i % 10, "F项数": 9, "EPS3年增速": .1 + .01 * (i % 20), "股数": 1e6}.items():
                rows.append({"ticker": t, "filed": f, "field": k, "value": float(v)})
    return o, c, pd.DataFrame(rows)


def test_run_end_to_end():
    o, c, fund = _data()
    mem = pd.DataFrame({"set": [set(c.columns)]}, index=[pd.Timestamp("2015-01-01")])
    res, rebal, S, cover = mb.run(o, c, c, fund, mem, {})
    assert res and set(ms.MASTERS) <= {k[1] for k in res}
    df = res[(1, "格林布拉特", "大师")]
    assert (df["n"] == 20).all() and df["超额"].notna().all()
    lines, js = mb.summarize(res, o.index)
    assert any("格林布拉特" in x for x in lines) and "格林布拉特|大师|1" in js
    C, sig = mb.candidates(S, c, rebal, {}, {})
    assert len(sig) == 60


def test_no_future_fundamentals():
    # 申报日之后才可用
    fund = pd.DataFrame({"ticker": ["A"], "filed": [pd.Timestamp("2020-03-01")], "field": ["F分数"], "value": [9.0]})
    P = ms.asof(fund, pd.DatetimeIndex(["2020-02-28", "2020-03-31"]))
    assert np.isnan(P["F分数"].iloc[0, 0]) and P["F分数"].iloc[1, 0] == 9


def test_master_screens_respects_usable_session_when_present():
    fund = pd.DataFrame({"ticker": ["A"], "filed": pd.to_datetime(["2020-02-14"]),
                         "usable_from_session": pd.to_datetime(["2020-02-18"]),
                         "field": ["F分数"], "value": [8.]})
    p = ms.asof(fund, pd.DatetimeIndex(["2020-02-17", "2020-02-18"]))
    assert np.isnan(p["F分数"].iloc[0, 0])
    assert p["F分数"].iloc[1, 0] == 8.

