"""6A 多空清单：综合结论只计已验证信号；个股极度恐惧不作逆向看多。"""
from scripts import sixa_report as sr


def _sig(side, status="观察"):
    return {"方向": side, "维度": "TA", "信号": "x", "状态": status}


def test_observations_alone_give_no_direction():
    many_bullish = [_sig("多")] * 8 + [_sig("空")] * 3
    assert sr.verified_lean(many_bullish) == "无验证信号"


def test_verified_signals_decide_direction():
    assert sr.verified_lean([_sig("多", "已验证"), _sig("空")] + [_sig("空")] * 5) == "偏多"
    assert sr.verified_lean([_sig("空", "已验证")]) == "偏空"
    assert sr.verified_lean([_sig("多", "已验证"), _sig("空", "已验证")]) == "多空分歧"


def test_stock_extreme_fear_is_not_bullish():
    S = []
    sr.sa_block("XYZ", S, {"fg": 10}, cutoff="2000-01-01", w3={}, news={})
    fear = [x for x in S if x["维度"] == "SA" and "恐惧贪婪" in x["信号"]]
    assert fear and all(x["方向"] == "中" for x in fear)


def test_risk_block_marks_tested_risk_controls():
    import numpy as np
    import pandas as pd

    idx = pd.bdate_range("2025-01-01", periods=260)
    close = pd.Series(np.linspace(100, 80, len(idx)), index=idx)
    d = pd.DataFrame({"Close": close, "Low": close - 1, "SMA200": close.rolling(200).mean(), "ATR14": 2.0})
    S = []
    out = sr.risk_block(d, S)
    assert out["风控·200日线"] == "下方"
    assert out["风控·2倍ATR止损"] == round(80 - 4.0, 2)
    assert all(x["方向"] == "中" and x["状态"] == "风控有效" for x in S)
    assert sr.verified_lean(S) == "无验证信号"  # 风控不构成方向


def test_flow_and_darkpool_are_descriptive_only():
    S = []
    sr.flow_context({"近15个有数据交易日大单净买(百万美元)": 258.6, "当日大单净买估算(百万美元)": -59.9}, S)
    sr.sa_block("XYZ", S, {"fg": 50, "dp_dir": "偏多"}, cutoff="2000-01-01", w3={}, news={})
    assert S and all(x["方向"] == "中" for x in S if x["维度"] in ("MA",) or "FINRA" in x["信号"])


def test_new_indicators_are_computed_and_shown_without_votes():
    import numpy as np
    import pandas as pd
    from scripts import tech_report as tr

    idx = pd.bdate_range("2024-01-01", periods=300)
    close = pd.Series(100 + np.arange(300) * 0.5, index=idx)  # 稳定上涨
    df = pd.DataFrame({"Open": close, "High": close + 1, "Low": close - 1, "Close": close, "Volume": 1e6})
    d = tr.indicators(df)
    last = d.iloc[-1]
    assert last["ADX14"] > 25 and last["PDI14"] > last["MDI14"]
    assert last["FROM_52W_HIGH"] <= 0 and last["EMA9"] > last["EMA21"]
    out = sr.extra_indicators(last)
    assert out["趋势强度（观察）"] == "趋势明显，多头占优"
