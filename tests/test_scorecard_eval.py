import numpy as np
import pandas as pd
import pytest

from quant_lab import scorecard_eval as se

DAYS = pd.bdate_range("2026-01-01", periods=400)


def sig(model, rows):
    return pd.DataFrame([{"日期": DAYS[i], "代码": t, "方向": d, "模型": model, "状态": "观察"} for i, t, d in rows])


def pool(o, dollar=1e9):
    return se.Pool(o, pd.DataFrame(dollar, index=o.index, columns=o.columns), o.index, min_names=1)


def test_repeated_daily_signal_counts_once_per_holding_period():
    s = se.dedupe(sig("X", [(i, "AAA", "多") for i in range(45)]), DAYS, 20)
    assert list(s["i"]) == [1, 21, 41]


def test_direction_change_is_new_bet_and_neutral_ignored():
    s = se.dedupe(sig("X", [(0, "AAA", "多"), (3, "AAA", "空"), (4, "AAA", "空"), (5, "BBB", "中性")]), DAYS, 20)
    assert list(s["d"]) == [1, -1]


def test_holding_period_matches_model():
    assert se.hold_days("价值因子") == se.hold_days("统一模型") == se.hold_days("大师-林奇") == 126
    assert se.hold_days("海龟") == 20


def test_next_open_entry_both_benchmarks_and_cost():
    o = pd.DataFrame(100.0, index=DAYS, columns=["SPY", "AAA", "BBB"])
    o.loc[DAYS[51]:, "AAA"], o.loc[DAYS[51]:, "SPY"] = 110.0, 105.0
    r = se.evaluate(sig("X", [(30, "AAA", "多")]), o, pool(o[["AAA", "BBB"]])).iloc[0]   # 入场 31，离场 51
    assert r["到期"] and r["比SPY"] == pytest.approx(.10 - .05 - .002) and r["比等权"] == pytest.approx(.10 - .05 - .002)
    short = se.evaluate(sig("X", [(30, "AAA", "空")]), o, pool(o[["AAA", "BBB"]])).iloc[0]
    assert short["比SPY"] == pytest.approx(-.05 - .002)


def test_unfinished_signal_is_not_scored():
    o = pd.DataFrame(100.0, index=DAYS, columns=["SPY", "AAA"])
    r = se.evaluate(sig("价值因子", [(390, "AAA", "多")]), o, pool(o[["AAA"]]))
    out = se.summarize(r)
    assert (out["n"], out["n_live"], out["status"]) == (0, 1, "样本不足")


def test_pool_uses_only_liquidity_known_before_entry():
    o = pd.DataFrame({"A": 100.0, "B": 100.0}, index=DAYS)
    o.loc[DAYS[60]:, "B"] = 200.0
    dv = pd.DataFrame({"A": 1e9, "B": 0.0}, index=DAYS)
    dv.loc[DAYS[50]:, "B"] = 1e12                      # 入场当天才放量，不能提前知道
    assert se.Pool(o, dv, DAYS, min_names=1).ret(50, 65) == pytest.approx(0)


def test_many_stocks_in_one_window_cannot_trigger_demotion():
    rng = np.random.default_rng(0)
    rows = pd.DataFrame({"模型": "X", "窗口": 0, "到期": True, "比SPY": -.05, "比等权": rng.normal(-.05, .01, 900)})
    assert se.summarize(rows)["status"] == "样本不足"
    many = pd.concat([rows.head(5).assign(窗口=k, 比等权=-.05 + .002 * (k % 3)) for k in range(8)])
    assert se.summarize(many)["status"] == "自动降级"
    good = many.assign(比等权=-many["比等权"], 比SPY=.05)
    assert se.summarize(good)["status"] == "跟踪中"      # 只有 8 个窗口，不能升级
    good12 = pd.concat([good, good.assign(窗口=good["窗口"] + 8)])
    assert se.summarize(good12)["status"] == "待升级"
    assert se.summarize(good12.assign(比SPY=-.01))["status"] == "跟踪中"


def test_index_uses_absolute_return():
    o = pd.DataFrame(100.0, index=DAYS, columns=["SPY", "AAA"])
    o.loc[DAYS[51]:, "SPY"] = 110.0
    r = se.evaluate(sig("X", [(30, "SPY", "多")]), o, pool(o[["AAA"]])).iloc[0]
    assert r["比SPY"] == r["比等权"] == pytest.approx(.098)


def test_delisted_loss_is_kept_but_stale_data_waits():
    o = pd.DataFrame(100.0, index=DAYS, columns=["SPY", "DEAD", "LATE", "A"])
    o.loc[DAYS[50]:, "DEAD"] = 20.0
    o.loc[DAYS[60]:, "DEAD"] = np.nan                 # 退市：最后价 20
    o.loc[DAYS[397]:, "LATE"] = np.nan                # 只是还没更新
    p = pool(o[["DEAD", "LATE", "A"]])
    r = se.evaluate(sig("价值因子", [(30, "DEAD", "多")]), o, p).iloc[0]
    assert r["到期"] and r["比SPY"] == pytest.approx(-.80 - .002)
    assert p.ret(31, 157) == pytest.approx(-.80 / 3)
    assert se.evaluate(sig("X", [(379, "LATE", "多")]), o, p).empty is True
