"""事件研究、SEC 解析、信号推送的测试。不需要联网。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant_lab import event_study as es  # noqa: E402
from quant_lab import notify, sec_edgar  # noqa: E402

FIX = Path(__file__).parent / "fixtures"


def random_walk(n=3000, seed=1, drift=0.0004):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-01", periods=n)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(drift, 0.01, n))), index=idx)


# ---------- 事件研究 ----------

def test_moon_events_spacing():
    ev = es.moon_events("2020-01-01", "2020-12-31", "full")
    gaps = np.diff(ev.values).astype("timedelta64[D]").astype(int)
    assert len(ev) in (12, 13) and gaps.min() >= 29 and gaps.max() <= 30
    assert pd.Timestamp("2020-01-10") in ev or pd.Timestamp("2020-01-11") in ev  # 2020-01-10 满月


def test_dense_events_do_not_create_fake_significance():
    """每月一次的事件 + ±10 天窗口几乎覆盖全部日子，随机数据里不应出现显著结果。
    （修复前，SPY 真实数据上满月的 t 值算出了 −23，是方法错误造成的假象。）"""
    for seed in range(5):
        close = random_walk(n=6000, seed=seed)
        moons = es.moon_events(close.index[0], close.index[-1], "full")
        t = es.event_study(close, moons, window=10)
        assert abs(t["CAR_t值"].iloc[-1]) < 4
        assert es.placebo_test(close, moons, window=10, n_trials=100)["p值"] > 0.01


def test_weekend_events_are_kept():
    idx = pd.bdate_range("2024-01-01", periods=10)
    pos = es.align_to_trading_days([pd.Timestamp("2024-01-06")], idx)  # 周六
    assert idx[pos[0]] == pd.Timestamp("2024-01-08")


def test_random_events_not_significant_but_planted_one_is():
    # 注意：换成 seed=1 时，纯随机数据里月相的 p 值会是 0.02，"看起来显著"。
    # 这正说明只测一次、只看一个 p 值很容易被运气骗到。
    close = random_walk(seed=0)
    moons = es.moon_events(close.index[0], close.index[-1], "full")
    res = es.placebo_test(close, moons, window=5, n_trials=200)
    assert res["p值"] > 0.05  # 随机游走里月相不应该有效果

    # 人为在每个事件后第 1~3 天各加 +1%
    planted = close.pct_change().fillna(0)
    pos = es.align_to_trading_days(moons, planted.index)
    for k in (1, 2, 3):
        p = pos + k
        planted.iloc[p[p < len(planted)]] += 0.01
    close2 = 100 * (1 + planted).cumprod()
    table = es.event_study(close2, moons, window=5)
    assert table.loc[5, "CAR"] > 0.02 and table.loc[5, "CAR_t值"] > 3
    assert es.placebo_test(close2, moons, window=5, n_trials=200)["p值"] < 0.01


# ---------- SEC 解析 ----------

def test_parse_form4():
    df = sec_edgar.parse_form4((FIX / "form4_sample.xml").read_bytes())
    assert list(df["code"]) == ["P", "A", "S"]
    assert df["ticker"].iloc[0] == "ABCD"
    assert df["isOfficer"].iloc[0] and df["officerTitle"].iloc[0] == "Chief Executive Officer"
    assert df.loc[0, "shares"] == 1000 and df.loc[0, "price"] == pytest.approx(25.5)
    assert pd.isna(df.loc[1, "price"]) or df.loc[1, "price"] == 0  # 股票奖励没有价格


def test_parse_13f_units_switch():
    xml = (FIX / "13f_infotable_sample.xml").read_bytes()
    old = sec_edgar.parse_13f_infotable(xml, "2022-11-14")
    new = sec_edgar.parse_13f_infotable(xml, "2023-02-14")
    assert old["value_usd"].iloc[0] == 1_234_000      # 旧规则：千美元
    assert new["value_usd"].iloc[0] == 1_234          # 新规则：美元
    assert old["voteSole"].iloc[0] == 500             # 原脚本这一栏永远是 0


def test_insider_factor_uses_filing_date_and_ignores_awards():
    trades = pd.DataFrame({
        "ownerCik": [1, 2, 3, 4],
        "code": ["P", "P", "A", "S"],
        "filingDate": pd.to_datetime(["2024-03-04", "2024-03-05", "2024-03-05", "2024-03-06"]),
        "transactionDate": pd.to_datetime(["2024-03-01"] * 4),
    })
    idx = pd.bdate_range("2024-03-01", "2024-03-08")
    f = sec_edgar.insider_factor(trades, idx)
    assert f.loc["2024-03-04"] == 0   # 申报当天还不能用
    assert f.loc["2024-03-05"] == 1
    assert f.loc["2024-03-06"] == 2   # 奖励 A 不算买入
    assert f.loc["2024-03-07"] == 1   # 2 个买入 − 1 个卖出


# ---------- 推送 ----------

def test_format_signals():
    prev = pd.Series({"XLK": 0.2, "XLE": 0.2})
    curr = pd.Series({"XLK": 0.2, "XLV": 0.2})
    msgs = notify.format_signals(prev, curr, "2024-05-31")
    assert msgs == ["2024-05-31 卖出 XLE: 20% → 0%", "2024-05-31 买入 XLV: 0% → 20%"]


def test_send_requires_env_when_live(monkeypatch):
    monkeypatch.delenv("DISCORD_WEBHOOK_URL", raising=False)
    assert notify.send_discord("hi", dry_run=True)
    with pytest.raises(RuntimeError):
        notify.send_discord("hi", dry_run=False)


def test_sec_requires_user_agent(monkeypatch):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    with pytest.raises(RuntimeError):
        sec_edgar._get("https://data.sec.gov/")
