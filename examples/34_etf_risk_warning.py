"""学习 W3Data/Megapro 公开说明里的一条规则（我们自己的实现，不是对方代码）：
"热门 ETF 按价格表现和资金流向排名；市场上涨或接近高点时，反向 ETF / VIX 类 ETF 进入榜单 = 风险警示。"

我们的实现：
  ETF 池：大盘、行业、主题、债券、黄金，以及反向 ETF（SH、PSQ、DOG、SDS、QID、SQQQ、SPXU）和 VIX 类（VXX、VIXY、UVXY）
  每天排名分 = 0.5×20 日涨幅分位 + 0.5×20 日资金流（Chaikin Money Flow）分位，取前 10 名
  警示：前 10 名里有反向或 VIX 类 ETF，且 SPY 离 52 周高点 3% 以内（或在 50 日线上方 = 上涨中）
检验：警示日与同一大盘条件下无警示的日期比较。收益与下跌幅度从下一开盘开始计算，
记录 20/60 个交易日完整窗口，按退出日期隔离发现期与验证期。只用 Alpaca SIP 日线。
"""
from __future__ import annotations

import os
import sys
from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import alpaca_data, backtest_utils, pro_model as pm  # noqa: E402

SPLIT = pd.Timestamp("2018-01-01")
RISK = ["SH", "PSQ", "DOG", "SDS", "QID", "SQQQ", "SPXU", "VXX", "VIXY", "UVXY"]
OTHER = ["SPY", "QQQ", "IWM", "DIA", "XLK", "XLF", "XLV", "XLY", "XLP", "XLE", "XLI", "XLB", "XLU", "XLRE", "XLC",
         "SMH", "IGV", "XBI", "ITA", "GDX", "KRE", "XHB", "TAN", "ARKK", "TLT", "IEF", "GLD", "SLV", "USO", "EEM", "EFA"]


def rank_etfs(px: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """按已有涨幅和成交量代理公式排名。缺数据时，榜单状态保留为缺失。"""
    h, l, c, v = (px[k] for k in ("High", "Low", "Close", "Volume"))
    r20 = c / c.shift(20) - 1
    mfm = ((c - l) - (h - c)) / (h - l).replace(0, np.nan)
    cmf = (mfm * v).rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)
    valid = c.notna() & c.shift(60).notna() & np.isfinite(r20) & np.isfinite(cmf)
    score = 0.5 * r20.where(valid).rank(axis=1, pct=True) + 0.5 * cmf.where(valid).rank(axis=1, pct=True)
    # 固定同分处理，避免输入列顺序改变榜单；当日不足十只有效标的时不判断。
    top = score.sort_index(axis=1).rank(axis=1, ascending=False, method="first").le(10)
    risk_names = score.columns.intersection(RISK)
    ready = score.notna().sum(axis=1).ge(10) & valid[risk_names].any(axis=1)
    return top.where(ready, axis=0).astype("boolean")


def market_conditions(spy: pd.Series) -> dict[str, pd.Series]:
    hi = spy.rolling(252, min_periods=200).max()
    ma = spy.rolling(50).mean()
    return {"全体": spy.notna(), "近期高点": spy.ge(0.97 * hi), "上涨环境": spy.gt(ma)}


def forward_outcomes(opening: pd.Series, low: pd.Series, horizon: int, drawdown: float) -> pd.DataFrame:
    """t+1 开盘至 t+H+1 开盘持有，最小价计入持有期内日低及退出开盘价。"""
    opening = opening.where(np.isfinite(opening) & opening.gt(0))
    low = low.reindex(opening.index)
    low = low.where(np.isfinite(low) & low.gt(0))
    entry = opening.shift(-1)
    terminal = opening.shift(-(horizon + 1))
    worst = low.rolling(horizon).min().shift(-horizon).clip(upper=terminal)
    ready = entry.notna() & terminal.notna() & worst.notna()
    return pd.DataFrame({"return": (terminal / entry - 1).where(ready),
                         "decline": worst.le(entry * (1 - drawdown)).astype(float).where(ready),
                         "exit": opening.index.to_series().shift(-(horizon + 1)).where(ready)})


def compare(outcomes: pd.DataFrame, risk_count: pd.Series, condition: pd.Series, minimum: int, horizon: int):
    """同一大盘状态中比较有无警示，并保留交易日间距计算 HAC t。"""
    count = risk_count.reindex(outcomes.index)
    eligible = condition.reindex(outcomes.index, fill_value=False) & count.notna() & outcomes["exit"].notna()
    alert = eligible & count.ge(minimum)
    control = eligible & count.lt(minimum)
    n_alert, n_control = int(alert.sum()), int(control.sum())
    alert_avg, control_avg = outcomes.loc[alert, ["return", "decline"]].mean(), outcomes.loc[control, ["return", "decline"]].mean()
    delta = alert_avg["decline"] - control_avg["decline"]
    t = np.nan
    if min(n_alert, n_control) >= 10:
        influence = pd.Series(0.0, index=outcomes.index)
        influence.loc[alert] = (outcomes.loc[alert, "decline"] - alert_avg["decline"]) / alert.mean()
        influence.loc[control] = -(outcomes.loc[control, "decline"] - control_avg["decline"]) / control.mean()
        t = backtest_utils.newey_west_t(delta + influence, horizon)
    return n_alert, n_control, alert_avg, control_avg, t


def main() -> None:
    os.environ["PRICE_SOURCE"] = "alpaca"
    cache = os.getenv("PRICE_CACHE")
    if not alpaca_data.has_keys() and not (cache and Path(cache).is_file()):
        raise SystemExit("需要 Alpaca SIP 授权或已验证的单源 PRICE_CACHE。")
    today = pd.Timestamp.now(tz=alpaca_data.NY).strftime("%Y-%m-%d")
    raw = pm.download_prices(RISK + OTHER, "2016-01-04", end=today)
    px = {key: frame.loc[frame.index < pd.Timestamp(today)] for key, frame in raw.items()}
    if "SPY" not in px["Close"] or px["Close"]["SPY"].dropna().empty:
        raise SystemExit("Alpaca 行情没有可用的 SPY 日线。")
    top = rank_etfs(px)
    risk_count = top[top.columns.intersection(RISK)].sum(axis=1, min_count=1)
    spy = px["Close"]["SPY"]
    conditions = market_conditions(spy)
    rules = [("近期高点", 1), ("全体", 1), ("上涨环境", 1), ("近期高点", 2)]
    print("W3Data ETF 风险预警（Alpaca SIP，2016 起）")
    print("主检验：SPY 近期高点中，至少一只反向或 VIX ETF 上榜，之后 20 日跌幅达到 5% 的概率增量。")
    print("对照：同一市场条件下无对应预警的日期；重叠窗口用 Newey–West 处理。")
    for horizon, drawdown in ((20, 0.05), (60, 0.10)):
        outcomes = forward_outcomes(px["Open"]["SPY"], px["Low"]["SPY"], horizon, drawdown)
        phases = {"发现": outcomes.loc[outcomes.index < SPLIT].where(outcomes["exit"] < SPLIT),
                  "验证": outcomes.loc[outcomes.index >= SPLIT]}
        for environment, minimum in rules:
            for phase, period in phases.items():
                n, m, event, base, t = compare(period, risk_count, conditions[environment], minimum, horizon)
                title = f"{phase} {environment} ≥{minimum}只 / {horizon}日（警示 {n} 天、对照 {m} 天）"
                if not n or not m:
                    print(f"{title}：样本不足")
                    continue
                change = event["decline"] - base["decline"]
                p_value = erfc(abs(t) / sqrt(2))
                print(f"{title}：触及 −{drawdown:.0%} {event['decline']:.1%} / {base['decline']:.1%}，"
                      f"增量 {100 * change:+.1f} 个百分点（HAC t={t:+.2f}，近似 p={p_value:.4f}）；"
                      f"期末收益 {event['return']:+.2%} / {base['return']:+.2%}")
    print("状态：观察。ETF 池为提前固定的研究清单；费用与仓位策略需另行验证。")


if __name__ == "__main__":
    main()
