"""W3Data 广度振荡器的独立 SPY 方向预测实验。"""
from __future__ import annotations

import importlib
import os
import sys
from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))
from quant_lab import alpaca_data, backtest_utils, pro_model, reversal  # noqa: E402

START = "2016-01-04"
FIRST_TEST = "2020-01-01"
HOLDOUT = "2024-01-01"
HORIZON = 5
MIN_TRAIN = 252
FEATURES = {
    "趋势": ["trend"],
    "趋势+当日广度": ["trend", "breadth"],
    "趋势+当日广度+振荡器": ["trend", "breadth", "oscillator"],
}


def study_panel(prices: dict[str, pd.DataFrame], members: pd.DataFrame) -> pd.DataFrame:
    dates = prices["Close"].index.sort_values()
    spy = prices["Close"]["SPY"].reindex(dates)
    opening = prices["Open"]["SPY"].reindex(dates)
    opening = opening.where(np.isfinite(opening) & opening.gt(0))
    trend_average = spy.rolling(200).mean()
    panel = reversal.mcclellan_breadth(prices["RawClose"], members.reindex(dates, fill_value=False))
    panel["trend"] = (spy > trend_average).astype(float).where(trend_average.notna())
    # 信号日 t 收盘，t+1 开盘进入，持有五个交易间隔至 t+6 开盘。
    forward = opening.shift(-(HORIZON + 1)) / opening.shift(-1) - 1
    panel["up"] = forward.gt(0).astype(float).where(forward.notna())
    panel["label_end"] = dates.to_series().shift(-(HORIZON + 1))
    return panel


def predict(panel: pd.DataFrame) -> pd.DataFrame:
    """研究期按季度前推，留出期只使用分界前已结束的标签拟合一次。"""
    data = panel.dropna(subset=["trend", "breadth", "oscillator", "up", "label_end"])
    split = pd.Timestamp(HOLDOUT)
    discovery = data[(data.index >= FIRST_TEST) & (data.index < split) & (data["label_end"] < split)]
    windows = [(quarter.start_time, block, "研究") for quarter, block in discovery.groupby(discovery.index.to_period("Q"))]
    windows.append((split, data[data.index >= split], "留出"))

    predictions = []
    for cutoff, block, phase in windows:
        train = data[data["label_end"] < cutoff]
        if block.empty or len(train) < MIN_TRAIN or train["up"].nunique() < 2:
            continue
        out = block[["up", "coverage"]].assign(phase=phase, fit_cutoff=cutoff,
                                                last_train_exit=train["label_end"].max())
        out["训练期上涨频率"] = train["up"].mean()
        for name, columns in FEATURES.items():
            model = make_pipeline(StandardScaler(), LogisticRegression())
            model.fit(train[columns], train["up"])
            out[name] = model.predict_proba(block[columns])[:, 1]
        predictions.append(out)
    return pd.concat(predictions) if predictions else pd.DataFrame()


def report(results: pd.DataFrame) -> None:
    if results.empty:
        print("覆盖率或训练样本不足，暂无可评估预测。")
        return
    improvements = {}
    for phase, sample in results.groupby("phase", sort=False):
        y = sample["up"]
        print(f"\n{phase} {sample.index.min():%Y-%m-%d} 至 {sample.index.max():%Y-%m-%d}，"
              f"{len(y)} 个信号日，实测上涨 {y.mean():.1%}，成分覆盖中位数 {sample['coverage'].median():.1%}")
        for name in ("训练期上涨频率", *FEATURES):
            p = sample[name]
            print(f"  {name} | Brier={brier_score_loss(y, p):.5f} | log loss={log_loss(y, p, labels=[0, 1]):.5f}")
        advantage = (sample["趋势+当日广度"] - y).pow(2) - (sample["趋势+当日广度+振荡器"] - y).pow(2)
        t = backtest_utils.newey_west_t(advantage, HORIZON)
        p_value = erfc(abs(t) / sqrt(2))
        improvements[phase] = (len(y), advantage.mean(), p_value)
        print(f"  振荡器增量 Brier 改善（正为好）={advantage.mean():+.5f}，Newey–West t={t:+.2f}，"
              f"双侧近似 p={p_value:.4f}")
    _, research_gain, _ = improvements.get("研究", (0, np.nan, np.nan))
    n, holdout_gain, p = improvements.get("留出", (0, np.nan, np.nan))
    if n >= 60 and research_gain > 0 and holdout_gain > 0 and p < 0.01:
        print("两段同向且留出期达到预设统计条件，仍需独立复核。")
    else:
        print("观察：样本数、两段一致性或留出期显著性尚未达到预设条件。")


def main() -> None:
    os.environ["PRICE_SOURCE"] = "alpaca"
    cache = os.getenv("PRICE_CACHE")
    if not alpaca_data.has_keys() and not (cache and Path(cache).is_file()):
        raise SystemExit("需要 Alpaca SIP 授权或已验证的单源 PRICE_CACHE。")

    membership = importlib.import_module("18_honest_eval")
    history = membership.load_members()
    if history is None or history.empty:
        raise SystemExit("需要有日期的历史 S&P 500 成分表。")
    history = history.sort_index()
    first = max(0, history.index.searchsorted(pd.Timestamp(START), side="right") - 1)
    symbols = sorted(set().union(*history["set"].iloc[first:]) - {"SPY"})
    today = pd.Timestamp.now(tz=alpaca_data.NY).date()
    prices = pro_model.download_prices(["SPY", *symbols], START, end=str(today))
    if "SPY" not in prices["Close"]:
        raise SystemExit("Alpaca 行情没有 SPY，无法构建交易日历与标签。")
    # 请求或缓存可能包含正在形成的日线，始终只使用已完成的日期。
    prices = {key: frame.loc[frame.index < pd.Timestamp(today)] for key, frame in prices.items()}
    dates = prices["Close"].index.sort_values()
    members = membership.make_mask(history)(dates, symbols).shift(1, fill_value=False)
    members.loc[members.index > history.index.max()] = False
    print(f"SPY 方向预测 | Alpaca SIP | 历史成分表截至 {history.index.max():%Y-%m-%d}")
    print(f"持有 {HORIZON} 个交易日；研究期 {FIRST_TEST} 起；留出期 {HOLDOUT} 起，冻结拟合参数。")
    panel = study_panel(prices, members)
    observed = panel["coverage"].dropna()
    print(f"成分有效日期 {len(observed)}，达到 90% 覆盖的日期 {observed.ge(0.90).sum()}。")
    report(predict(panel))


if __name__ == "__main__":
    main()
