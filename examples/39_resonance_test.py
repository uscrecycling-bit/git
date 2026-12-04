"""按已登记的共振计数检验 SPY 后续收益与回撤。"""
from __future__ import annotations

import os
import sys
from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import alpaca_data, backtest_utils, free_data, pro_model, resonance  # noqa: E402
from quant_lab.data import load_fred  # noqa: E402

DISCOVERY_START = pd.Timestamp("2010-01-01")
SPLIT = pd.Timestamp("2018-01-01")
FEE = 0.001


def forward_labels(opening: pd.Series, close: pd.Series, horizon: int) -> pd.DataFrame:
    """从 t+1 开盘持有至 t+H+1 开盘，回撤为期间价格路径的峰谷跌幅。"""
    days = opening.index
    o = opening.where(np.isfinite(opening) & opening.gt(0))
    c = close.reindex(days)
    c = c.where(np.isfinite(c) & c.gt(0))
    entry, exit_price = o.shift(-1), o.shift(-(horizon + 1))
    available = entry.notna() & exit_price.notna()
    labels = pd.DataFrame({"entry": days.to_series().shift(-1).where(available),
                           "exit": days.to_series().shift(-(horizon + 1)).where(available),
                           "net_return": exit_price / entry * (1 - FEE) / (1 + FEE) - 1,
                           "drawdown": np.nan})
    n = len(days) - horizon - 1
    if n > 0:
        closes = sliding_window_view(c.to_numpy(), horizon)[1:n + 1]
        path = np.column_stack([entry.iloc[:n], closes, exit_price.iloc[:n]])
        peaks = np.maximum.accumulate(path, axis=1)
        labels.loc[days[:n], "drawdown"] = np.min(path / peaks - 1, axis=1)
    return labels


def periods(labels: pd.DataFrame) -> dict[str, pd.Series]:
    entry, exit_date = labels["entry"], labels["exit"]
    return {"发现期": entry.ge(DISCOVERY_START) & exit_date.lt(SPLIT),
            "验证期": entry.ge(SPLIT) & exit_date.notna()}


def released_cot(reports: pd.DataFrame) -> pd.DataFrame:
    """在共振模块计算滚动排名前剔除无可用日的记录，按可用日稳定排序。"""
    release = "可用日_推算" if "可用日_推算" in reports else "可用日"
    return reports.dropna(subset=[release, "杠杆基金净占比"]).sort_values(release, kind="stable")


def contrast(values: pd.Series, high: pd.Series, low: pd.Series, horizon: int) -> tuple[float, float]:
    """净差和 Newey–West t。非组内日期保留在时间轴上。"""
    good = values.notna()
    high, low = high & good, low & good
    a, b = values.loc[high].mean(), values.loc[low].mean()
    delta = a - b
    if min(high.sum(), low.sum()) < 3:
        return delta, np.nan
    residual = pd.Series(0.0, index=values.index)
    residual.loc[high] = (values.loc[high] - a) / high.mean()
    residual.loc[low] = -(values.loc[low] - b) / low.mean()
    return delta, backtest_utils.newey_west_t(delta + residual, horizon)


def report_groups(labels: pd.DataFrame, votes: pd.Series, trend: pd.Series, horizon: int,
                  *, risk: bool = False) -> None:
    if risk:
        drawdown = labels["drawdown"]
        # 90/100 - 1 can round slightly above -0.10, but a 10% loss counts.
        values = drawdown.le(-0.10 + 1e-12).astype(float).where(drawdown.notna())
        groups = {str(i): votes.eq(i) for i in range(5)}
        high, low = votes.ge(3), votes.le(1)
    else:
        values = labels["net_return"]
        groups = {"0–1": votes.le(1), "2": votes.eq(2), "3": votes.eq(3), "4+": votes.ge(4)}
        high, low = votes.ge(4), votes.le(1)
    print(f"\n{'触及 −10% 峰谷回撤概率' if risk else '双边扣费后的 SPY 收益'} | {horizon} 个交易日")
    for name, period in periods(labels).items():
        # 两个时期分别推断，不把分界之外的时间轴并进本期的 HAC 计算。
        window = labels.index < SPLIT if name == "发现期" else (labels.index >= SPLIT) | labels["entry"].ge(SPLIT)
        sample = values.where(period).loc[window]
        print(f"  {name}")
        estimates = []
        for group, mask in groups.items():
            y = sample.loc[mask.reindex(sample.index)].dropna()
            estimates.append(y.mean())
            print(f"    {group:>3} 票 | n={len(y):4d} | {'样本不足' if y.empty else f'{y.mean():+.2%}'}")
        delta, t = contrast(sample, high.reindex(sample.index), low.reindex(sample.index), horizon)
        if np.isfinite(delta):
            p = erfc(abs(t) / sqrt(2))
            label = "3–4 对 0–1" if risk else "4+ 对 0–1"
            print(f"    {label} | 差 {100 * delta:+.2f} 个百分点 | HAC t={t:+.2f} | 近似双侧 p={p:.4f}")
        if np.isfinite(estimates).all():
            rising = all(b > a for a, b in zip(estimates, estimates[1:]))
            print("    样本均值逐档升高" if rising else "    样本均值未逐档升高")
        else:
            print("    有空档，无法判断是否逐档升高")
        if name == "验证期":
            for value, description in ((1, "SPY 在 200 日线上"), (0, "SPY 在 200 日线下或持平")):
                same_trend = trend.reindex(sample.index).eq(value)
                a = high.reindex(sample.index) & same_trend
                b = low.reindex(sample.index) & same_trend
                effect, t = contrast(sample, a, b, horizon)
                n_high, n_low = (mask & sample.notna() for mask in (a, b))
                print(f"    同趋势 {description} | 高组 {n_high.sum()} 日 / 低组 {n_low.sum()} 日 | "
                      f"差 {100 * effect:+.2f} 个百分点（HAC t={t:+.2f}）")


def main() -> None:
    # SPY 是 ETF，没有成分股幸存者偏差；只用 Alpaca（2016 起）会让发现期只剩约 1 年。
    # 因此本检验用 alpaca_spliced：2016 起 Alpaca SIP，之前雅虎按比例衔接（Claude 审查修改，结果里注明）。
    os.environ["PRICE_SOURCE"] = os.getenv("RESONANCE_PRICE_SOURCE", "alpaca_spliced")
    cache = os.getenv("PRICE_CACHE")
    if not alpaca_data.has_keys() and not (cache and Path(cache).is_file()):
        raise SystemExit("需要 Alpaca SIP 授权或已验证的单源 PRICE_CACHE。")
    today = pd.Timestamp.now(tz=alpaca_data.NY).strftime("%Y-%m-%d")
    panel = pro_model.download_prices(["SPY"], "2008-01-01", end=today)
    if "SPY" not in panel["Close"]:
        raise SystemExit("Alpaca 行情没有可用的 SPY 日线。")
    spy = panel["Close"].loc[panel["Close"].index < pd.Timestamp(today), "SPY"].sort_index()
    if spy.dropna().empty:
        raise SystemExit("Alpaca 行情没有完整的 SPY 日线。")
    opening = panel["Open"]["SPY"].reindex(spy.index)
    macro_start = "2009-01-01"
    vix = load_fred("VIXCLS", macro_start)
    vix3m = load_fred("VXVCLS", macro_start)
    cot = free_data.cot_tff("ES", "2006-01-01")
    if cot.empty or "杠杆基金净占比" not in cot:
        raise SystemExit("CFTC ES 杠杆基金历史缺失，无法评价完整的六项共振。")
    cot = released_cot(cot)
    liquidity = free_data.liquidity(macro_start)["净流动性"]
    credit = free_data.credit_rates(macro_start)["Baa利差"]  # ICE 高收益利差在 FRED 只剩近 3 年，改用 1986 起的 Baa−10 年利差
    signals = resonance.signals(spy, vix, vix3m, cot, liquidity, credit)
    valid = spy.notna() & vix.reindex(spy.index).ffill().notna() & vix3m.reindex(spy.index).ffill().notna()
    signals = signals.where(valid)
    print(f"共振规则检验 | {os.environ['PRICE_SOURCE']} | SPY {spy.index.min():%Y-%m-%d} 至 {spy.index.max():%Y-%m-%d}")
    print(f"发现期名义 2010–2017，验证期 2018 起。实际覆盖受 Alpaca 首日及信号预热限制。"
          f"完整看多计数 {signals['看多共振'].count()} 日，完整风险计数 {signals['风险共振'].count()} 日。")
    print(f"COT 纳入 {len(cot)} 份，官方日期 {cot['可用日'].notna().sum()} 份，其余日期用仓库的估计。")
    labels = {horizon: forward_labels(opening, spy, horizon) for horizon in (20, 60)}
    trend = signals["B1趋势"]
    for horizon, outcomes in labels.items():
        report_groups(outcomes, signals["看多共振"], trend, horizon)
    report_groups(labels[60], signals["风险共振"], trend, 60, risk=True)
    print("状态：观察。实测样本与两期方向经独立复核后，再决定是否计分。")


if __name__ == "__main__":
    main()
