"""Full-universe SQRC-FG event study with dated inputs and market-state groups."""
from __future__ import annotations

from math import erfc, sqrt

import numpy as np
import pandas as pd

from quant_lab.backtest_utils import newey_west_t, split_cohorts

CLASSES = {
    "价格": ("动量", "强度", "RSI"),
    "成交": ("广度",),
    "期权": ("PutCall", "恐慌溢价"),
    "空头": ("卖空压力",),
    "相对": ("避险", "风险偏好"),
}
HORIZONS = (5, 20, 60)
SPLIT = pd.Timestamp("2022-01-01")
COST = 0.001


def point_in_time_score(raw: pd.DataFrame, *, min_history: int = 120) -> pd.Series:
    """Match Stock Dashboard V1.1: 504-session z-score, 5 category means, >=5 items.

    The rolling mean/std includes the current close, as the live dashboard does.
    """
    return point_in_time_scores(raw, min_history=min_history)["SQRC-FG V1.1"]


def point_in_time_scores(raw: pd.DataFrame, *, min_history: int = 120) -> dict[str, pd.Series]:
    """Compute full and one-item-out scores after normalizing each item only once."""
    mean = raw.rolling(504, min_periods=min_history).mean()
    std = raw.rolling(504, min_periods=min_history).std()
    z = (raw - mean) / std.replace(0, np.nan)
    z = z.mask(std.eq(0) & raw.eq(mean), 0)
    parts = (z.clip(-2.5, 2.5) / 5 + 0.5) * 100

    def combine(omit: str | None = None) -> pd.Series:
        category_scores = []
        for columns in CLASSES.values():
            available = [c for c in columns if c in parts and c != omit]
            if available:
                category_scores.append(parts[available].mean(axis=1))
        score = pd.concat(category_scores, axis=1).mean(axis=1)
        count = raw.drop(columns=[omit], errors="ignore").notna().sum(axis=1)
        return score.where(count >= 5)

    result = {"SQRC-FG V1.1": combine()}
    result.update({f"去掉{name}": combine(name) for name in raw.columns if raw[name].notna().any()})
    return result


def raw_price_components(close: pd.Series, high: pd.Series, low: pd.Series,
                         volume: pd.Series, spy: pd.Series, tlt: pd.Series) -> pd.DataFrame:
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / 14).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / 14).mean()
    rsi = 100 - 100 / (1 + up / down.replace(0, np.nan))
    raw = {
        "动量": close / close.rolling(125).mean() - 1,
        "强度": (close - close.rolling(252).min()) /
                (close.rolling(252).max() - close.rolling(252).min()).replace(0, np.nan),
        "RSI": rsi,
        "广度": volume.where(delta > 0, 0).rolling(20).sum() / volume.rolling(20).sum(),
        "避险": close.pct_change(20) - tlt.reindex(close.index).pct_change(20),
        "风险偏好": close.pct_change(20) - spy.reindex(close.index).pct_change(20),
    }
    return pd.DataFrame(raw, index=close.index)


def add_optional_components(raw: pd.DataFrame, option: pd.DataFrame | None,
                            short_ratio: pd.Series | None) -> pd.DataFrame:
    """Join dated close-of-day inputs conservatively from the previous session."""
    out = raw.copy()
    idx = out.index
    if option is not None and not option.empty:
        option = option.reindex(idx).shift(1)
        if "pc_volume" in option:
            out["PutCall"] = -option["pc_volume"].rolling(5, min_periods=3).mean()
        if "atm_iv" in option:
            iv = option["atm_iv"]
            out["恐慌溢价"] = -(iv / iv.rolling(50, min_periods=20).mean())
    if short_ratio is not None:
        ratio = short_ratio.reindex(idx).shift(1)
        out["卖空压力"] = -ratio.rolling(5, min_periods=3).mean()
    return out


def fear_events(score: pd.Series) -> tuple[pd.Series, pd.Series]:
    """One greed event per >=75 zone; one confirmed fear event per <=25 zone."""
    finite = score.notna()
    low_zone = score.le(25) & finite
    zone_id = (~low_zone).cumsum()
    confirmed = low_zone & score.sub(score.shift(3)).ge(5)
    fear = confirmed & confirmed.groupby(zone_id).cumsum().eq(1)
    greed = score.ge(75) & ~score.shift().ge(75).fillna(False)
    return fear, greed


def hurst_type(close: pd.Series, n: int = 252) -> tuple[float, str]:
    p = np.log(pd.to_numeric(close.tail(n), errors="coerce").where(lambda x: x > 0).dropna())
    if len(p) < 120:
        return np.nan, "未知"
    lags = np.arange(2, 21)
    tau = np.array([np.std(p.values[lag:] - p.values[:-lag]) for lag in lags])
    if not np.isfinite(tau).all() or tau.min() <= 0:
        return np.nan, "未知"
    h = float(np.polyfit(np.log(lags), np.log(tau), 1)[0])
    return h, "回归型" if h < .45 else "趋势型" if h > .55 else "随机型"


def rs_percentile(close: pd.DataFrame) -> pd.DataFrame:
    values = close.to_numpy(dtype=float, copy=False)
    weighted = np.zeros_like(values)
    valid = np.ones_like(values, dtype=bool)
    for n, weight in ((63, .4), (126, .2), (189, .2), (252, .2)):
        valid[:n] = False
        current, prior = values[n:], values[:-n]
        ret = np.divide(current, prior, out=np.full_like(current, np.nan),
                        where=np.isfinite(prior) & (prior != 0)) - 1
        weighted[n:] += weight * ret
        valid[n:] &= np.isfinite(ret)
    weighted[~valid] = np.nan
    from scipy.stats import rankdata
    ranks = np.full_like(weighted, np.nan)
    for i, row in enumerate(weighted):
        ok = np.isfinite(row)
        if ok.any():
            ranks[i, ok] = rankdata(row[ok], method="average") / ok.sum() * 100
    return pd.DataFrame(ranks, index=close.index, columns=close.columns)


def event_cohorts(signal_dates: pd.DatetimeIndex, entry_dates: pd.DatetimeIndex,
                  exit_dates: pd.DatetimeIndex, horizon: int,
                  sessions: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """Use shared planned-exit split; correct rows liquidated early to their actual exit date."""
    discovery, validation = split_cohorts(signal_dates, None, SPLIT, sessions=sessions,
                                          holding_sessions=horizon)
    entry_positions = sessions.searchsorted(pd.DatetimeIndex(signal_dates), side="right")
    scheduled = [sessions[i + horizon] if i + horizon < len(sessions) else pd.NaT
                 for i in entry_positions]
    actual_exit = pd.DatetimeIndex(exit_dates)
    early = actual_exit.to_numpy() != pd.DatetimeIndex(scheduled).to_numpy()
    actual_discovery = actual_exit.to_numpy() < SPLIT.to_datetime64()
    actual_validation = pd.DatetimeIndex(entry_dates).to_numpy() >= SPLIT.to_datetime64()
    return np.where(early, actual_discovery, discovery), np.where(early, actual_validation, validation)


def open_to_open(opens: pd.DataFrame, closes: pd.DataFrame, ticker: str,
                 signal_pos: int, horizon: int) -> float:
    entry_pos, exit_pos = signal_pos + 1, signal_pos + horizon + 1
    if exit_pos >= len(opens):
        return np.nan
    entry = opens[ticker].iloc[entry_pos]
    exit_price = opens[ticker].iloc[exit_pos]
    if not np.isfinite(exit_price):
        prior = closes[ticker].iloc[entry_pos:exit_pos].dropna()
        exit_price = prior.iloc[-1] if not prior.empty else np.nan
    if not np.isfinite(entry) or entry <= 0 or not np.isfinite(exit_price) or exit_price <= 0:
        return np.nan
    return float(exit_price / entry * (1 - COST) / (1 + COST) - 1)


def benchmark_to_exit(opens: pd.DataFrame, closes: pd.DataFrame, signal_pos: int,
                      horizon: int, actual_exit_pos: int | None = None) -> float:
    """SPY return over the same entry and actual liquidation timestamp as the stock."""
    entry_pos = signal_pos + 1
    planned_exit_pos = signal_pos + horizon + 1
    if entry_pos >= len(opens):
        return np.nan
    entry = opens["SPY"].iloc[entry_pos]
    exit_pos = planned_exit_pos if actual_exit_pos is None else int(actual_exit_pos)
    if exit_pos < 0 or exit_pos >= len(opens):
        return np.nan
    if exit_pos == planned_exit_pos:
        exit_price = opens["SPY"].iloc[exit_pos]
    else:
        exit_price = closes["SPY"].iloc[exit_pos]
    if not np.isfinite(entry) or entry <= 0 or not np.isfinite(exit_price) or exit_price <= 0:
        return np.nan
    return float(exit_price / entry * (1 - COST) / (1 + COST) - 1)


def event_table(scores: dict[str, pd.DataFrame], closes: pd.DataFrame,
                rs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    type_cache: dict[tuple[str, int], tuple[float, str]] = {}
    for component, panel in scores.items():
        for ticker in panel.columns:
            score = panel[ticker]
            fear, greed = fear_events(score)
            # Hurst and RS are captured at each event date, never from the latest row.
            for signal, mask in (("极度恐惧回升", fear), ("极度贪婪", greed)):
                for pos in np.flatnonzero(mask.to_numpy()):
                    if pos >= len(rs.index):
                        continue
                    key = (ticker, int(pos))
                    if key not in type_cache:
                        type_cache[key] = hurst_type(closes[ticker].iloc[:pos + 1], 252)
                    h, kind = type_cache[key]
                    rank = rs.at[rs.index[pos], ticker]
                    group = ("趋势型且RS≥80" if kind == "趋势型" and rank >= 80 else
                             "趋势型且RS<80" if kind == "趋势型" else kind)
                    rows.append((component, ticker, score.index[pos], signal, h, kind, rank, "全部", pos))
                    rows.append((component, ticker, score.index[pos], signal, h, kind, rank, group, pos))
    return pd.DataFrame(rows, columns=["模型", "ticker", "date", "signal", "hurst", "股性", "RS分位", "group", "pos"])


def attach_returns(events: pd.DataFrame, opens: pd.DataFrame, closes: pd.DataFrame,
                   spy_open: pd.Series, spy_close: pd.Series) -> pd.DataFrame:
    out = []
    sessions = pd.DatetimeIndex(opens.index)
    benchmark_open = pd.DataFrame({"SPY": spy_open}, index=sessions)
    benchmark_close = pd.DataFrame({"SPY": spy_close}, index=sessions)
    for row in events.itertuples(index=False):
        pos = int(row.pos)
        for horizon in HORIZONS:
            asset = open_to_open(opens, closes, row.ticker, pos, horizon)
            benchmark = open_to_open(benchmark_open, benchmark_close, "SPY", pos, horizon)
            excess = asset - benchmark if np.isfinite(asset) and np.isfinite(benchmark) else np.nan
            out.append((*row, horizon, asset, benchmark, excess,
                        sessions[pos + horizon + 1] if pos + horizon + 1 < len(sessions) else pd.NaT))
    return pd.DataFrame(out, columns=list(events.columns) + ["horizon", "net_return", "spy_return", "excess", "exit_date"])


def cohort_stats(data: pd.DataFrame, sessions: pd.DatetimeIndex) -> list[dict]:
    rows = []
    def summarize(model, signal, horizon, group, part):
        valid = part.dropna(subset=["sum_excess", "exit_date", "entry_date"])
        if valid.empty:
            return
        disc, val = event_cohorts(pd.DatetimeIndex(valid["date"]),
                                  pd.DatetimeIndex(valid["entry_date"]),
                                  pd.DatetimeIndex(valid["exit_date"]), int(horizon), sessions)
        for phase, mask in (("发现", disc), ("验证", val)):
            sample = valid.iloc[np.flatnonzero(mask)]
            if sample.empty:
                continue
            per_day = sample.groupby("date").agg(sum_excess=("sum_excess", "sum"),
                                                  event_count=("event_count", "sum"))
            daily = (per_day["sum_excess"] / per_day["event_count"]).reindex(sessions, fill_value=0)
            t = newey_west_t(daily, max(0, int(horizon) - 1)) if len(daily) else np.nan
            p = erfc(abs(t) / sqrt(2)) if np.isfinite(t) else np.nan
            count = int(sample.event_count.sum())
            rows.append({"模型": model, "信号": signal, "期限": horizon, "分组": group,
                         "阶段": phase, "事件数": count, "事件日": sample.date.nunique(),
                         "胜率": sample.wins.sum() / count,
                         "超额胜率": sample.excess_wins.sum() / count,
                         "平均净收益": sample.sum_return.sum() / count,
                         "平均净超额": sample.sum_excess.sum() / count,
                         "NW_t": t, "p": p, "判定": "p<0.01" if p < .01 else "未达门槛"})
    for (model, signal, horizon, group), part in data.groupby(["模型", "signal", "horizon", "group"], dropna=False):
        summarize(model, signal, horizon, group, part)
    for (model, signal, horizon), part in data.groupby(["模型", "signal", "horizon"], dropna=False):
        overall = part.groupby(["date", "entry_date", "exit_date"], as_index=False).agg(
            event_count=("event_count", "sum"), sum_excess=("sum_excess", "sum"),
            sum_return=("sum_return", "sum"), wins=("wins", "sum"),
            excess_wins=("excess_wins", "sum"))
        summarize(model, signal, horizon, "全部", overall)
    return rows
