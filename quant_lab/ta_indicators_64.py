"""#64 预先登记的五个技术指标事件（规则冻结，不调参）。

登记口径（shared/待检验.md，2026-12-05）：
  ① ADX14 ≥ 25 且 +DI > −DI
  ② 随机指标 K < 20 后上穿 D
  ③ 收盘回踩 EMA21 ±1% 且 EMA9 > EMA21
  ④ OBV 20 日斜率前 20%
  ⑤ 离 52 周高点 5% 以内
指标定义与 `scripts/tech_report.py` 展示口径一致。特征只用 t 日及以前的 OHLCV；
收益从 t+1 开盘起算。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant_lab.backtest_utils import newey_west_t, split_cohorts
from quant_lab.research_protocol import SEAL_START, p_from_t

COST = 0.001
SPLIT = pd.Timestamp("2021-01-01")
HORIZONS = (5, 20)
MIN_POOL = 50
SIGNAL_NAMES = (
    "ADX多头",
    "随机超卖金叉",
    "EMA21回踩",
    "OBV斜率前20%",
    "近52周高点",
)


def _true_range(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    prev = close.shift(1)
    hl = high - low
    hc = (high - prev).abs()
    lc = (low - prev).abs()
    tr = hl.where(hl >= hc, hc)
    return tr.where(tr >= lc, lc)


def indicator_panels(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame,
                     volume: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """宽表指标。每个时点只用到当日及以前的价格和成交量。"""
    high, low, close, volume = (x.astype(float) for x in (high, low, close, volume))
    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    up_move, dn_move = high.diff(), -low.diff()
    plus_dm = up_move.where((up_move > dn_move) & (up_move > 0), 0.0)
    minus_dm = dn_move.where((dn_move > up_move) & (dn_move > 0), 0.0)
    tr = _true_range(high, low, close)
    atr_w = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    pdi = 100 * plus_dm.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / atr_w
    mdi = 100 * minus_dm.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / atr_w
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    adx = dx.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    lo14, hi14 = low.rolling(14).min(), high.rolling(14).max()
    stoch_k = 100 * (close - lo14) / (hi14 - lo14).replace(0, np.nan)
    stoch_d = stoch_k.rolling(3).mean()
    from_high = close / high.rolling(252, min_periods=120).max() - 1
    obv = (np.sign(close.diff()).fillna(0.0) * volume).cumsum()
    obv_slope = obv.diff(20) / volume.rolling(20).sum().replace(0, np.nan)
    return {
        "EMA9": ema9, "EMA21": ema21, "PDI14": pdi, "MDI14": mdi, "ADX14": adx,
        "STOCH_K": stoch_k, "STOCH_D": stoch_d, "FROM_52W_HIGH": from_high,
        "OBV_SLOPE20": obv_slope,
    }


def signal_masks(ind: dict[str, pd.DataFrame], close: pd.DataFrame,
                 pool: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """五个预注册事件。OBV 前 20% 只在当日股票池内排序。"""
    adx = (ind["ADX14"] >= 25) & (ind["PDI14"] > ind["MDI14"])
    k, d = ind["STOCH_K"], ind["STOCH_D"]
    stoch = (k.shift(1) < 20) & (k > d) & (k.shift(1) <= d.shift(1))
    ema_pb = ((close / ind["EMA21"] - 1).abs() <= 0.01) & (ind["EMA9"] > ind["EMA21"])
    slope = ind["OBV_SLOPE20"].where(pool)
    obv_top = slope.rank(axis=1, pct=True, method="average") >= 0.80
    near_high = ind["FROM_52W_HIGH"] >= -0.05
    raw = {
        "ADX多头": adx,
        "随机超卖金叉": stoch,
        "EMA21回踩": ema_pb,
        "OBV斜率前20%": obv_top,
        "近52周高点": near_high,
    }
    return {name: mask.fillna(False) & pool for name, mask in raw.items()}


def pit_coverage(members: pd.DataFrame, idx, close: pd.DataFrame) -> pd.Series:
    """当日有收盘价的时点成分 / 当日全部时点成分。缺价格的退市股计入分母。"""
    pos = members.index.searchsorted(idx, side="right") - 1
    out = np.full(len(idx), np.nan)
    last, names = None, set()
    cols = set(close.columns)
    for r, p in enumerate(pos):
        if p < 0:
            continue
        if p != last:
            names = set(members["set"].iloc[p])
            last = p
        if not names:
            continue
        dt = idx[r]
        have = 0
        for t in names:
            if t in cols and np.isfinite(close.at[dt, t]):
                have += 1
        out[r] = have / len(names)
    return pd.Series(out, index=idx, name="coverage")


def member_mask(members: pd.DataFrame, idx, cols) -> pd.DataFrame:
    """每个交易日只用已经公布的最近一期成分表。"""
    pos = members.index.searchsorted(idx, side="right") - 1
    m = np.zeros((len(idx), len(cols)), dtype=bool)
    col_i = {c: i for i, c in enumerate(cols)}
    last, row = None, None
    for r, p in enumerate(pos):
        if p < 0:
            continue
        if p != last:
            row = np.zeros(len(cols), dtype=bool)
            for t in members["set"].iloc[p]:
                j = col_i.get(t)
                if j is not None:
                    row[j] = True
            last = p
        m[r] = row
    return pd.DataFrame(m, index=idx, columns=cols)


def forward_open_returns(open_: pd.DataFrame, close: pd.DataFrame, horizon: int,
                         cost: float = COST) -> pd.DataFrame:
    """t 日收盘信号 → t+1 开盘进 → t+1+horizon 开盘出；单边 cost。

    计划退出日没有开盘价时，用退出日之前最后一个有效收盘价清算（与
    `backtest_utils.exit_prices` 相同），避免用期末仍上市来挑股票。
    """
    if horizon < 1:
        raise ValueError("horizon must be positive")
    entry = open_.shift(-1)
    raw_exit = open_.shift(-(horizon + 1))
    last_before_exit = close.ffill().shift(-horizon)
    # 样本末尾还没走到计划退出日：标签未完成，留空。只有退出日已经出现、
    # 但这只股票没有开盘价时，才按退市用退出前最后收盘价清算。
    exit_session_exists = pd.Series(
        np.arange(len(open_)) + horizon + 1 < len(open_), index=open_.index)
    filled = raw_exit.where(np.isfinite(raw_exit), last_before_exit)
    exit_px = filled.where(exit_session_exists, np.nan)
    ret = exit_px / entry - 1.0
    valid = np.isfinite(entry) & (entry > 0) & np.isfinite(exit_px) & (exit_px > 0)
    ret = ret.where(valid)
    return (1.0 + ret) * (1.0 - cost) / (1.0 + cost) - 1.0


def daily_excess(signal: pd.DataFrame, fwd: pd.DataFrame, pool: pd.DataFrame,
                 min_pool: int = MIN_POOL) -> pd.DataFrame:
    """信号组等权净收益 − 同池等权净收益。"""
    tradable = pool & fwd.notna()
    picked = signal & tradable
    n_pool = tradable.sum(axis=1)
    n_sig = picked.sum(axis=1)
    sig_ret = fwd.where(picked).mean(axis=1)
    pool_ret = fwd.where(tradable).mean(axis=1)
    out = pd.DataFrame({
        "excess": sig_ret - pool_ret,
        "signal_ret": sig_ret,
        "pool_ret": pool_ret,
        "n_signal": n_sig,
        "n_pool": n_pool,
    })
    thin = (n_pool < min_pool) | (n_sig < 1)
    out.loc[thin, ["excess", "signal_ret", "pool_ret"]] = np.nan
    return out


def period_mask(index: pd.DatetimeIndex, sessions: pd.DatetimeIndex, horizon: int,
                split: pd.Timestamp = SPLIT, seal: pd.Timestamp = SEAL_START):
    """发现期按退出日、验证期按入场日；退出日落在封存段及之后的样本剔除。"""
    disc, val = split_cohorts(index, None, split, sessions=sessions, holding_sessions=horizon)
    entry_idx = sessions.searchsorted(index, side="right")
    exit_idx = entry_idx + int(horizon)
    exit_ok = np.array([
        (i < len(sessions)) and (sessions[i] < seal) for i in exit_idx
    ])
    entry_ok = np.array([i < len(sessions) for i in entry_idx])
    return disc & exit_ok & entry_ok, val & exit_ok & entry_ok


def summarize_period(excess: pd.Series, horizon: int) -> dict:
    x = pd.Series(excess, dtype=float).dropna()
    n = int(len(x))
    mean = float(x.mean()) if n else float("nan")
    lags = max(int(horizon), 1)
    t = float(newey_west_t(x, lags)) if n >= 3 else float("nan")
    p = float(p_from_t(t)) if np.isfinite(t) else float("nan")
    return {"n": n, "mean": mean, "nw_t": t, "p": p, "lags": lags,
            "hit": float((x > 0).mean()) if n else float("nan")}


def nonoverlap_stats(daily: pd.DataFrame, sessions: pd.DatetimeIndex, horizon: int,
                     period: np.ndarray) -> dict:
    """每 horizon 个交易日取一次信号，便于报年化、夏普、回撤。"""
    idx = daily.index
    take = np.zeros(len(idx), dtype=bool)
    last = -10**9
    loc = {d: i for i, d in enumerate(sessions)}
    for i, (dt, ok) in enumerate(zip(idx, period)):
        if not ok or not np.isfinite(daily["excess"].iloc[i]):
            continue
        j = loc.get(dt)
        if j is None:
            continue
        if j - last >= horizon:
            take[i] = True
            last = j
    sub = daily.loc[take]
    sig = sub["signal_ret"].dropna()
    ex = sub["excess"].dropna()
    if sig.empty:
        return {"n": 0, "ann": float("nan"), "sharpe": float("nan"),
                "maxdd": float("nan"), "excess_ann": float("nan")}
    equity = (1.0 + sig).cumprod()
    peak = equity.cummax()
    maxdd = float((equity / peak - 1.0).min())
    scale = 252.0 / horizon
    mu, sd = float(sig.mean()), float(sig.std(ddof=1)) if len(sig) > 1 else float("nan")
    ex_mu = float(ex.mean()) if len(ex) else float("nan")
    return {
        "n": int(len(sig)),
        "ann": float((1.0 + mu) ** scale - 1.0) if np.isfinite(mu) else float("nan"),
        "sharpe": float(mu / sd * np.sqrt(scale)) if sd and sd > 0 else float("nan"),
        "maxdd": maxdd,
        "excess_ann": float((1.0 + ex_mu) ** scale - 1.0) if np.isfinite(ex_mu) else float("nan"),
    }


def rank_ic_summary(score: pd.DataFrame, fwd: pd.DataFrame, pool: pd.DataFrame,
                    horizon: int) -> dict:
    from quant_lab.mre.cross_section import ic_series, ic_summary

    f = score.where(pool)
    r = fwd.where(pool)
    ic = ic_series(f, r, method="spearman", min_n=MIN_POOL)
    lags = max(int(horizon), 1)
    return ic_summary(ic, lags)


def verdict(disc: dict, val: dict) -> str:
    """统一训练方案：两段同向、验证期超额为正、NW-t≥2 且 p<0.01 才可能有效。
    另一名 AI 复查前最高只标观察。"""
    if not (np.isfinite(disc["mean"]) and np.isfinite(val["mean"])):
        return "观察"
    same = disc["mean"] * val["mean"] > 0
    strong = (val["mean"] > 0 and disc["mean"] > 0 and val["nw_t"] >= 2
              and np.isfinite(val["p"]) and val["p"] < 0.01)
    if strong and same:
        return "观察（统计过关，待独立复查）"
    if same and val["mean"] > 0:
        return "观察"
    return "无效"
