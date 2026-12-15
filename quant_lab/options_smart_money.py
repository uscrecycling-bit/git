"""可复现的期权主力候选信号：严格区分总量摘要与合约期限数据。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant_lab import backtest_utils as bu

HORIZONS = (5, 20, 60)
ONE_WAY_COST = 0.001
OI_LOOKBACK = 252
OI_DROP_SESSIONS = 5
OI_PRICE_LOOKBACK = 60
OI_NEAR_LOW = 1.10
OI_PERCENTILE = 0.80
CALL_DTE_MIN = 180
CALL_VOLUME_LOOKBACK = 20
CALL_VOLUME_MULTIPLE = 3.0
MIN_INFERENTIAL_N = 30


def available_on_next_session(frame: pd.DataFrame, sessions: pd.DatetimeIndex,
                              date_col: str = "date") -> pd.DataFrame:
    """将日终/前一交易日发布的汇总放到下一交易日可用，避免盘后 OI 同日泄漏。"""
    if date_col not in frame:
        raise ValueError(f"缺少日期列：{date_col}")
    x = frame.copy()
    x[date_col] = pd.to_datetime(x[date_col], errors="coerce").dt.tz_localize(None).dt.normalize()
    x = x.dropna(subset=[date_col])
    cal = pd.DatetimeIndex(sessions).normalize()
    loc = cal.get_indexer(x[date_col])
    available_idx = loc + 1
    valid = (loc >= 0) & (available_idx < len(cal))
    x = x.loc[valid].copy()
    x["available_date"] = cal[available_idx[valid]]
    return x


def put_hedge_unwind_signal(oi: pd.DataFrame, close: pd.DataFrame,
                            sessions: pd.DatetimeIndex, *,
                            lookback: int = OI_LOOKBACK) -> pd.DataFrame:
    """5 日 put OI 降幅达过去 252 个降幅的 80 分位，且收盘位于 60 日低点 10% 内。

    `oi` 必须为 date/ticker/put_oi。输入日期按报告日期解释；值只能在下一交易日收盘
    使用。阈值排除当前降幅，要求满 lookback 观察，不足时返回缺值而非降级阈值。
    """
    required = {"date", "ticker", "put_oi"}
    if not required.issubset(oi.columns):
        raise ValueError(f"OI 数据缺少字段：{sorted(required - set(oi.columns))}")
    sessions = pd.DatetimeIndex(sessions).normalize()
    px = close.copy()
    px.index = pd.to_datetime(px.index).tz_localize(None).normalize()
    px = px.reindex(sessions).apply(pd.to_numeric, errors="coerce")
    known = available_on_next_session(oi, sessions)
    known["ticker"] = known["ticker"].astype(str).str.upper().str.replace(".", "-", regex=False)
    known["put_oi"] = pd.to_numeric(known["put_oi"], errors="coerce")
    known = known.dropna(subset=["ticker", "put_oi"])
    oi_panel = known.pivot_table(index="available_date", columns="ticker", values="put_oi", aggfunc="last")
    oi_panel = oi_panel.reindex(index=sessions, columns=px.columns)

    out = []
    for ticker in px.columns:
        p = oi_panel[ticker]
        prior = p.shift(OI_DROP_SESSIONS)
        decline = (prior - p).div(prior.where(prior > 0))
        threshold = decline.rolling(lookback, min_periods=lookback).quantile(OI_PERCENTILE).shift(1)
        rolling_low = px[ticker].rolling(OI_PRICE_LOOKBACK, min_periods=OI_PRICE_LOOKBACK).min()
        near_low = px[ticker].le(rolling_low * OI_NEAR_LOW)
        signal = decline.gt(0) & decline.ge(threshold) & near_low & decline.notna() & threshold.notna()
        block = pd.DataFrame({"date": sessions, "ticker": ticker, "put_oi": p.to_numpy(),
                              "put_oi_drop_5d": decline.to_numpy(), "threshold_1y_p80": threshold.to_numpy(),
                              "close": px[ticker].to_numpy(), "low_60d": rolling_low.to_numpy(),
                              "near_low": near_low.to_numpy(), "signal": signal.fillna(False).to_numpy()})
        out.append(block)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(
        columns=["date", "ticker", "put_oi", "put_oi_drop_5d", "threshold_1y_p80", "close", "low_60d", "near_low", "signal"])


def long_dated_call_signal(contracts: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """按完整合约日表识别 180+ DTE 看涨成交量达到前 20 日均值 3 倍的信号。

    只接受具备 date/ticker/dte/call_volume 的逐合约输入。日总量 / IV / P-C
    摘要不含到期分组，必须拒绝用它们推断远期期权成交。
    """
    required = {"date", "ticker", "dte", "call_volume"}
    if not required.issubset(contracts.columns):
        return pd.DataFrame(columns=["date", "ticker", "long_call_volume", "prior_20d_mean", "signal"])
    x = contracts.copy()
    x["date"] = pd.to_datetime(x["date"], errors="coerce").dt.tz_localize(None).dt.normalize()
    x["ticker"] = x["ticker"].astype(str).str.upper().str.replace(".", "-", regex=False)
    x["dte"] = pd.to_numeric(x["dte"], errors="coerce")
    x["call_volume"] = pd.to_numeric(x["call_volume"], errors="coerce")
    x = x.dropna(subset=["date", "ticker", "dte", "call_volume"])
    x = x.loc[x["dte"].ge(CALL_DTE_MIN)]
    daily = x.groupby(["date", "ticker"], as_index=False)["call_volume"].sum()
    cal = pd.DatetimeIndex(sessions).normalize()
    out = []
    for ticker, group in daily.groupby("ticker"):
        volume = group.set_index("date")["call_volume"].reindex(cal)
        prior_mean = volume.shift(1).rolling(CALL_VOLUME_LOOKBACK, min_periods=CALL_VOLUME_LOOKBACK).mean()
        signal = volume.ge(prior_mean * CALL_VOLUME_MULTIPLE) & prior_mean.gt(0)
        out.append(pd.DataFrame({"date": cal, "ticker": ticker, "long_call_volume": volume.to_numpy(),
                                 "prior_20d_mean": prior_mean.to_numpy(), "signal": signal.fillna(False).to_numpy()}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(
        columns=["date", "ticker", "long_call_volume", "prior_20d_mean", "signal"])


def same_direction_flow(flow: pd.DataFrame, signal_dates: pd.DataFrame,
                        value_col: str = "大单净买", window: int = 5) -> pd.DataFrame:
    """给候选事件附加截至信号日的 5 日股票大单净买方向；没有数据留 NA。"""
    if not {"date", "ticker", value_col}.issubset(flow.columns):
        return signal_dates.assign(flow_same_direction=pd.NA, flow_5d_net_buy=pd.NA)
    x = flow.copy()
    x["date"] = pd.to_datetime(x["date"], errors="coerce").dt.tz_localize(None).dt.normalize()
    x["ticker"] = x["ticker"].astype(str).str.upper()
    x[value_col] = pd.to_numeric(x[value_col], errors="coerce")
    x = x.sort_values(["ticker", "date"])
    x["flow_5d_net_buy"] = x.groupby("ticker")[value_col].transform(lambda s: s.rolling(window, min_periods=window).sum())
    e = signal_dates.copy()
    e["date"] = pd.to_datetime(e["date"], errors="coerce").dt.tz_localize(None).dt.normalize()
    e["ticker"] = e["ticker"].astype(str).str.upper()
    e = e.merge(x[["date", "ticker", "flow_5d_net_buy"]], on=["date", "ticker"], how="left")
    e["flow_same_direction"] = e["flow_5d_net_buy"].gt(0).where(e["flow_5d_net_buy"].notna())
    return e


def forward_open_return(open_prices: pd.DataFrame, ticker: str, signal_date: pd.Timestamp,
                        horizon: int, cost: float = ONE_WAY_COST) -> float:
    """收盘信号 t，t+1 开盘进场，t+1+h 开盘出场，双边单边成本各 0.10%。"""
    if horizon < 1:
        raise ValueError("horizon must be positive")
    opens = open_prices.copy()
    opens.index = pd.to_datetime(opens.index).tz_localize(None).normalize()
    sessions = pd.DatetimeIndex(opens.index).sort_values().unique()
    i = sessions.searchsorted(pd.Timestamp(signal_date).normalize(), side="right")
    exit_i = i + horizon
    if ticker not in opens or i >= len(sessions) or exit_i >= len(sessions):
        return float("nan")
    entry = pd.to_numeric(pd.Series([opens.at[sessions[i], ticker]]), errors="coerce").iloc[0]
    exit_ = pd.to_numeric(pd.Series([opens.at[sessions[exit_i], ticker]]), errors="coerce").iloc[0]
    if not np.isfinite(entry) or not np.isfinite(exit_) or entry <= 0:
        return float("nan")
    return float(exit_ / entry * (1 - cost) ** 2 - 1)


def classify_cohorts(dates: pd.DatetimeIndex, sessions: pd.DatetimeIndex,
                     split: pd.Timestamp, horizon: int) -> np.ndarray:
    """返回统一工具的发现/验证/跨界标记，按实际进出场交易日切分。"""
    discovery, validation = bu.split_cohorts(pd.DatetimeIndex(dates), None, pd.Timestamp(split),
                                               sessions=pd.DatetimeIndex(sessions),
                                               holding_sessions=horizon)
    return np.select([discovery, validation], ["发现期", "验证期"], default="跨界/不可用")


def source_coverage(frame: pd.DataFrame, *, date_col: str, ticker_col: str,
                    required_value_cols: tuple[str, ...] = ()) -> dict:
    """覆盖审计；同时区分有日期记录与具备研究所需字段的记录。"""
    if frame is None or frame.empty or date_col not in frame or ticker_col not in frame:
        return {"rows": 0, "tickers": 0, "first": None, "last": None, "sessions": 0,
                "eligible_rows": 0, "max_rows_per_ticker": 0}
    x = frame.copy()
    d = pd.to_datetime(x[date_col], errors="coerce")
    valid = d.notna()
    x = x.loc[valid].copy()
    x[date_col] = d.loc[valid].dt.tz_localize(None).dt.normalize()
    eligible = x
    if required_value_cols:
        eligible = x.dropna(subset=list(required_value_cols))
    counts = x.groupby(ticker_col)[date_col].nunique()
    return {"rows": int(len(x)), "tickers": int(x[ticker_col].nunique()),
            "first": str(x[date_col].min().date()) if len(x) else None,
            "last": str(x[date_col].max().date()) if len(x) else None,
            "sessions": int(x[date_col].nunique()), "eligible_rows": int(len(eligible)),
            "max_rows_per_ticker": int(counts.max()) if len(counts) else 0}


