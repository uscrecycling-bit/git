"""Event-study utilities for the preregistered four-masters research task."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from quant_lab import backtest_utils as bu

ONE_WAY_COST = 0.001
HORIZONS = (5, 20, 60)
SPLIT = pd.Timestamp("2021-01-04")
MASTER_COLUMNS = ("威科夫", "欧奈尔", "巴菲特", "米勒维尼")
TECH_COLUMNS = ("均线", "RSI", "MACD", "趋势线", "机构支撑阻力", "成交量", "相对强度", "ADX")


def master_votes(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply the frozen four-master rules to one point-in-time row per stock."""
    required = {"威科夫信号", "量价比", "威科夫派发", "RS评级", "离52周高",
                "价值前20", "beta", "趋势模板"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"缺少大师信号字段：{sorted(missing)}")
    out = pd.DataFrame(index=frame.index)
    out["威科夫"] = (frame["威科夫信号"].fillna(False).astype(bool)
        | (pd.to_numeric(frame["量价比"], errors="coerce").ge(1.2)
           & ~frame["威科夫派发"].fillna(False).astype(bool)))
    out["欧奈尔"] = (pd.to_numeric(frame["RS评级"], errors="coerce").ge(80)
        & pd.to_numeric(frame["离52周高"], errors="coerce").ge(-0.15))
    out["巴菲特"] = (frame["价值前20"].fillna(False).astype(bool)
        & pd.to_numeric(frame["beta"], errors="coerce").lt(1.0))
    out["米勒维尼"] = frame["趋势模板"].fillna(False).astype(bool)
    out["大师数"] = out[list(MASTER_COLUMNS)].sum(axis=1).astype("int8")
    out["大师3+"] = out["大师数"].ge(3)
    out["大师4"] = out["大师数"].eq(4)
    return out


def technical_count(frame: pd.DataFrame) -> pd.Series:
    missing = set(TECH_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"缺少技术指标字段：{sorted(missing)}")
    return frame[list(TECH_COLUMNS)].apply(pd.to_numeric, errors="coerce").eq(1).sum(axis=1).astype("int8")


def first_after_cooldown(events: pd.DataFrame, sessions: pd.DatetimeIndex,
                         *, cooldown: int = 20) -> pd.DataFrame:
    """Keep the first event per ticker per cooldown interval, in trading sessions."""
    if cooldown < 1:
        raise ValueError("cooldown must be positive")
    if events.empty:
        return events.copy()
    x = events.copy()
    x["date"] = pd.to_datetime(x["date"])
    x = x.sort_values(["ticker", "date"], kind="stable")
    sessions = pd.DatetimeIndex(sessions)
    last: dict[str, int] = {}
    kept: list[int] = []
    for row_id, row in x.iterrows():
        pos = int(sessions.searchsorted(row["date"], side="left"))
        if pos >= len(sessions) or sessions[pos] != row["date"]:
            continue
        ticker = str(row["ticker"])
        if ticker not in last or pos - last[ticker] >= cooldown:
            kept.append(row_id)
            last[ticker] = pos
    return x.loc[kept].reset_index(drop=True)


def forward_open_returns(open_prices: pd.Series, horizon: int,
                         cost: float = ONE_WAY_COST) -> pd.Series:
    """Signal at close t; buy next open and exit at the open H sessions later."""
    if horizon < 1 or not 0 <= cost < 1:
        raise ValueError("horizon must be positive and cost must be in [0, 1)")
    op = pd.to_numeric(open_prices, errors="coerce")
    return op.shift(-(horizon + 1)).div(op.shift(-1)).mul((1 - cost) ** 2).sub(1)


def event_returns(events: pd.DataFrame, opens: pd.DataFrame, horizon: int,
                  split: pd.Timestamp = SPLIT, cost: float = ONE_WAY_COST) -> pd.DataFrame:
    """Evaluate events against the event-date PIT-universe equal-weight benchmark."""
    required = {"date", "ticker", "universe"}
    if required - set(events.columns):
        raise ValueError(f"events 缺少字段：{sorted(required - set(events.columns))}")
    sessions = pd.DatetimeIndex(opens.index)
    empty_columns = ["date", "ticker", "asset", "pool", "excess", "exit_date", "phase"]
    if events.empty:
        return pd.DataFrame(columns=["date", "ticker", "asset", "pool", "excess", "exit_date", "phase"])
    x = events.loc[:, ["date", "ticker", "universe"]].copy()
    x["date"] = pd.to_datetime(x["date"])
    x["session_i"] = sessions.get_indexer(x["date"])
    columns = pd.Index(opens.columns)
    x["ticker_i"] = columns.get_indexer(x["ticker"].astype(str))
    valid = (x["session_i"].ge(0) & x["ticker_i"].ge(0)
             & x["session_i"].add(horizon + 1).lt(len(sessions)))
    x = x.loc[valid].copy()
    if x.empty:
        return pd.DataFrame(columns=empty_columns)
    session_i = x["session_i"].to_numpy(dtype=int)
    ticker_i = x["ticker_i"].to_numpy(dtype=int)
    prices = opens.to_numpy(dtype=float, copy=False)
    entry = prices[session_i + 1, ticker_i]
    exit_ = prices[session_i + horizon + 1, ticker_i]
    ok_asset = np.isfinite(entry) & np.isfinite(exit_) & (entry > 0)
    x = x.loc[ok_asset].copy()
    if x.empty:
        return pd.DataFrame(columns=empty_columns)
    x["asset"] = exit_[ok_asset] / entry[ok_asset] * (1 - cost) ** 2 - 1
    x["exit_date"] = sessions[x["session_i"].to_numpy(dtype=int) + horizon + 1]

    benchmarks: dict[pd.Timestamp, float] = {}
    for date, group in x.groupby("date", sort=False):
        signal_i = int(group["session_i"].iloc[0])
        members = columns.get_indexer(group["universe"].iloc[0])
        members = members[members >= 0]
        if not len(members):
            continue
        p0, p1 = prices[signal_i + 1, members], prices[signal_i + horizon + 1, members]
        ok = np.isfinite(p0) & np.isfinite(p1) & (p0 > 0)
        if ok.any():
            benchmarks[pd.Timestamp(date)] = float(np.mean(p1[ok] / p0[ok] * (1 - cost) ** 2 - 1))
    x["pool"] = x["date"].map(benchmarks)
    x = x.dropna(subset=["pool"])
    if x.empty:
        return pd.DataFrame(columns=empty_columns)
    x["excess"] = x["asset"] - x["pool"]
    frame = x[["date", "ticker", "asset", "pool", "excess", "exit_date"]].reset_index(drop=True)
    discovery, validation = bu.split_cohorts(
        pd.DatetimeIndex(frame["date"]), None, pd.Timestamp(split),
        sessions=sessions, holding_sessions=horizon)
    frame["phase"] = np.select([discovery, validation],
                               ["发现期", "验证期"], default="跨界/不可用")
    return frame.loc[frame["phase"].ne("跨界/不可用")].reset_index(drop=True)


def summarize(frame: pd.DataFrame, horizon: int, n_trials: int = 1) -> dict:
    from quant_lab.overfit import deflated_sharpe

    if frame.empty:
        return {"n": 0, "signal_days": 0, "asset_return": np.nan, "excess": np.nan, "win_rate": np.nan,
                "pool_return": np.nan, "max_drawdown": np.nan, "sharpe": np.nan,
                "nw_t": np.nan, "p": np.nan, "dsr": np.nan}
    asset = pd.to_numeric(frame["asset"], errors="coerce").dropna()
    excess = pd.to_numeric(frame["excess"], errors="coerce").dropna()
    pool = pd.to_numeric(frame["pool"], errors="coerce").dropna()
    daily_excess = frame.assign(excess=pd.to_numeric(frame["excess"], errors="coerce")).groupby(
        "date", sort=True
    )["excess"].mean().dropna()
    t = bu.newey_west_t(daily_excess, lags=max(1, horizon - 1)) if len(daily_excess) >= 30 else np.nan
    dsr = deflated_sharpe(daily_excess.to_numpy(), n_trials=max(1, n_trials))
    curve = (1 + asset).cumprod()
    vol = asset.std(ddof=1) * np.sqrt(252 / horizon) if len(asset) > 1 else np.nan
    mean = asset.mean() * 252 / horizon
    return {"n": int(len(excess)), "signal_days": int(len(daily_excess)), "asset_return": float(asset.mean()),
            "excess": float(excess.mean()), "win_rate": float(excess.gt(0).mean()),
            "pool_return": float(pool.mean()), "max_drawdown": float((curve / curve.cummax() - 1).min()),
            "sharpe": float(mean / vol) if vol and np.isfinite(vol) else np.nan,
            "nw_t": float(t), "p": math.erfc(abs(t) / math.sqrt(2)) if np.isfinite(t) else np.nan,
            "dsr": float(dsr)}


def simulate_equal_weight_cohorts(events: pd.DataFrame, opens: pd.DataFrame, horizon: int,
                                  cost: float = ONE_WAY_COST) -> dict:
    """Unlevered fixed-budget cohort portfolio; each signal date holds H sessions.

    Each signal-date basket receives at most (1-cost)/H of initial NAV, equally
    weighted across valid names. Cash is left idle when there are fewer than H
    active cohorts. Open-to-open marks, entry/exit costs and cash constraints are
    applied explicitly; this is a transparent comparison portfolio, not a live
    execution or capacity model.
    """
    if horizon < 1 or not 0 <= cost < 1:
        raise ValueError("horizon must be positive and cost must be in [0, 1)")
    if events.empty:
        return {"return": np.nan, "max_drawdown": np.nan, "sharpe": np.nan,
                "signals": 0, "cohorts": 0, "holding_sessions": horizon}
    sessions = pd.DatetimeIndex(opens.index)
    columns = pd.Index(opens.columns)
    px = opens.to_numpy(dtype=float, copy=False)
    x = events.loc[:, ["date", "ticker"]].copy()
    x["date"] = pd.to_datetime(x["date"])
    x["signal_i"] = sessions.get_indexer(x["date"])
    x["ticker_i"] = columns.get_indexer(x["ticker"].astype(str))
    x["entry_i"] = x["signal_i"] + 1
    x["exit_i"] = x["entry_i"] + horizon
    x = x.loc[(x["signal_i"] >= 0) & (x["ticker_i"] >= 0) & (x["exit_i"] < len(sessions))]
    keep = []
    for row in x.itertuples(index=False):
        path = px[row.entry_i:row.exit_i + 1, row.ticker_i]
        keep.append(bool(np.isfinite(path).all() and (path > 0).all()))
    x = x.loc[keep]
    if x.empty:
        return {"return": np.nan, "max_drawdown": np.nan, "sharpe": np.nan,
                "signals": 0, "cohorts": 0, "holding_sessions": horizon}

    baskets = {int(day): group["ticker_i"].drop_duplicates().to_numpy(dtype=int)
               for day, group in x.groupby("entry_i", sort=True)}
    expiries: dict[int, list[dict[int, float]]] = {}
    holdings: dict[int, float] = {}
    cash = 1.0
    nav_path = [1.0]
    start, end = min(baskets), int(x["exit_i"].max())
    for day in range(start, end + 1):
        for cohort in expiries.pop(day, []):
            value = sum(shares * px[day, ticker] for ticker, shares in cohort.items())
            cash += value * (1 - cost)
            for ticker, shares in cohort.items():
                holdings[ticker] -= shares
                if holdings[ticker] <= 1e-14:
                    del holdings[ticker]
        if day in baskets:
            tickers = baskets[day]
            target = (1 - cost) / horizon
            budget = min(target, cash / (1 + cost))
            if budget > 0 and len(tickers):
                per_name = budget / len(tickers)
                cohort = {}
                for ticker in tickers:
                    shares = per_name / px[day, ticker]
                    cohort[int(ticker)] = shares
                    holdings[int(ticker)] = holdings.get(int(ticker), 0.0) + shares
                cash -= budget * (1 + cost)
                expiries.setdefault(day + horizon, []).append(cohort)
        nav_path.append(cash + sum(shares * px[day, ticker] for ticker, shares in holdings.items()))
    nav = np.asarray(nav_path, dtype=float)
    returns = nav[1:] / nav[:-1] - 1
    sd = returns.std(ddof=1) if len(returns) > 1 else np.nan
    sharpe = float(returns.mean() / sd * np.sqrt(252)) if sd and np.isfinite(sd) else np.nan
    drawdown = float(np.min(nav / np.maximum.accumulate(nav) - 1))
    return {"return": float(nav[-1] - 1), "max_drawdown": drawdown, "sharpe": sharpe,
            "signals": int(len(x)), "cohorts": int(len(baskets)), "holding_sessions": horizon}


def liquidity_state(net_liquidity: pd.DataFrame, asof: pd.DatetimeIndex) -> pd.Series:
    """Lag weekly macro observations by one row to avoid same-day release leakage."""
    required = {"日期", "4周变化", "13周变化"}
    if required - set(net_liquidity.columns):
        raise ValueError("net_liquidity 缺少日期/4周变化/13周变化")
    x = net_liquidity.copy()
    x["日期"] = pd.to_datetime(x["日期"])
    x = x.sort_values("日期").drop_duplicates("日期", keep="last").set_index("日期")
    # The observation timestamp is a Wednesday; make it available one week
    # later, rather than shifting both the values and the as-of lookup twice.
    x.index = x.index + pd.Timedelta(days=7)
    positions = x.index.searchsorted(pd.DatetimeIndex(asof), side="right") - 1
    states = []
    for pos in positions:
        if pos < 0 or x.iloc[pos][["4周变化", "13周变化"]].isna().any():
            states.append("缺失")
        elif x.iloc[pos]["4周变化"] > 0 and x.iloc[pos]["13周变化"] > 0:
            states.append("上升")
        elif x.iloc[pos]["4周变化"] < 0 and x.iloc[pos]["13周变化"] < 0:
            states.append("下降")
        else:
            states.append("震荡")
    return pd.Series(states, index=asof, name="流动性状态")


def tepper_credit_confirmation(spread: pd.Series, window: int = 252,
                               drawdown: float = 0.3) -> pd.Series:
    """20-session high spread is in the 1y upper quintile, then declines 0.3pp."""
    x = pd.to_numeric(spread, errors="coerce")
    hi20 = x.rolling(20, min_periods=20).max()
    q80 = x.rolling(window, min_periods=window).quantile(0.8)
    return (hi20.ge(q80) & x.le(hi20 - drawdown)).fillna(False)


def price_signal_row(history: pd.DataFrame, spy_close: pd.Series) -> dict:
    """Rebuild the existing resonance-board price rules using data through t only."""
    if len(history) < 253:
        return {}
    from scripts import resonance_board as rb

    d = history
    c, h, low, v = d["Close"], d["High"], d["Low"], d["Volume"]
    last = float(c.iloc[-1])
    m20, m50, m200 = (c.rolling(n).mean().iloc[-1] for n in (20, 50, 200))
    ma = 1 if last > m20 > m50 and last > m200 else -1 if last < m20 < m50 and last < m200 else 0
    change = c.diff()
    rsi = 100 - 100 / (1 + change.clip(lower=0).ewm(alpha=1 / 14).mean()
                       / (-change.clip(upper=0)).ewm(alpha=1 / 14).mean())
    r = float(rsi.iloc[-1])
    rsi_signal = 1 if 50 <= r <= 75 else -1 if r < 45 else 0
    fast, slow = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    hist = (fast - slow) - (fast - slow).ewm(span=9, adjust=False).mean()
    macd = 1 if hist.iloc[-1] > 0 and hist.iloc[-1] >= hist.iloc[-2] else -1 if hist.iloc[-1] < 0 and hist.iloc[-1] <= hist.iloc[-2] else 0
    y = c.tail(40).to_numpy()
    slope, intercept = np.polyfit(np.arange(len(y)), y, 1)
    fit = slope * (len(y) - 1) + intercept
    trend = 1 if slope > 0 and last >= fit else -1 if slope < 0 and last <= fit else 0
    levels = rb.inst_levels(d)
    hi_cost, lo_cost, poc = levels["高点成本"], levels["低点成本"], levels["密集区"]
    inst = 1 if last > max(hi_cost, poc) else -1 if last < min(lo_cost, poc) else 0
    recent = d.tail(10)
    upv = recent["Volume"][recent["Close"].diff() > 0].mean()
    dnv = recent["Volume"][recent["Close"].diff() <= 0].mean()
    volume = 0 if not (np.isfinite(upv) and np.isfinite(dnv)) else 1 if upv > dnv * 1.1 else -1 if dnv > upv * 1.1 else 0
    sp = spy_close.reindex(c.index).ffill()
    rel20 = last / c.iloc[-21] - sp.iloc[-1] / sp.iloc[-21]
    rel60 = last / c.iloc[-61] - sp.iloc[-1] / sp.iloc[-61]
    relative = 1 if rel20 > 0 and rel60 > 0 else -1 if rel20 < 0 and rel60 < 0 else 0
    adx, pdi, ndi = rb.adx(d)
    av = float(adx.iloc[-1])
    adx_signal = 1 if av >= 25 and pdi.iloc[-1] > ndi.iloc[-1] else -1 if av >= 25 and ndi.iloc[-1] > pdi.iloc[-1] else 0
    wyckoff = rb.wyckoff(d)
    ratio = rb.updown_vol(d)
    rs_raw = rb.rs_raw(c)
    distance_high = last / h.tail(252).max() - 1
    return {
        "均线": ma, "RSI": rsi_signal, "MACD": macd, "趋势线": trend,
        "机构支撑阻力": inst, "成交量": volume, "相对强度": relative, "ADX": adx_signal,
        "8指标多头数": sum(value == 1 for value in (ma, rsi_signal, macd, trend, inst, volume, relative, adx_signal)),
        "威科夫信号": bool(any(tag in wyckoff for tag in ("SOS", "LPS", "弹簧"))),
        "威科夫派发": bool(wyckoff.startswith("派发")), "量价比": ratio,
        "趋势模板": False, "RS原始": rs_raw, "离52周高": distance_high,
    }


def technical_signal_panels(panel: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], None]:
    """Vectorized replay of the existing eight technical rules on Alpaca OHLCV."""
    c, h, low, v = (panel[name].astype(float) for name in ("Close", "High", "Low", "Volume"))
    spy = c["SPY"].ffill()
    out: dict[str, pd.DataFrame] = {}

    m20, m50, m200 = (c.rolling(n, min_periods=n).mean() for n in (20, 50, 200))
    out["均线"] = pd.DataFrame(np.select(
        [(c.gt(m20) & m20.gt(m50) & c.gt(m200)), (c.lt(m20) & m20.lt(m50) & c.lt(m200))],
        [1, -1], default=0), index=c.index, columns=c.columns).astype("int8")

    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14).mean()
    rsi = 100 - 100 / (1 + gain / loss)
    out["RSI"] = pd.DataFrame(np.select([rsi.ge(50) & rsi.le(75), rsi.lt(45)], [1, -1], default=0),
                              index=c.index, columns=c.columns).astype("int8")

    fast, slow = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = fast - slow
    hist = macd - macd.ewm(span=9, adjust=False).mean()
    out["MACD"] = pd.DataFrame(np.select(
        [hist.gt(0) & hist.ge(hist.shift(1)), hist.lt(0) & hist.le(hist.shift(1))],
        [1, -1], default=0), index=c.index, columns=c.columns).astype("int8")

    # Exact rolling OLS slope and fitted endpoint for x=0..39, updated in
    # O(number of sessions × symbols), rather than fitting 1.2M tiny arrays.
    n, center, denom = 40, 19.5, 5330.0
    vals = c.to_numpy(dtype=float)
    filled = np.nan_to_num(vals, nan=0.0)
    sums = c.fillna(0.0).rolling(n, min_periods=n).sum().to_numpy(dtype=float)
    counts = c.notna().rolling(n, min_periods=n).sum().to_numpy(dtype=float)
    weighted = np.zeros(c.shape[1], dtype=float)
    slope = np.full(c.shape, np.nan, dtype=float)
    fit = np.full(c.shape, np.nan, dtype=float)
    weights = np.arange(n, dtype=float)[:, None]
    for i in range(n - 1, len(c)):
        if i == n - 1:
            weighted = (filled[:n] * weights).sum(axis=0)
        else:
            weighted = weighted - sums[i - 1] + filled[i - n] + (n - 1) * filled[i]
        ok = counts[i] == n
        slope[i, ok] = (weighted[ok] - center * sums[i, ok]) / denom
        fit[i, ok] = sums[i, ok] / n + slope[i, ok] * center
    out["趋势线"] = pd.DataFrame(np.select(
        [(slope > 0) & (vals >= fit), (slope < 0) & (vals <= fit)],
        [1, -1], default=0), index=c.index, columns=c.columns).astype("int8")

    change = c.diff()
    upv = v.where(change.gt(0)).rolling(9, min_periods=1).mean()
    dnv = v.where(change.le(0)).rolling(9, min_periods=1).mean()
    out["成交量"] = pd.DataFrame(np.select(
        [upv.gt(dnv * 1.1), dnv.gt(upv * 1.1)], [1, -1], default=0),
        index=c.index, columns=c.columns).astype("int8")

    rel20 = c.div(c.shift(20)) - spy.div(spy.shift(20), axis=0).to_numpy()[:, None]
    rel60 = c.div(c.shift(60)) - spy.div(spy.shift(60), axis=0).to_numpy()[:, None]
    out["相对强度"] = pd.DataFrame(np.select(
        [rel20.gt(0) & rel60.gt(0), rel20.lt(0) & rel60.lt(0)], [1, -1], default=0),
        index=c.index, columns=c.columns).astype("int8")

    up, dn = h.diff(), -low.diff()
    pdm = up.where((up > dn) & (up > 0), 0.0)
    ndm = dn.where((dn > up) & (dn > 0), 0.0)
    tr = pd.concat([h - low, (h - c.shift()).abs(), (low - c.shift()).abs()],
                   keys=["a", "b", "c"]).groupby(level=1).max()
    # resonance_board.adx uses pandas' default adjust=True for Wilder smoothing.
    atr = tr.ewm(alpha=1 / 14).mean()
    pdi = 100 * pdm.ewm(alpha=1 / 14).mean() / atr
    ndi = 100 * ndm.ewm(alpha=1 / 14).mean() / atr
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)
    adx = dx.ewm(alpha=1 / 14).mean()
    out["ADX"] = pd.DataFrame(np.select(
        [adx.ge(25) & pdi.gt(ndi), adx.ge(25) & ndi.gt(pdi)], [1, -1], default=0),
        index=c.index, columns=c.columns).astype("int8")

    high52 = h.rolling(252, min_periods=200).max()
    low52 = low.rolling(252, min_periods=200).min()
    m150 = c.rolling(150, min_periods=150).mean()
    template7 = ((c > m50) & (m50 > m150) & (m150 > m200)
                 & (c > m200) & (m200 > m200.shift(21))
                 & (c >= low52 * 1.30) & (c >= high52 * 0.75))
    distance_high = c / h.rolling(252, min_periods=200).max() - 1
    out["template7"] = template7
    out["distance_high"] = distance_high
    return out, None


def institution_wyckoff_row(history: pd.DataFrame) -> dict:
    """Calculate only the non-vectorizable institutional level and Wyckoff rules."""
    if len(history) < 130:
        return {}
    x = history.tail(60)
    h, low, c, v = (x[name].to_numpy(dtype=float) for name in ("High", "Low", "Close", "Volume"))
    tp = (h + low + c) / 3
    bins = np.linspace(float(low.min()), float(h.max()), 31)
    bin_id = np.clip(np.searchsorted(bins, tp, side="right") - 1, 0, 29)
    vol_by_bin = np.bincount(bin_id, weights=v, minlength=30)
    poc = float((bins[np.argmax(vol_by_bin)] + bins[np.argmax(vol_by_bin) + 1]) / 2)
    low_i, high_i = int(np.argmin(low)), int(np.argmax(h))
    recent = history.tail(21)
    recent_close, recent_volume = recent["Close"].to_numpy(dtype=float), recent["Volume"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        low_cost = float(np.sum(tp[low_i:] * v[low_i:]) / np.sum(v[low_i:]))
        high_cost = float(np.sum(tp[high_i:] * v[high_i:]) / np.sum(v[high_i:]))
        ratio = float(recent_volume[1:][np.diff(recent_close) > 0].sum()
                      / recent_volume[1:][np.diff(recent_close) < 0].sum())
    last = float(c[-1])
    inst = 1 if last > max(high_cost, poc) else -1 if last < min(low_cost, poc) else 0

    all_c, all_h, all_l, all_v = (history[name].to_numpy(dtype=float)
                                   for name in ("Close", "High", "Low", "Volume"))
    rh, rl = float(all_h[-61:-1].max()), float(all_l[-61:-1].min())
    zone = ""
    signal = False
    if rh / rl - 1 <= 0.30:
        before = all_c[-61] / all_c[-121] - 1
        vm = pd.Series(all_v).rolling(50).mean().to_numpy()
        pct = all_c[1:] / all_c[:-1] - 1
        pct = np.r_[np.nan, pct]
        if before <= -0.10:
            zone = "吸筹区"
            sc = ((all_v[-60:] >= 2 * vm[-60:]) & (pct[-60:] <= -0.03)
                  & (all_l[-60:] <= rl * 1.03)).any()
            spring = ((all_l[-10:] < rl * 1.0001) & (all_c[-10:] > rl)).any() and all_l[-1] > rl
            sos = all_c[-1] > rh and all_v[-1] >= 1.3 * vm[-1]
            lps = (all_c[-10:-1] > rh).any() and all_c[-1] >= rh * 0.98
            signal = bool(spring or sos or (not sos and lps))
        elif before >= 0.10:
            zone = "派发区"
            bc = ((all_v[-60:] >= 2 * vm[-60:]) & (pct[-60:] >= 0.03)
                  & (all_h[-60:] >= rh * 0.97)).any()
            utad = ((all_h[-10:] > rh * 0.9999) & (all_c[-10:] < rh)).any() and all_h[-1] < rh
            sow = all_c[-1] < rl and all_v[-1] >= 1.3 * vm[-1]
            lpsy = (all_c[-10:-1] < rl).any() and all_c[-1] <= rl * 1.02
            # BC/UTAD/SOW/LPSY describe distribution but do not count as bullish Wyckoff entries.
            _ = bc, utad, sow, lpsy
    return {"机构支撑阻力": inst, "威科夫信号": signal,
            "威科夫派发": zone == "派发区", "量价比": ratio}

