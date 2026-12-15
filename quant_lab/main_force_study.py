"""Historical reconstruction and validation of main-force-board labels."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from quant_lab.backtest_utils import newey_west_t, split_cohorts

HORIZONS = (5, 20, 60)
ONE_WAY_COST = 0.001


def kline_features(kline: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Recreate scripts/main_force_board.py footprint components as-of each close."""
    required = {"date", "Open", "High", "Low", "Close", "Volume"}
    if not required.issubset(kline.columns):
        raise ValueError(f"K-line missing columns: {sorted(required - set(kline.columns))}")
    x = kline.copy().sort_values("date").drop_duplicates("date", keep="last").set_index("date")
    c, h, l, v = (pd.to_numeric(x[col], errors="coerce") for col in ("Close", "High", "Low", "Volume"))
    d = c.diff()
    up = v.where(d > 0, 0.0)
    down = v.where(d < 0, 0.0)
    ud = up.rolling(50, min_periods=50).sum().div(down.rolling(50, min_periods=50).sum().replace(0, np.nan))
    rng = (h - l).replace(0, np.nan)
    mfv = ((c - l) - (h - c)).div(rng).mul(v)
    cmf = mfv.rolling(20, min_periods=20).sum().div(v.rolling(20, min_periods=20).sum().replace(0, np.nan))
    obv = (np.sign(d).fillna(0) * v).cumsum()
    obv_change = (obv - obv.shift(20)).div(v.rolling(20, min_periods=20).sum().replace(0, np.nan))
    price_change = c.div(c.shift(20)).sub(1)
    vm = v.rolling(50, min_periods=50).mean()
    big = v.ge(1.5 * vm)
    inst = ((d.gt(0) & big).astype(int).rolling(10, min_periods=10).sum()
            - (d.lt(0) & big).astype(int).rolling(10, min_periods=10).sum())
    ud_score = pd.Series(np.select([ud.ge(1.2), ud.le(.8)], [1, -1], default=0), index=x.index)
    cmf_score = pd.Series(np.select([cmf.gt(.05), cmf.lt(-.05)], [1, -1], default=0), index=x.index)
    obv_score = pd.Series(np.select([price_change.lt(0) & obv_change.gt(.05),
                                     price_change.gt(0) & obv_change.lt(-.05)], [1, -1], default=0), index=x.index)
    inst_score = pd.Series(np.select([inst.ge(2), inst.le(-2)], [1, -1], default=0), index=x.index)
    score = ud_score + cmf_score + obv_score + inst_score
    out = pd.DataFrame({"date": x.index, "ticker": ticker, "ud_score": ud_score,
                        "cmf_score": cmf_score, "obv_score": obv_score,
                        "inst_score": inst_score, "score": score,
                        "up50": c.gt(c.rolling(50, min_periods=50).mean()),
                        "close_change_5": c.div(c.shift(5)).sub(1),
                        "Open": pd.to_numeric(x["Open"], errors="coerce")})
    out.loc[c.rolling(70, min_periods=70).count().fillna(0).to_numpy() < 70,
            ["ud_score", "cmf_score", "obv_score", "inst_score", "score"]] = np.nan
    return out.reset_index(drop=True)


def flow_features(flow: pd.DataFrame, kfeatures: pd.DataFrame) -> pd.DataFrame:
    """Rebuild flow labels, double confirmation, resonance money and split-flow factors."""
    required = {"date", "ticker", "大单净买", "拆单净买", "主动净流入", "成交额"}
    if not required.issubset(flow.columns):
        raise ValueError(f"flow missing columns: {sorted(required - set(flow.columns))}")
    x = flow.copy()
    x["date"] = pd.to_datetime(x["date"], errors="coerce").dt.tz_localize(None).dt.normalize()
    x["ticker"] = x["ticker"].astype(str).str.upper()
    for col in ("大单净买", "拆单净买", "主动净流入", "成交额"):
        x[col] = pd.to_numeric(x[col], errors="coerce")
    x = x.dropna(subset=["date", "ticker"]).sort_values(["ticker", "date"])
    rows = []
    k_by_ticker = {ticker: group.set_index("date")[["up50", "score"]]
                   for ticker, group in kfeatures.groupby("ticker", observed=True, sort=False)}
    for ticker, g in x.groupby("ticker", sort=True):
        if ticker not in k_by_ticker:
            continue
        g = g.drop_duplicates("date", keep="last").set_index("date").sort_index()
        big5 = g["大单净买"].rolling(5, min_periods=5).sum()
        split5 = g["拆单净买"].rolling(5, min_periods=5).sum()
        total5 = g["成交额"].rolling(5, min_periods=5).sum().where(lambda s: s > 0)
        total20 = g["成交额"].rolling(20, min_periods=20).sum().where(lambda s: s > 0)
        ret5 = g["收盘"].astype(float).div(g["收盘"].astype(float).shift(5)).sub(1) if "收盘" in g else pd.Series(np.nan, index=g.index)
        pct = big5.div(g["成交额"].rolling(20, min_periods=20).mean() * 5).mul(100)
        krows = k_by_ticker[ticker].reindex(g.index)
        above50 = krows["up50"].to_numpy()
        score = krows["score"].to_numpy()
        label = np.full(len(g), "", dtype=object)
        active = pct.abs() >= .3
        for i, (b, r, up) in enumerate(zip(big5, ret5, above50)):
            if not np.isfinite(b) or not np.isfinite(r) or not np.isfinite(pct.iloc[i]):
                continue
            if not active.iloc[i]:
                label[i] = "中性"
                continue
            if b > 0 and r < 0:
                label[i] = "吸筹"
            elif b > 0:
                label[i] = "拉升" if bool(up) else "资金先行"
            elif b < 0 and r > 0:
                label[i] = "派发"
            elif b < 0:
                label[i] = "出逃" if up is False or (isinstance(up, (np.bool_, bool)) and not up) else "流出"
            else:
                label[i] = "中性"
        score = np.asarray(score, dtype=float)
        double = np.where(np.isin(label, ["吸筹", "拉升", "资金先行"]) & (score >= 2), "买",
                          np.where(np.isin(label, ["出逃", "派发", "流出"]) & (score <= -2), "卖", ""))
        block = pd.DataFrame({"date": g.index, "ticker": ticker, "flow_label": label,
                              "double_confirm": double,
                              "resonance_money": big5.div(total5),
                              "large_only": big5.div(total20), "split_only": split5.div(total20),
                              "combined": (big5 + split5).div(total20),
                              "active": active.to_numpy()})
        rows.append(block)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def label_returns(kline: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Per-ticker forward returns from t+1 open to t+1+h open, after two 10bp costs."""
    if horizon < 1:
        raise ValueError("horizon must be positive")
    sessions = pd.DatetimeIndex(kline.date.unique()).sort_values()
    rows = []
    for ticker, group in kline.groupby("ticker", observed=True, sort=False):
        group = group.drop_duplicates("date", keep="last").sort_values("date")
        observed = pd.DatetimeIndex(group.date)
        opens = pd.to_numeric(group.set_index("date")["Open"], errors="coerce").reindex(sessions)
        entry, exit_ = opens.shift(-1), opens.shift(-(horizon + 1))
        ret = exit_.div(entry).mul((1 - ONE_WAY_COST) ** 2).sub(1)
        rows.append(pd.DataFrame({"date": observed, "ticker": ticker,
                                  "net_return": ret.reindex(observed).to_numpy()}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["date", "ticker", "net_return"])


def attach_excess(returns: pd.DataFrame) -> pd.DataFrame:
    """Use the same date's equal-weight return over the available study pool."""
    x = returns
    benchmark = x.groupby("date").net_return.mean()
    x["excess"] = x.net_return - x.date.map(benchmark)
    return x


def cohort(frame: pd.DataFrame, sessions: pd.DatetimeIndex, split: pd.Timestamp,
           horizon: int) -> pd.DataFrame:
    if frame.empty:
        return frame.assign(cohort=pd.Series(dtype=str))
    d, v = split_cohorts(pd.DatetimeIndex(frame.date), None, split,
                         sessions=pd.DatetimeIndex(sessions), holding_sessions=horizon)
    out = frame
    out["cohort"] = np.select([d, v], ["discovery", "validation"], default="boundary")
    return out


def _p(t: float) -> float:
    return float(math.erfc(abs(t) / math.sqrt(2))) if np.isfinite(t) else float("nan")


def group_result(frame: pd.DataFrame, mask: pd.Series | np.ndarray,
                 horizon: int, cohort_name: str) -> dict:
    x = frame.loc[np.asarray(mask) & frame.cohort.eq(cohort_name)].dropna(subset=["excess"])
    daily = x.groupby("date").excess.mean()
    t = newey_west_t(daily, horizon - 1) if len(x) >= 30 and len(daily) >= 30 else np.nan
    return {"n": int(len(x)), "dates": int(x.date.nunique()),
            "mean": float(x.excess.mean()) if len(x) else np.nan,
            "win": float(x.excess.gt(0).mean()) if len(x) else np.nan,
            "nw_t": float(t), "p": _p(t)}


def batch_group_results(frame: pd.DataFrame, columns: tuple[str, ...], horizon: int) -> dict:
    """Compute grouped label statistics in a few groupby passes, not per-bucket scans."""
    x = frame.loc[frame.cohort.isin(["discovery", "validation"])].dropna(subset=["excess"])
    results = {}
    for col in columns:
        summary = x.groupby(["cohort", col], observed=True).excess.agg(
            n="size", mean="mean", win=lambda s: float(s.gt(0).mean()))
        daily = x.groupby(["cohort", col, "date"], observed=True).excess.mean()
        for (phase, level), row in summary.iterrows():
            series = daily.loc[(phase, level)]
            t = newey_west_t(series, horizon - 1) if row["n"] >= 30 and len(series) >= 30 else np.nan
            results[(col, level, phase)] = {"n": int(row["n"]), "dates": int(len(series)),
                                            "mean": float(row["mean"]), "win": float(row["win"]),
                                            "nw_t": float(t), "p": _p(t)}
    return results

