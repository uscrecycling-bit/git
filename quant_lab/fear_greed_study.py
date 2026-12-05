"""Point-in-time inputs and frozen comparisons for the fear/greed study."""
from math import erfc, sqrt

import numpy as np
import pandas as pd

from quant_lab import fear_greed as fg, fundamentals_pit as fp
from quant_lab.backtest_utils import newey_west_t

SPLIT = pd.Timestamp("2021-01-01")
HORIZONS = (20, 60)
COST = 0.001
MARKET_OPTION = "期权 Put/Call"


def option_asof(observed, sessions, carry=0):
    # End-of-day archives without publication timestamps first become usable next session.
    values = observed.reindex(sessions)
    return (values.ffill(limit=carry) if carry else values).shift()


def historical_scores(raw, score_func, core):
    normalized = fg.normalized(raw)
    warmed = raw.notna().astype(int).shift(fill_value=0).rolling(fg.WIN).sum().eq(fg.WIN)
    ready = normalized.where(warmed)
    fixed = ready[list(core)]
    return pd.DataFrame({
        "score": score_func(normalized), "research_score": score_func(fixed).where(fixed.notna().all(axis=1)),
        "coverage": normalized.count(axis=1), "warmup": ~warmed[list(core)].all(axis=1),
    }).join(normalized.mul(100)).join(ready.mul(100).add_suffix("_warmed"))


def turn(score, *, upwards=True):
    """First observable reversal within the five-session window."""
    if not upwards:
        score = 100 - score
    prior = score.rolling(5, min_periods=5).min()
    ready = score.sub(prior).ge(5) & prior.le(25)
    return ready & ~ready.shift(fill_value=False) & score.diff().gt(0)


def spaced(event, gap=20):
    previous = -gap
    keep = np.zeros(len(event), dtype=bool)
    for pos in np.flatnonzero(event.fillna(False).to_numpy(bool)):
        if pos - previous >= gap:
            keep[pos] = True
            previous = pos
    return pd.Series(keep, index=event.index)


def stage(close):
    """Same 30-week classification as the live board, with partial weeks using only today's close."""
    weekly = close.resample("W-FRI").last().dropna()
    week = close.index.to_period("W-FRI").end_time.normalize()
    prev = weekly.rolling(29).sum().shift().reindex(week).set_axis(close.index)
    ma = (prev + close) / 30
    previous_ma = weekly.rolling(30).mean().shift(5).reindex(week).set_axis(close.index)
    slope = ma / previous_ma - 1
    previous_price = weekly.shift(26).reindex(week).set_axis(close.index)
    trend = close / previous_price - 1
    above = close.gt(ma)
    flat = slope.abs().lt(.015)
    return pd.Series(np.select(
        [flat & trend.gt(.10), flat & trend.lt(-.10), flat, slope.gt(0) & above, slope.lt(0) & ~above],
        [3, 1, np.where(above, 3, 1), 2, 4],
        default=np.where(slope.gt(0), 3, 1)), index=close.index).where(slope.notna())


def distress_events(facts):
    tags = {
        "assets": fp.ASSET_TAGS, "current_assets": ["AssetsCurrent"],
        "current_liabilities": ["LiabilitiesCurrent"], "liabilities": ["Liabilities"],
        "retained": ["RetainedEarningsAccumulatedDeficit"], "sales": fp.REV_TAGS,
        "operating": ["OperatingIncomeLoss"], "interest": ["InterestExpense", "InterestAndDebtExpense"],
        "pretax": ["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
                   "IncomeLossFromContinuingOperationsBeforeIncomeTaxesDomestic"],
    }
    pieces = {}
    for name, candidates in tags.items():
        raw = fp._rows(facts, candidates, "USD")
        section = fp._duration(raw, 350, 380) if name in {"sales", "operating", "interest", "pretax"} else fp._instant(raw)
        pieces[name] = section.set_index("end")[["val", "filed"]].rename(
            columns={"val": name, "filed": name + "_filed"})
    data = pd.concat(pieces.values(), axis=1)
    data["ebit"] = (data["pretax"] + data["interest"]).where(
        data[["pretax", "interest"]].notna().all(axis=1))
    need = list(pieces)
    need.remove("pretax")
    need.remove("interest")
    need.remove("operating")
    data = data.dropna(subset=need + ["ebit"])
    data = data.loc[data.assets.gt(0) & data.liabilities.gt(0)]
    dates = [x + "_filed" for x in need + ["interest", "pretax"]]
    data["filed"] = data[dates].max(axis=1)
    data["base"] = (1.2 * (data.current_assets - data.current_liabilities)
                    + 1.4 * data.retained + 3.3 * data.ebit + data.sales) / data.assets
    return data[["filed", "base", "liabilities"]]


def next_session_inputs(events, field, dates):
    return fp.asof_panel(events, field, dates - pd.Timedelta(days=1), 449).set_axis(dates)


def technical_confirmations(d):
    close, low, volume = d["Close"], d["Low"], d["Volume"]
    move = close.diff()
    rsi = 100 - 100 / (1 + move.clip(lower=0).ewm(alpha=1 / 14).mean()
                       / (-move.clip(upper=0)).ewm(alpha=1 / 14).mean())
    sma = close.rolling(5).mean()
    old_close, old_rsi = close.shift(5).rolling(35), rsi.shift(5).rolling(35)
    prior_low = low.shift(1).rolling(60).min()
    return {
        "F5b-5日线": close.gt(sma) & close.shift().le(sma.shift()),
        "F5b-底背离": close.le(close.rolling(20).min()) & close.lt(old_close.min()) & rsi.gt(old_rsi.min() + 2),
        "F5b-弹簧": low.lt(prior_low) & close.gt(prior_low) & volume.ge(1.3 * volume.rolling(50).mean()),
        "F5e-顶背离": close.ge(close.rolling(20).max()) & close.gt(old_close.max()) & rsi.lt(old_rsi.max() - 2),
    }


def net_returns(opens, closes, horizon):
    # Keep a paused/delisted security on the last available close within its intended holding period.
    entry = opens.shift(-1)
    last = closes.ffill(limit=horizon - 1).shift(-horizon)
    net = (last / entry.where(entry.gt(0))) * ((1 - COST) / (1 + COST)) - 1
    return net.replace([np.inf, -np.inf], np.nan)


def phase_dates(index, horizon):
    timeline = pd.Series(index, index=index)
    exit_date = timeline.shift(-horizon)
    return {
        "发现": exit_date.lt(SPLIT),
        "验证": timeline.shift(-1).ge(SPLIT) & exit_date.notna(),
    }


def daily_stats(returns, horizon):
    day = returns.mean(axis=1) if isinstance(returns, pd.DataFrame) else returns
    n = int(returns.count().sum()) if isinstance(returns, pd.DataFrame) else int(returns.count())
    return n, int(day.count()), day.mean(), newey_west_t(day.fillna(0) * len(day) / max(1, day.count()), horizon - 1)


def difference(group, control, horizon):
    """Each calendar day contributes its centered impact on each group's equally weighted average."""
    group, control = group.align(control, join="outer")
    n, m = int(group.count()), int(control.count())
    if not n or not m:
        return n, m, np.nan, np.nan
    spread = group.mean() - control.mean()
    impact = ((group - group.mean()).fillna(0) * len(group) / n
              - (control - control.mean()).fillna(0) * len(group) / m)
    return n, m, spread, newey_west_t(impact + spread, horizon - 1)


def passes(discovery, validation):
    a, b, v, t = validation
    return (min(discovery[:2]) >= 12 and min(a, b) >= 20 and discovery[2] > 0 and v > 0
            and np.isfinite(t) and 20 * erfc(abs(t) / sqrt(2)) < 0.01)
