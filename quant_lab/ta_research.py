"""Causal signal events and execution for the preregistered technical study."""
from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np
import pandas as pd

from quant_lab import fear_greed, full_report_calibration as cal

SPLIT = pd.Timestamp("2021-01-01")
COST = .001
SEED = 20261205
HORIZONS = (5, 10, 20, 60)
ARM = {"双底": 1, "双顶": -1, "上升三角形": 1, "下降三角形": -1}
PATTERN = re.compile(r"(?:颈线|底边|顶边) (?:≈ )?([\d.]+)，(已突破颈线|已跌破颈线|已向上突破|已向下跌破).*量度目标 ≈ ([\d.]+)")


@dataclass(frozen=True)
class Event:
    test: str
    signal: int
    group: str
    side: int = 1
    level: float = np.nan
    target: float = np.nan
    match: int = -1


def frame_on_calendar(frame, calendar):
    return frame.loc[~frame.index.duplicated(keep="last")].reindex(calendar)


def fund_confirmation(flow, dates):
    if flow.empty:
        return pd.Series(np.nan, index=dates)
    rows = frame_on_calendar(flow, dates)
    ratio = rows["大单净买"] / rows["成交额"].where(rows["成交额"].gt(0))
    window = ratio.rolling(4)
    return (window.min().gt(0).astype(int) - window.max().lt(0).astype(int)).where(window.count().eq(4))


def options_confirmation(history, dates):
    if history.empty:
        return pd.Series(np.nan, index=dates)
    pc = history.loc[~history.index.duplicated(keep="last"), "PC成交"].sort_index().dropna()
    median = pc.shift().rolling(60, min_periods=30).median()
    flag = pc.lt(median).astype(float).where(median.notna())
    return flag.reindex(dates).shift(1)


def historical_support(prices):
    """Prior close's 60-day low-anchored VWAP and volume node."""
    h, l, c, v = (prices[k].to_numpy() for k in ("High", "Low", "Close", "Volume"))
    avwap, node = np.full(len(c), np.nan), np.full(len(c), np.nan)
    for i in range(60, len(c)):
        a = i - 60
        hi, lo, close, vol = h[a:i], l[a:i], c[a:i], v[a:i]
        if not (np.isfinite(np.r_[hi, lo, close, vol]).all() and (vol > 0).all() and close[-1] > 0):
            continue
        anchor = lo.argmin()
        typ = (hi + lo + close) / 3
        avwap[i] = np.average(typ[anchor:], weights=vol[anchor:])
        step = close[-1] * .005
        if hi.max() <= lo.min():
            continue
        edges = np.arange(lo.min(), hi.max() + step, step)
        centers = (edges[:-1] + edges[1:]) / 2
        if not len(centers):
            continue
        lo_bin = centers.searchsorted(lo)
        hi_bin = centers.searchsorted(hi, side="right") - 1
        missing = lo_bin > hi_bin
        nearest = np.rint(((lo + hi) / 2 - centers[0]) / step).astype(int).clip(0, len(centers) - 1)
        lo_bin[missing] = hi_bin[missing] = nearest[missing]
        change = np.zeros(len(centers) + 1)
        weight = vol / (hi_bin - lo_bin + 1)
        np.add.at(change, lo_bin, weight)
        np.add.at(change, hi_bin + 1, -weight)
        node[i] = centers[change[:-1].cumsum().argmax()]
    return {"VWAP": pd.Series(avwap, index=prices.index), "成交密集区": pd.Series(node, index=prices.index)}


def support_signals(prices, level):
    c, low, high = prices["Close"], prices["Low"], prices["High"]
    touch = low.le(level * 1.01) & high.ge(level * .99)
    first = touch & touch.shift(1, fill_value=False).rolling(10, min_periods=10).sum().eq(0)
    retest = first & c.shift().gt(level * 1.01) & c.ge(level * .99)
    broke = c.lt(level * .99) & c.shift().ge(level * .99)
    return retest, broke


def breakouts(prices, n):
    pivot = prices["High"].shift().rolling(n).max()
    close = prices["Close"]
    # Check the previous close against the then-current window, never tomorrow's threshold.
    crossed = close.gt(pivot) & ~close.shift().gt(pivot.shift())
    return crossed, pivot


def retest_at(prices, i, level):
    end = min(len(prices), i + 11)
    for j in range(i + 1, end):
        low, high, close = prices["Low"].iloc[j], prices["High"].iloc[j], prices["Close"].iloc[j]
        if not np.isfinite(low + high + close):
            return None
        if close < level * .99:
            return None
        if low <= level * 1.01 and high >= level * .99:
            return j
    return None


def confirmation_group(fund, volume, side):
    if pd.isna(fund) or pd.isna(volume):
        return None
    return f"{int(fund == side)}{int(volume >= 1.5)}"


def pattern_events(prices, patterns):
    seen = {}
    for i in range(89, len(prices)):
        window = prices.iloc[i-89:i+1]
        if window[["High", "Low", "Close"]].isna().any().any():
            continue
        fresh = []
        for name, text in patterns(window, scoring_only=True):
            hit = PATTERN.search(text) if name in ARM else None
            if not hit:
                continue
            line, target = float(hit[1]), float(hit[3])
            side = ARM[name]
            key = name, text[:hit.start(2)], target
            if i - seen.get(key, -100) >= 90 and side * (target - line) > 0:
                fresh.append((name, side, line, target))
                seen[key] = i
        for name, side, line, target in fresh:
            yield Event("T9" if name.startswith("双") else "T10", i, name, side, line, target)


def gap_events(prices):
    previous = prices["Close"].shift()
    opening = prices["Open"] / previous - 1
    up = opening.gt(.02) & prices["Low"].gt(previous)
    down = opening.lt(-.02) & prices["High"].lt(previous)
    for flag, side in [(up, 1), (down, -1)]:
        for i in np.flatnonzero(flag):
            yield Event("T8", i, "向上" if side > 0 else "向下", side, previous.iloc[i])


def generate(prices, spy, flow, options, patterns, universe=None):
    index = prices.index
    fund = fund_confirmation(flow, index)
    opt = options_confirmation(options, index)
    sentiment = cal.stock_sentiment(fear_greed.score(fear_greed.components(prices, benchmark=spy)))
    ratio = prices["Volume"] / prices["Volume"].shift().rolling(50).mean().replace(0, np.nan)
    distance = prices["Close"] / prices["High"].rolling(252).max()
    counts = {"E2 原技术突破": 0, "E2 有首回踩": 0, "E7 原技术突破": 0, "E7 完整覆盖": 0,
              "E1 原技术突破": 0, "E1 完整覆盖": 0, "E5 原技术破位": 0, "E5 完整覆盖": 0}
    yield from (Event("T5", i, group) for group, mask in (("高位", distance.ge(.95)), ("低位", distance.le(.70))) for i in np.flatnonzero(mask))
    for n in (20, 55):
        base, pivot = breakouts(prices, n)
        for i in np.flatnonzero(base):
            level = pivot.iloc[i]
            volume = ratio.iloc[i]
            flag = fund.iloc[i]
            counts["E1 原技术突破"] += 1
            if pd.notna(volume):
                yield Event(f"T6/{n}", i, "放量" if volume >= 1.5 else "不放量", level=level)
            if pd.notna(flag):
                counts["E1 完整覆盖"] += 1
                yield Event(f"E1/{n}", i, "确认" if flag > 0 else "对照", level=level)
            counts["E2 原技术突破"] += 1
            j = retest_at(prices, i, level)
            if j is not None and pd.notna(volume) and pd.notna(ratio.iloc[j]):
                counts["E2 有首回踩"] += 1
                yield Event(f"E2/{n}", j, f"{int(volume>=1.5)}{int(ratio.iloc[j]<=.8)}", level=level)
            if n == 20:
                counts["E7 原技术突破"] += 1
                mood, hedge = sentiment.iloc[i], opt.iloc[i]
                if not any(pd.isna(k) for k in (volume, flag, mood, hedge)):
                    counts["E7 完整覆盖"] += 1
                    bits = f"{int(flag>0)}{int(volume>=1.5)}{int(mood==1)}{int(hedge)}"
                    yield Event("E7", i, bits, level=level)

    rng = np.random.default_rng(SEED)
    source = universe.to_numpy() if universe is not None else np.ones(len(index))
    for kind, level in historical_support(prices).items():
        bounce, broke = support_signals(prices, level)
        control = level.notna() & ~bounce & prices["Close"].ge(level * .99)
        matches = pd.Series(False, index=index)
        for i in np.flatnonzero(bounce & (source != 0)):
            month = index[i].to_period("M")
            allowed = np.flatnonzero(control & ~matches & (index.to_period("M") == month) & (source == source[i]))
            # Match within month and fold using already defined dates and events, without realized labels.
            allowed = allowed[(index[allowed] < SPLIT) == (index[i] < SPLIT)]
            if len(allowed):
                j = int(rng.choice(allowed))
                matches.iloc[j] = True
                yield Event("T7/"+kind, i, "触碰", level=level.iloc[i], match=i)
                yield Event("T7/"+kind, j, "随机", level=level.iloc[j], match=i)
        for i in np.flatnonzero(broke):
            counts["E5 原技术破位"] += 1
            group = confirmation_group(fund.iloc[i], ratio.iloc[i], -1)
            if group is not None:
                counts["E5 完整覆盖"] += 1
                yield Event("E5/"+kind, i, group, -1, level.iloc[i])
    yield from gap_events(prices)
    for event in pattern_events(prices, patterns):
        yield event
        if event.group == "双顶":
            counts["E5 原技术破位"] += 1
            group = confirmation_group(fund.iloc[event.signal], ratio.iloc[event.signal], -1)
            if group is not None:
                counts["E5 完整覆盖"] += 1
                yield Event("E5/双顶", event.signal, group, -1, event.level)
    yield counts


def windows(test):
    k = test.split("/")[0]
    return {"T5": (20, 60), "T6": (20, 60), "T7": (5, 10), "T8": (5, 20),
            "T9": (60,), "T10": (60,), "E1": (20, 60), "E2": (20, 60),
            "E5": (5, 20), "E7": (5, 20)}[k]


def forward(prices, h, side):
    entry = prices["Open"].shift(-1)
    close = prices["Close"]
    # Restrict the proxy close to the holding window.
    px = close.ffill(limit=h-1).shift(-h) if h > 1 else close.shift(-1)
    valid = entry.gt(0) & px.gt(0)
    pnl = (side * (px - entry) - COST * (px + entry)) / entry
    return pnl.where(valid), close.shift(-h).isna()


def evaluate_path(event, path, complete=True):
    k, level = event.test.split("/")[0], event.level
    if k not in {"T6", "T7", "T8", "T9", "T10", "E1"}:
        return ""
    closes = path["Close"]
    observed = np.isfinite(path[["High", "Low", "Close"]].to_numpy()).all(axis=1)
    complete = complete and bool(observed.all())
    if k == "T7":
        return "守住" if complete and closes.ge(level * .99).all() else "跌破" if closes.lt(level*.99).any() else "路径缺失"
    if k in ("T6", "E1"):
        return "失败" if closes.le(level).any() else "守住" if complete else "路径缺失"
    if k == "T8":
        filling = path["Low"].le(level) if event.side > 0 else path["High"].ge(level)
        return "回补" if filling.any() else "未回补" if complete else "路径缺失"
    if k in ("T9", "T10"):
        extended = False
        for (_, row), available in zip(path.iterrows(), observed):
            if not available:
                return "路径缺失"
            extreme = row.High if event.side > 0 else row.Low
            extent = event.side * (extreme / level - 1)
            if not extended and event.side * (row.Close - level) <= 0:
                return "失败"
            if event.side * (extreme - event.target) >= 0:
                return "达标"
            extended = extended or extent >= .05
        return "未达标" if complete else "路径缺失"
    return ""
