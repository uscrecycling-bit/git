"""海龟交易法则（Turtle Trading，Richard Dennis 1983）—— Trend Following（右侧），只做多。

按我们的统一口径（收盘确认、次日开盘成交）实现原版规则：
- N = 20 日 ATR（Wilder 平滑，N_t = (19 N_{t-1} + TR_t) / 20）
- System 1：收盘 > 前 20 日最高 → 入场；收盘 < 前 10 日最低 → 离场；上一笔 S1 盈利则跳过下一个信号
- System 2：收盘 > 前 55 日最高 → 入场；收盘 < 前 20 日最低 → 离场；每个信号都做
- 加仓：收盘 ≥ 上次加仓价 + 0.5N（N 取入场时）→ 加 1 Unit，最多 4 Unit；所有止损上移 0.5N
- 止损：最后一个 Unit 的成交价 − 2N（收盘跌破 → 次日开盘离场）
只用 t 日收盘前可得数据；成交价用 t+1 开盘（回放历史时）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

SYSTEMS = {"S1": (20, 10, True), "S2": (55, 20, False)}  # 入场窗口, 离场窗口, 是否用跳过规则
MAX_UNITS = 4


def true_range(d: pd.DataFrame) -> pd.Series:
    pc = d["Close"].shift()
    return pd.concat([d["High"] - d["Low"], (d["High"] - pc).abs(), (d["Low"] - pc).abs()], axis=1).max(axis=1)


def n_atr(d: pd.DataFrame, n: int = 20) -> pd.Series:
    return true_range(d).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


@dataclass
class Position:
    units: int = 0
    entry_n: float = np.nan
    fills: list = field(default_factory=list)
    stop: float = np.nan
    last_add: float = np.nan
    signal_day: object = None


def replay(d: pd.DataFrame, system: str = "S2") -> dict:
    """逐日回放历史，返回当前状态（持仓 / 今日事件）和全部已平仓交易。"""
    ent_n, ex_n, skip = SYSTEMS[system]
    d = d[["Open", "High", "Low", "Close"]].dropna()
    N = n_atr(d)
    hi = d["High"].rolling(ent_n).max().shift(1)
    lo = d["Low"].rolling(ex_n).min().shift(1)
    o, c = d["Open"].to_numpy(), d["Close"].to_numpy()
    nv, hv, lv = N.to_numpy(), hi.to_numpy(), lo.to_numpy()
    idx = d.index
    pos, pending, trades, last_win = Position(), None, [], False
    shadow = None  # 跳过规则：被跳过的信号仍按虚拟交易判断输赢
    event = ""
    for i in range(len(d)):
        event = ""
        # 1) 执行昨天收盘决定的动作（今天开盘成交）
        if pending and not np.isnan(o[i]):
            kind = pending
            pending = None
            if kind == "enter":
                pos = Position(units=1, entry_n=pos.entry_n, fills=[o[i]], last_add=o[i], signal_day=pos.signal_day)
                pos.stop = o[i] - 2 * pos.entry_n
            elif kind == "add":
                pos.units += 1
                pos.fills.append(o[i])
                pos.last_add = o[i]
                pos.stop = o[i] - 2 * pos.entry_n
            elif kind == "exit":
                avg = float(np.mean(pos.fills))
                ret = o[i] / avg - 1
                trades.append({"signal": pos.signal_day, "exit": idx[i], "units": pos.units, "avg": avg,
                               "exit_px": o[i], "ret": ret, "R": (o[i] - avg) / (2 * pos.entry_n)})
                last_win = ret > 0
                pos = Position()
        if shadow is not None and not np.isnan(c[i]):
            if c[i] < shadow["stop"] or (not np.isnan(lv[i]) and c[i] < lv[i]):
                last_win = c[i] > shadow["px"]
                shadow = None
        if np.isnan(nv[i]) or np.isnan(hv[i]):
            continue
        # 2) 今天收盘判断明天的动作
        if pos.units == 0 and pending is None:
            if c[i] > hv[i]:
                if skip and last_win:
                    shadow = {"px": c[i], "stop": c[i] - 2 * nv[i]}
                    last_win = False  # 被跳过的这笔结果决定下一次
                    event = "跳过（上笔盈利）"
                else:
                    pending = "enter"
                    pos.entry_n, pos.signal_day = nv[i], idx[i]
                    event = "入场"
        elif pos.units > 0 and pending is None:
            if c[i] < pos.stop or (not np.isnan(lv[i]) and c[i] < lv[i]):
                pending = "exit"
                event = "离场" if c[i] >= pos.stop else "止损"
            elif pos.units < MAX_UNITS and c[i] >= pos.last_add + 0.5 * pos.entry_n:
                pending = "add"
                event = "加仓"
    last = len(d) - 1
    return {
        "system": system, "date": idx[last], "close": c[last], "N": nv[last],
        "entry_high": hv[last], "exit_low": lv[last], "event": event,
        "units": pos.units + (1 if pending == "enter" else 0) if pending != "exit" else pos.units,
        "stop": pos.stop if pos.units else (c[last] - 2 * nv[last] if pending == "enter" else np.nan),
        "avg": float(np.mean(pos.fills)) if pos.fills else np.nan,
        "trades": pd.DataFrame(trades),
    }
