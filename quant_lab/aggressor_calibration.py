"""涨跌规则和 Lee–Ready 报价法对照。不改正式分类。

报价只用成交时间之前最近的一条 NBBO。
成交价大于等于卖一算主动买，小于等于买一算主动卖。
正好在中间价，才用现有涨跌规则。买卖价之间的其他价不硬分。
没有报价、锁盘或交叉盘，方向留空。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BIG_DOLLARS = 200_000
MID_TOLERANCE = 1e-4
SYMBOLS = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "SPY", "QQQ", "VST"]


def quote_sides(trades: pd.DataFrame, quotes: pd.DataFrame) -> pd.Series:
    """Return -1, 0, 1 aligned to trades. 0 means this method does not assign a side."""
    out = pd.Series(0, index=np.arange(len(trades)), dtype=int)
    if trades.empty:
        return pd.Series(0, index=trades.index, dtype=int)
    left = trades.reset_index(names="time")
    left["_row"] = np.arange(len(left))
    left = left.sort_values(["time", "_row"], kind="mergesort")
    if quotes is None or quotes.empty or not {"bid", "ask"} <= set(quotes.columns):
        return pd.Series(0, index=trades.index, dtype=int)
    right = quotes.loc[:, ["bid", "ask"]].dropna(how="all").sort_index()
    right = right[~right.index.duplicated(keep="last")].reset_index(names="qtime")
    if right.empty:
        return pd.Series(0, index=trades.index, dtype=int)
    right["qtime"] = right["qtime"].astype(left["time"].dtype)
    matched = pd.merge_asof(
        left, right, left_on="time", right_on="qtime", direction="backward", allow_exact_matches=False)
    price = matched["price"].to_numpy(dtype=float)
    bid = matched["bid"].to_numpy(dtype=float)
    ask = matched["ask"].to_numpy(dtype=float)
    tick = matched["side"].to_numpy(dtype=float) if "side" in matched else np.zeros(len(matched))
    ok = np.isfinite(price) & np.isfinite(bid) & np.isfinite(ask) & (bid > 0) & (ask > bid)
    mid = (bid + ask) / 2
    at_ask = ok & (price + 1e-9 >= ask)
    at_bid = ok & (price - 1e-9 <= bid) & ~at_ask
    at_mid = ok & ~at_ask & ~at_bid & (np.abs(price - mid) <= MID_TOLERANCE)
    side = np.zeros(len(matched), dtype=int)
    side[at_ask] = 1
    side[at_bid] = -1
    copied = at_mid & np.isfinite(tick) & (tick != 0)
    side[copied] = np.sign(tick[copied]).astype(int)
    out.iloc[matched["_row"].to_numpy()] = side
    return pd.Series(out.to_numpy(), index=trades.index, dtype=int)


def day_row(symbol: str, session: str, trades: pd.DataFrame, quotes: pd.DataFrame) -> dict:
    """Compare the two methods on one regular session. Blanks stay None."""
    blank = {
        "代码": symbol, "日期": session, "分类一致率": None, "日Delta差": None, "大单净买差": None,
        "两边都分出": 0, "报价法覆盖率": None, "价差内部占比": None,
    }
    if trades is None or trades.empty or "side" not in trades:
        return blank
    use = trades["direction_eligible"] & ~trades["off_exchange"]
    book = trades.loc[use]
    if book.empty:
        return blank
    q = quote_sides(book, quotes).to_numpy()
    tick = book["side"].to_numpy(dtype=int)
    dollars = book["dollars"].to_numpy(dtype=float)
    both = (tick != 0) & (q != 0)
    if not bool(both.any()):
        blank["报价法覆盖率"] = 0.0
        return blank
    same = tick[both] == q[both]
    money = dollars
    tick_delta = float((tick[both] * money[both]).sum())
    quote_delta = float((q[both] * money[both]).sum())
    big = both & (money >= BIG_DOLLARS)
    big_tick = float((tick[big] * money[big]).sum()) if big.any() else 0.0
    big_quote = float((q[big] * money[big]).sum()) if big.any() else 0.0
    inside = _inside_share(book, quotes)
    return {
        "代码": symbol,
        "日期": session,
        "分类一致率": float(same.mean()),
        "日Delta差": quote_delta - tick_delta,
        "大单净买差": big_quote - big_tick,
        "两边都分出": int(both.sum()),
        "报价法覆盖率": float(both.mean()),
        "价差内部占比": inside,
    }


def _inside_share(book: pd.DataFrame, quotes: pd.DataFrame) -> float | None:
    if quotes is None or quotes.empty:
        return None
    left = book.reset_index(names="time").sort_values("time")
    right = quotes.loc[:, ["bid", "ask"]].sort_index()
    right = right[~right.index.duplicated(keep="last")].reset_index(names="qtime")
    right["qtime"] = right["qtime"].astype(left["time"].dtype)
    matched = pd.merge_asof(
        left, right, left_on="time", right_on="qtime", direction="backward", allow_exact_matches=False)
    bid = matched["bid"].to_numpy(dtype=float)
    ask = matched["ask"].to_numpy(dtype=float)
    price = matched["price"].to_numpy(dtype=float)
    ok = np.isfinite(bid) & np.isfinite(ask) & (ask > bid) & (bid > 0)
    mid = (bid + ask) / 2
    inside = ok & (price > bid) & (price < ask) & (np.abs(price - mid) > MID_TOLERANCE)
    dollars = matched["dollars"].to_numpy(dtype=float)
    total = float(np.nansum(dollars))
    if not total:
        return None
    return float(np.nansum(dollars[inside]) / total)


def render(rows: list[dict], note: str) -> str:
    lines = [
        "# 主动方向分类校准（2026-12）",
        "",
        note,
        "",
        "报价只用成交前最近的 NBBO。成交价 ≥ 卖一算主动买，≤ 买一算主动卖；正好在中间价再用涨跌规则。",
        "买卖价之间的其他成交不硬分。场外、特殊条件码和收盘竞价不进表。大单是单笔至少 20 万美元。",
        "差 = 报价法 − 涨跌法，只算两种方法都分出方向的成交。没有主动方真值，不能据此说哪一种更准。",
        "正式 `classify()` 没有改。",
        "",
        "| 代码 | 日期 | 分类一致率 | 日 Delta 差 | 大单净买差 | 两边都分出 | 报价法覆盖率 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    if not rows:
        for symbol in SYMBOLS:
            lines.append(f"| {symbol} |  |  |  |  |  |  |")
    else:
        for row in rows:
            lines.append(
                f"| {row['代码']} | {row['日期'] or ''} | {_pct(row.get('分类一致率'))} | {_num(row.get('日Delta差'))} | "
                f"{_num(row.get('大单净买差'))} | {row.get('两边都分出') or ''} | {_pct(row.get('报价法覆盖率'))} |")
    lines += ["", "原始逐笔和报价不进仓库。", ""]
    return "\n".join(lines)


def _pct(value) -> str:
    return "" if value is None or not np.isfinite(value) else f"{value:.1%}"


def _num(value) -> str:
    return "" if value is None or not np.isfinite(value) else f"{value:+,.0f}"
