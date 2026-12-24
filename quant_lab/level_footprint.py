"""关键价位上的主动买卖拆分。观察，0 票。阈值写在这里，可以改。

价位被当天价格区间盖住才算碰到：最低价 ≤ 价位 ≤ 最高价。
只看最高价会把已经站在阻力上方的整天都算成碰到。
方向用现有涨跌规则，不改正式资金流。缺的逐笔留空。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

AT_BUY_MIN = 0.60
ABOVE_SHARE_MAX = 0.10
ABOVE_BUY_MIN = 0.30
EXHAUST_TIMES = 3


def tick_size(level: float) -> float:
    return 0.01 if level >= 1 else 0.0001


def load_levels(root: Path) -> pd.DataFrame:
    rows = []
    plan_path = root / "shared" / "交易计划.csv"
    if plan_path.is_file():
        plan = pd.read_csv(plan_path)
        for row in plan.itertuples(index=False):
            kind = str(getattr(row, "类型", ""))
            symbol = str(getattr(row, "代码", "")).upper()
            if kind == "突破":
                _add(rows, symbol, getattr(row, "入场上沿", None), "阻力", "交易计划突破价")
            elif kind == "回踩":
                _add(rows, symbol, getattr(row, "入场下沿", None), "支撑", "交易计划观察价")
                _add(rows, symbol, getattr(row, "入场上沿", None), "阻力", "交易计划观察价")
    turtle_path = root / "data" / "turtle_scan.csv"
    if turtle_path.is_file():
        turtle = pd.read_csv(turtle_path)
        for row in turtle.itertuples(index=False):
            _add(rows, getattr(row, "代码", ""), getattr(row, "突破价", None), "阻力", "海龟突破价")
    dark = root / "data" / "darkpool_levels.csv"
    dark_note = "data/darkpool_levels.csv"
    if not dark.is_file():
        dark = root / "data" / "darkpool" / "levels.csv"
        dark_note = "data/darkpool/levels.csv"
    if dark.is_file():
        board = pd.read_csv(dark)
        for row in board.itertuples(index=False):
            role = str(getattr(row, "位置", ""))
            if role not in ("支撑", "阻力"):
                continue
            _add(rows, getattr(row, "代码", ""), getattr(row, "价位", None), role, f"暗池密集价位({dark_note})")
    frame = pd.DataFrame(rows, columns=["代码", "价位", "角色", "来源"])
    if frame.empty:
        return frame
    frame["价位"] = frame["价位"].round(2)
    grouped = frame.groupby(["代码", "价位", "角色"], as_index=False)["来源"].agg(lambda s: "、".join(dict.fromkeys(s)))
    return grouped.sort_values(["代码", "价位", "角色"]).reset_index(drop=True)


def _add(rows: list, symbol, price, role: str, source: str) -> None:
    symbol = str(symbol).upper().strip()
    value = pd.to_numeric(pd.Series([price]), errors="coerce").iloc[0]
    if symbol and pd.notna(value) and float(value) > 0:
        rows.append({"代码": symbol, "价位": float(value), "角色": role, "来源": source})


def _zone(price: np.ndarray, level: float) -> np.ndarray:
    width = tick_size(level)
    out = np.full(len(price), "below", dtype=object)
    out[np.abs(price - level) <= width + 1e-9] = "at"
    out[price > level + width + 1e-9] = "above"
    return out


def close_place(close: float, level: float) -> str:
    width = tick_size(level)
    if close > level + width:
        return "上方"
    if close < level - width:
        return "下方"
    return "价位上"


def split_level(trades: pd.DataFrame, level: float) -> dict | None:
    """None when the tape never traded the level. Amounts stay None when that zone has no signed prints."""
    if trades is None or trades.empty or "price" not in trades:
        return None
    price = trades["price"].astype(float)
    if not len(price) or not bool(price.min() <= level <= price.max()):
        return None
    signed = trades
    if "direction_eligible" in trades and "off_exchange" in trades:
        signed = trades.loc[trades["direction_eligible"] & ~trades["off_exchange"]]
    zone = _zone(signed["price"].to_numpy(dtype=float), level) if len(signed) else np.array([], dtype=object)
    dollars = signed["dollars"].to_numpy(dtype=float) if len(signed) else np.array([])
    side = signed["side"].to_numpy(dtype=int) if len(signed) else np.array([], dtype=int)
    stats = {}
    for name in ("at", "above", "below"):
        mask = zone == name
        buy = float(dollars[mask & (side == 1)].sum()) if mask.any() else None
        sell = float(dollars[mask & (side == -1)].sum()) if mask.any() else None
        total = float(dollars[mask].sum()) if mask.any() else 0.0
        stats[name] = {"buy": buy, "sell": sell, "total": total}
    all_dollars = float(dollars.sum()) if len(dollars) else 0.0
    at_touch = trades.index[_zone(price.to_numpy(dtype=float), level) == "at"]
    return {
        "最高": float(price.max()),
        "最低": float(price.min()),
        "收盘": float(price.iloc[-1]),
        "收盘位置": close_place(float(price.iloc[-1]), level),
        "价上买额": stats["at"]["buy"],
        "价上卖额": stats["at"]["sell"],
        "上方买额": stats["above"]["buy"],
        "上方卖额": stats["above"]["sell"],
        "下方买额": stats["below"]["buy"],
        "下方卖额": stats["below"]["sell"],
        "价上主动买占比": _ratio(stats["at"]["buy"], stats["at"]["sell"]),
        "上方占比": (stats["above"]["total"] / all_dollars) if all_dollars else None,
        "上方主动买占比": _ratio(stats["above"]["buy"], stats["above"]["sell"]),
        "首次触价": at_touch[0].strftime("%H:%M:%S") if len(at_touch) else None,
        "末次触价": at_touch[-1].strftime("%H:%M:%S") if len(at_touch) else None,
    }


def _ratio(buy, sell) -> float | None:
    if buy is None or sell is None:
        return None
    total = buy + sell
    if total <= 0:
        return None
    return buy / total


def labels(at_buy, above_share, above_buy, place: str, earlier: list[float]) -> str:
    found = []
    if at_buy is not None and above_share is not None and at_buy >= AT_BUY_MIN and above_share < ABOVE_SHARE_MAX:
        found.append("疑似吸收")
    if above_buy is not None and above_buy >= ABOVE_BUY_MIN and place == "上方":
        found.append("突破有承接")
    window = [*list(earlier)[-(EXHAUST_TIMES - 1):], at_buy]
    usable = len(window) == EXHAUST_TIMES and all(value is not None and np.isfinite(value) for value in window)
    if usable and all(window[i] > window[i + 1] for i in range(EXHAUST_TIMES - 1)):
        found.append("衰竭")
    return "、".join(found)


def touched_bar(low, high, level: float) -> bool:
    if pd.isna(low) or pd.isna(high):
        return False
    return float(low) <= level <= float(high)
