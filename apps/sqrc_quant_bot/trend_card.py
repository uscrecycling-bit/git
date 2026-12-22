"""趋势卡（仿 Market Dashboard）：价格、涨跌、Bullish/Bearish Trend、排列、EWT、20/60/200DMA。

只读仓库日线快照（data/kline、data/elliott_scan.csv），与 scripts/trend_cards.py 同一口径。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd


def _card_func(root: Path):
    spec = importlib.util.spec_from_file_location("sqrc_trend_cards", root / "scripts" / "trend_cards.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def build_trend_card(root: Path, symbol: str) -> dict | None:
    mod = _card_func(root)
    mod.ROOT, mod.KL = root, root / "data" / "kline"
    ew = {}
    p = root / "data" / "elliott_scan.csv"
    if p.exists():
        ew = pd.read_csv(p).set_index("代码")[["标签", "状态"]].to_dict("index")
    return mod.card(symbol, ew)


def format_trend_card(c: dict | None, symbol: str) -> str:
    if not c:
        return f"{symbol}：仓库里没有足够的日线数据，无法生成趋势卡。"

    def ma(n):
        v = c.get(f"DMA{n}")
        if v is None or pd.isna(v):
            return f"{n}DMA —"
        return f"{n}DMA {v:g}{'🟢' if c['收盘'] > v else '🔴'}"

    up = c["涨跌%"] >= 0
    trend = c["趋势"] or "数据不足"
    icon = "🟢" if trend.startswith("Bull") else ("🔴" if trend.startswith("Bear") else "⚪")
    lines = [
        f"**{c['代码']} PRICE**",
        f"# {c['收盘']:,.2f}　{'▲' if up else '▼'} {c['涨跌%']:+.2f}%",
        f"{icon} **{trend}**" + (f" · {c['排列']}" if c.get("排列") else ""),
        f"🌊 EWT: **{c.get('EWT') or '—'}**" + (f"（{c['EWT状态']}）" if c.get("EWT状态") else ""),
        f"{ma(20)} · {ma(60)} · {ma(200)}",
        f"距 52 周高 {c['距52周高%']:+.1f}% · {c['日期']} 收盘（仓库日线，非实时）",
        f"-# 趋势 = 收盘相对 {c.get('趋势依据') or '200DMA'}；EWT 为规则化波浪（观察）。不构成投资建议。",
    ]
    return "\n".join(lines)
