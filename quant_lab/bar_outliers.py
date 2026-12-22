"""日 K 可疑价提醒：最高 / 最低价明显离开当日实体、分钟线上又只是孤立一两分钟的尖刺，就列出来。

只提醒、不改价。2026-12-22 曾自动改正 11 处小盘股，抽查 6 处，另一家数据源全部保留原价——多半是真实成交；
而 MU 12-21 的坏低价 700，数据源当天自己更正了，日 K 每天整份重写会自动跟上。"""
from __future__ import annotations

import pandas as pd

DAILY_GAP = 0.05     # 离开当日开收盘实体、也离开前收盘超过 5% 才核实
SPIKE = 0.03         # 一分钟内离开本分钟实体和前后两分钟超过 3%，算孤立坏价
MAX_SPIKES = 2       # 超过 2 分钟都有，就当真实波动


def candidates(df: pd.DataFrame, days: int = 5) -> list[tuple[pd.Timestamp, str]]:
    prev = df["Close"].shift()
    ref = pd.concat([df["Open"], df["Close"], prev], axis=1)
    low = df["Low"] < ref.min(axis=1) * (1 - DAILY_GAP)
    high = df["High"] > ref.max(axis=1) * (1 + DAILY_GAP)
    recent = df.index[-days:]
    return [(d, f) for d in recent for f, hit in (("Low", low), ("High", high)) if bool(hit.loc[d])]


def true_extreme(minutes: pd.DataFrame, field: str, daily: float) -> float | None:
    """分钟线显示日线极值是孤立尖刺时，返回去掉尖刺后的极值；是真实波动则返回 None。"""
    s = 1 if field == "Low" else -1                      # 高点取负号，统一按低点处理
    x = s * minutes[field]
    body = pd.concat([s * minutes[c] for c in ("Open", "Close", "VWAP")], axis=1).min(axis=1)
    near = pd.concat([body, x.shift(), x.shift(-1)], axis=1).min(axis=1)
    spike = x < near - SPIKE * near.abs()
    if not len(x) or spike.sum() > MAX_SPIKES:
        return None
    good = float(x.where(~spike, body).min())
    if s * daily >= good - SPIKE * abs(good):            # 日线极值和干净的分钟极值接近：真实
        return None
    return s * good


def suspects(df: pd.DataFrame, sym: str, fetch) -> list[str]:
    """返回可疑价说明；fetch(sym, day) 返回当天常规时段的 1 分钟线。不改 df。"""
    out = []
    for d, f in candidates(df):
        try:
            m = fetch(sym, d)
        except Exception as e:  # noqa: BLE001
            out.append(f"{sym} {d.date()} {f} 未核实（{type(e).__name__}）")
            continue
        if m is not None and not m.empty and true_extreme(m, f, float(df.at[d, f])) is not None:
            out.append(f"{sym} {d.date()} {f} 是孤立尖刺")
    return out


def fetch_minutes(sym: str, day: pd.Timestamp) -> pd.DataFrame:
    from quant_lab import alpaca_data as ad

    s = pd.Timestamp(day.date(), tz=ad.NY)
    m = ad.bars(sym, s + pd.Timedelta(hours=9, minutes=30), s + pd.Timedelta(hours=16), timeframe="1Min").get(sym, pd.DataFrame())
    return m if m.empty else m.between_time("09:30", "15:59")
