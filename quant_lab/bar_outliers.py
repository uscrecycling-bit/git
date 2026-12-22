"""日 K 异常价检查：日线最高 / 最低价明显离开当日实体时，用同源（Alpaca）分钟线核实，只改正确认是孤立坏价的。

真实的大波动（分钟线前后都到过那个价位）不改；拿不到分钟线时保留原值并标“未核实”。
确认过的改正记在 data/kline_corrections.csv，因为日 K 每天会从源头整份重写，下次要重新套用。
记录的是“相对收盘价的比例”，以后拆股、分红复权也能对上。"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

PATH = Path(__file__).resolve().parents[1] / "data" / "kline_corrections.csv"
COLS = ["代码", "日期", "字段", "原值比收盘", "改正比收盘", "依据"]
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
    """分钟线确认日线极值是坏价时，返回正确的极值；是真实波动则返回 None。"""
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


def load() -> pd.DataFrame:
    return pd.read_csv(PATH, dtype={"代码": str}) if PATH.is_file() else pd.DataFrame(columns=COLS)


def apply(df: pd.DataFrame, sym: str, table: pd.DataFrame) -> pd.DataFrame:
    """套用已确认的改正。源头已经改好（比例对不上）时不动。"""
    df = df.copy()
    for r in table[table["代码"] == sym].to_dict("records"):
        d = pd.Timestamp(r["日期"])
        if d in df.index and abs(df.at[d, r["字段"]] / df.at[d, "Close"] - r["原值比收盘"]) < 0.002:
            df.at[d, r["字段"]] = df.at[d, "Close"] * r["改正比收盘"]
    return df


def clean(df: pd.DataFrame, sym: str, table: pd.DataFrame, fetch) -> tuple[pd.DataFrame, list[dict], list[str]]:
    """返回（改正后的日 K，新增改正，未核实说明）。fetch(sym, day) 返回当天常规时段的 1 分钟线。"""
    df = apply(df, sym, table)
    new, unknown = [], []
    for d, f in candidates(df):
        try:
            m = fetch(sym, d)
        except Exception as e:  # noqa: BLE001
            m = None
            unknown.append(f"{sym} {d.date()} {f}（{type(e).__name__}）")
        if m is None or m.empty:
            continue
        good, close = true_extreme(m, f, float(df.at[d, f])), float(df.at[d, "Close"])
        if good is None:
            continue
        new.append(dict(zip(COLS, [sym, str(d.date()), f, round(df.at[d, f] / close, 6), round(good / close, 6), "Alpaca 1 分钟线：孤立坏价"])))
        df.at[d, f] = good
    return df, new, unknown


def save(table: pd.DataFrame, new: list[dict]) -> pd.DataFrame:
    if new:
        table = pd.concat([table, pd.DataFrame(new)], ignore_index=True) if len(table) else pd.DataFrame(new)
        table = table.drop_duplicates(["代码", "日期", "字段"], keep="last")
        table.to_csv(PATH, index=False)
    return table


def fetch_minutes(sym: str, day: pd.Timestamp) -> pd.DataFrame:
    from quant_lab import alpaca_data as ad

    s = pd.Timestamp(day.date(), tz=ad.NY)
    m = ad.bars(sym, s + pd.Timedelta(hours=9, minutes=30), s + pd.Timedelta(hours=16), timeframe="1Min").get(sym, pd.DataFrame())
    return m if m.empty else m.between_time("09:30", "15:59")
