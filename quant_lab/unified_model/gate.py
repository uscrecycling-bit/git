"""Market gate for new entries and total portfolio exposure."""
from __future__ import annotations

import numpy as np
import pandas as pd

BREADTH_OK, BREADTH_WEAK = 0.50, 0.40
PANIC_PEAK, PANIC_NOW, PANIC_LOOKBACK = 1.05, 0.95, 10
VOL_FLOOR = 0.30

STALE_DAYS = 7


def _upto(df: pd.DataFrame | None, asof) -> pd.DataFrame | None:
    """只留 asof 当天及以前的行；最新一行比 asof 早 STALE_DAYS 天以上视为过期（返回 None）。"""
    if df is None or asof is None:
        return df
    asof = pd.Timestamp(asof)
    df = df.loc[:asof]
    if df.empty or (asof - pd.Timestamp(df.index[-1])).days > STALE_DAYS:
        return None
    return df


def panic_subsiding(vol_family: pd.DataFrame | None, lookback: int = PANIC_LOOKBACK, asof=None) -> dict:
    """恐慌消退（#43）：VIX/VIX3M 近 lookback 个交易日最高 >1.05，且最新 <0.95。只用 asof 及以前的数据。"""
    vol_family = _upto(vol_family, asof)
    if vol_family is None or not {"VIX", "VIX3M"} <= set(vol_family.columns):
        return {"可用": False}
    r = (vol_family["VIX"] / vol_family["VIX3M"]).replace([np.inf, -np.inf], np.nan).dropna()
    if len(r) < lookback:
        return {"可用": False}
    peak, now = float(r.iloc[-lookback:].max()), float(r.iloc[-1])
    return {"可用": True, "日期": str(pd.Timestamp(r.index[-1]).date()), "比值": round(now, 3), "近期最高": round(peak, 3),
            "倒挂中": now > 1, "消退": peak > PANIC_PEAK and now < PANIC_NOW}


def vol_factor(forecast: pd.DataFrame | None, asof=None) -> dict:
    """波动预测 → 仓位系数（波动目标）：基准波动 ÷ 预测波动，0.3–1。"""
    forecast = _upto(forecast, asof)
    if forecast is None or not {"预测波动20", "基准波动20"} <= set(forecast.columns):
        return {"可用": False, "系数": 0.5}
    f = forecast[["预测波动20", "基准波动20"]].dropna()
    if f.empty:
        return {"可用": False, "系数": 0.5}
    pred, base = float(f["预测波动20"].iloc[-1]), float(f["基准波动20"].iloc[-1])
    k = float(np.clip(base / pred, VOL_FLOOR, 1.0)) if pred > 0 else 0.5
    return {"可用": True, "日期": str(pd.Timestamp(f.index[-1]).date()), "预测波动": round(pred, 4), "基准波动": round(base, 4), "系数": round(k, 2)}


def market_gate(above200: float | None, flush: bool, panic: dict, vol: dict, oneil: dict | None = None) -> dict:
    """第一层：大盘闸门。返回 状态（开放 / 减半 / 关闭）、总仓位上限、理由。"""
    why = []
    relief = bool(flush) or bool(panic.get("消退"))
    if above200 is None or pd.isna(above200):
        b = 0.5
        why.append("广度数据缺失 → 按减半")
    elif above200 >= BREADTH_OK:
        b = 1.0
        why.append(f"站上 200 日 {above200:.0%} ≥50%")
    elif above200 >= BREADTH_WEAK:
        b = 0.5
        why.append(f"站上 200 日 {above200:.0%}（40–50%）→ 减半")
    else:
        b = 0.5 if relief else 0.0
        why.append(f"站上 200 日 {above200:.0%} <40% → " + ("恐慌消退 / 广度冲洗解除，减半" if relief else "不开新仓"))
    if panic.get("可用"):
        why.append(("✅ 恐慌消退" if panic["消退"] else "VIX 期限倒挂中（急跌恐慌）" if panic["倒挂中"] else "无恐慌消退")
                   + f"（VIX/VIX3M {panic['比值']:.2f}，近 10 日最高 {panic['近期最高']:.2f}）")
    else:
        why.append("VIX 期限数据缺失")
    if flush:
        why.append("🟡 广度冲洗")
    why.append(f"预测波动 {vol['预测波动']:.0%} vs 基准 {vol['基准波动']:.0%} → 系数 {vol['系数']:.2f}" if vol.get("可用") else "波动预测缺失 → 系数 0.5")
    st = (oneil or {}).get("状态")
    o = 1.0 if st == "确认上升" else 0.5
    if st:
        why.append(f"欧奈尔 {st}（派发日 {oneil.get('派发日', '—')}）" + ("" if o == 1 else " → 减半"))
    else:
        why.append("欧奈尔状态缺失 → 减半")
    cap = round(b * float(vol.get("系数", 0.5)) * o, 2)
    state = "关闭" if cap <= 0 else "开放" if cap >= 0.8 else "减半"
    return {"状态": state, "仓位上限": cap, "广度系数": b, "波动系数": vol.get("系数", 0.5), "欧奈尔系数": o, "理由": why}
