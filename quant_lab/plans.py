"""交易操作系统：把“分析”变成“可执行的计划 + 每日技术信号”。

流程：用户/AI 在 shared/交易计划.csv 写计划 → 每天收盘后计算技术状态 → 逐条判定
  买入信号 / 进入区间等确认 / 接近 / 减仓 / 止损失效 / 无事 → 写 shared/操作台.md 和统一信号。
只发信号，不下单；仓位只给“占总资金百分比”的建议，不记录任何账户信息。

计划类型
  突破：收盘 > 入场上沿，且量比 ≥ 1.5 → 买入信号；距上沿 2% 内 → 接近
  回踩：收盘在 [入场下沿, 入场上沿] 内，且出现确认（阳线收回 / 长下影 / RSI 低位拐头）→ 买入信号；无确认 → 等确认
  通用：收盘 < 止损 → 止损/失效；收盘 ≥ 目标1 → 减 1/3；≥ 目标2 → 再减 1/3
仓位：单笔风险% ÷ 止损距离%，再乘大盘闸门（SPY 在 200 日线上 1.0，下方 0.5），上限 25%。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PLAN_COLS = ["代码", "方案", "类型", "入场下沿", "入场上沿", "止损", "目标1", "目标2", "单笔风险%", "状态", "说明"]


def rsi(c: pd.Series, n: int = 14) -> pd.Series:
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def tech_state(df: pd.DataFrame) -> dict:
    """df：日线 Open/High/Low/Close/Volume（按日期升序），只用最后一根及以前。"""
    o, h, l, c, v = (df[k].astype(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    r = rsi(c)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    body = abs(c.iloc[-1] - o.iloc[-1])
    lower = min(c.iloc[-1], o.iloc[-1]) - l.iloc[-1]
    return {
        "日期": df.index[-1], "收盘": c.iloc[-1], "开盘": o.iloc[-1], "最高": h.iloc[-1], "最低": l.iloc[-1],
        "MA20": c.rolling(20).mean().iloc[-1], "MA50": c.rolling(50).mean().iloc[-1],
        "MA200": c.rolling(200, min_periods=150).mean().iloc[-1],
        "RSI": r.iloc[-1], "RSI前": r.iloc[-2], "ATR": tr.rolling(14).mean().iloc[-1],
        "量比": v.iloc[-1] / v.iloc[-21:-1].mean() if v.iloc[-21:-1].mean() > 0 else np.nan,
        "阳线": c.iloc[-1] > o.iloc[-1], "长下影": lower >= max(body, 1e-9) * 1.5 and lower > 0,
    }


def _f(x):
    try:
        x = float(x)
        return x if np.isfinite(x) else np.nan
    except (TypeError, ValueError):
        return np.nan


def evaluate(plan: dict, st: dict, gate: float = 1.0) -> dict:
    c = st["收盘"]
    lo, hi, stop = _f(plan.get("入场下沿")), _f(plan.get("入场上沿")), _f(plan.get("止损"))
    t1, t2 = _f(plan.get("目标1")), _f(plan.get("目标2"))
    risk = _f(plan.get("单笔风险%")) or 1.0
    kind = str(plan.get("类型", "")).strip()
    reasons, signal = [], "无事"

    if np.isfinite(stop) and c < stop:
        signal = "止损/失效"
        reasons.append(f"收盘 {c:.2f} 跌破止损 {stop:.2f}")
    elif np.isfinite(t2) and c >= t2:
        signal = "减仓（目标2）"
        reasons.append(f"收盘 {c:.2f} ≥ 目标2 {t2:.2f}，再减 1/3，余仓用 20 日线移动止损")
    elif np.isfinite(t1) and c >= t1:
        signal = "减仓（目标1）"
        reasons.append(f"收盘 {c:.2f} ≥ 目标1 {t1:.2f}，减 1/3")
    elif kind == "突破" and np.isfinite(hi):
        if c > hi and st["量比"] >= 1.5:
            signal = "买入信号"
            reasons.append(f"收盘 {c:.2f} 突破 {hi:.2f}，量比 {st['量比']:.1f}")
        elif c > hi:
            signal = "突破待放量"
            reasons.append(f"收盘站上 {hi:.2f} 但量比只有 {st['量比']:.1f}（要 ≥1.5）")
        elif c >= hi * 0.98:
            signal = "接近"
            reasons.append(f"距突破位 {hi:.2f} 只差 {hi / c - 1:.1%}")
    elif kind == "回踩" and np.isfinite(lo) and np.isfinite(hi):
        if lo <= c <= hi or lo <= st["最低"] <= hi:
            conf = []
            if st["阳线"] and st["最低"] <= hi:
                conf.append("阳线收回")
            if st["长下影"]:
                conf.append("长下影")
            if st["RSI"] < 40 and st["RSI"] > st["RSI前"]:
                conf.append(f"RSI {st['RSI']:.0f} 低位拐头")
            if conf and c >= lo:
                signal = "买入信号"
                reasons.append(f"进入 {lo:.2f}–{hi:.2f} 且确认：{'、'.join(conf)}")
            else:
                signal = "进入区间，等确认"
                reasons.append(f"价格在 {lo:.2f}–{hi:.2f}，还没有阳线收回/长下影/RSI 拐头")
        elif c > hi and c <= hi * 1.03:
            signal = "接近"
            reasons.append(f"距回踩区上沿 {hi:.2f} 还有 {c / hi - 1:.1%}")

    size = np.nan
    if signal == "买入信号" and np.isfinite(stop) and c > stop:
        size = min(risk / ((c - stop) / c * 100) * 100 * gate, 25.0)
    return {"代码": plan.get("代码"), "方案": plan.get("方案"), "类型": kind, "信号": signal,
            "收盘": round(c, 2), "依据": "；".join(reasons), "建议仓位%": None if np.isnan(size) else round(size, 1),
            "止损": stop, "RSI": round(st["RSI"], 1), "量比": round(st["量比"], 2),
            "相对20日线": round(c / st["MA20"] - 1, 4) if st["MA20"] else np.nan}
