"""统一模型（2026-12-05 用户定方向：把大道至简 / 6A、西蒙斯、三合一合成一个模型，三层）。💭 观察，进成绩单“统一模型”。

① 大盘闸门（原 6A）：只用已验证 / 部分验证的大盘信号决定能不能开新仓、总仓位上限。
   - 广度（🟡 广度冲洗部分有效；站上 200 日比例是闸门阈值）：标普 500 站上 200 日线 ≥50% 正常；40–50% 减半；<40% 不开新仓。
   - 恐慌消退（✅，登记 #43“VIX 倒挂结束”）：VIX/VIX3M 近 10 日最高 >1.05 且现在 <0.95。广度 <40% 时，恐慌消退或广度冲洗可以解除“不开新仓”，改为减半。
   - 波动预测（✅，data/forecast/spy_oos.csv 的 20 日预测波动）：波动目标，上限系数 = 长期基准波动 ÷ 预测波动，限制在 0.3–1。
   - 欧奈尔大盘状态（💭 未验证，用户 2026-12-05 要求加入）：上升承压 / 调整中 → 系数 0.5（只减半，不关闭）；确认上升 → 1。
   - 总仓位上限 = 广度系数 × 波动系数 × 欧奈尔系数；数据缺失按减半处理并注明。
② 选股打分（原西蒙斯）：只有统一回测验证过的因子有权重——现在只有 ✅ 价值因子（data/signals/价值因子.csv 最新一期）。
   其他信号（多信号分、大师分、趋势分等）权重 0，继续每天存进 data/signal_matrix/ 观察；
   西蒙斯训练第 3 次（data/simons/ic_v3.json）17 个价格 / 成交量信号全部不显著，等数据中心全量数据测出 p<0.01 再加。
③ 纪律（原大道至简）：顶部 / 派发信号先卖（🔴 离场、🟠 减仓 1/3，优先于买入）；止损 = 支撑下方 1%，最多 8%；
   单只仓位 = min(1% 风险 ÷ 止损距离, 10%, 总仓位上限 ÷ 入选只数)。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BREADTH_OK, BREADTH_WEAK = 0.50, 0.40
PANIC_PEAK, PANIC_NOW, PANIC_LOOKBACK = 1.05, 0.95, 10
VOL_FLOOR = 0.30
MAX_SINGLE, RISK_PER_TRADE = 0.10, 0.01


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


def unified_calls(board: pd.DataFrame, picks: set, gate: dict) -> pd.DataFrame:
    """第二、三层：给共振榜每只股票一个统一结论。board 需要列：代码、顶部结论、止损价、止损%。
    返回 代码、选股分（价值因子入选 100 / 其他 0）、统一结论、统一仓位。"""
    b = board.set_index("代码")
    top = b.get("顶部结论", pd.Series("", index=b.index)).fillna("").astype(str)
    risk = b.get("止损%", pd.Series(-0.08, index=b.index)).astype(float).abs().clip(lower=0.01).fillna(0.08)
    chosen = b.index.isin(list(picks))
    n = max(int(chosen.sum()), 1)
    per = min(MAX_SINGLE, gate["仓位上限"] / n)
    out = pd.DataFrame(index=b.index)
    out["选股分"] = np.where(chosen, 100.0, 0.0)
    calls, size = [], []
    for t, sel in zip(b.index, chosen):
        tp = top.loc[t]
        if tp.startswith("🔴"):
            calls.append("🔴 离场（顶部 / 派发）")
            size.append(0.0)
        elif tp.startswith("🟠"):
            calls.append("🟠 减仓 1/3（顶部 / 派发）")
            size.append(0.0)
        elif sel and gate["状态"] == "关闭":
            calls.append("⏳ 等（大盘闸门关闭）")
            size.append(0.0)
        elif sel:
            s = round(min(RISK_PER_TRADE / risk.loc[t], per), 4)
            calls.append("✅ 买（价值因子）" + ("，闸门减半" if gate["状态"] == "减半" else ""))
            size.append(s)
        else:
            calls.append("— 观察（未验证信号 0 权重）")
            size.append(0.0)
    out["统一结论"] = calls
    out["统一仓位"] = size
    return out.reset_index()


def load_inputs(root: Path) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """读 VIX 期限（data/macro/vol_family.csv）和 SPY 波动预测（data/forecast/spy_oos.csv）。"""
    vf = fc = None
    p = root / "data/macro/vol_family.csv"
    if p.is_file():
        vf = pd.read_csv(p, index_col=0, parse_dates=True).sort_index()
    p = root / "data/forecast/spy_oos.csv"
    if p.is_file():
        fc = pd.read_csv(p, index_col=0, parse_dates=True).sort_index()
    return vf, fc


def headline(gate: dict, calls: pd.DataFrame, n_show: int = 12) -> str:
    """共振榜第一行。"""
    buy = calls[calls["统一结论"].str.startswith("✅")].sort_values("代码")
    sell = calls[calls["统一结论"].str.match("🔴|🟠")]
    names = lambda d: "、".join(d["代码"].head(n_show)) + (f" 等 {len(d)} 只" if len(d) > n_show else "") if len(d) else "没有"  # noqa: E731
    return (f"**🧭 统一模型**（① 大盘闸门 → ② 只用已验证因子打分 → ③ 纪律；💭 观察）：闸门 **{gate['状态']}**，总仓位 ≤{gate['仓位上限']:.0%}"
            f"（{'；'.join(gate['理由'])}）。✅ 买 {names(buy)}"
            + (f"（每只约 {buy['统一仓位'].median():.1%}）" if len(buy) else "")
            + f"；🟠🔴 减仓 / 离场 {names(sell)}。")
