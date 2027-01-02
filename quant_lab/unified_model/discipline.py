"""Exit priority, stop-risk sizing and the market cap on new entries."""
from __future__ import annotations

import pandas as pd

MAX_SINGLE, RISK_PER_TRADE = 0.10, 0.01


def apply_discipline(b: pd.DataFrame, score: pd.Series, gate: dict, reasons: dict[str, str] | None = None) -> pd.DataFrame:
    """Turn official scores into actions. The exit rules have first priority."""
    top = b.get("顶部结论", pd.Series("", index=b.index)).fillna("").astype(str)
    risk = b.get("止损%", pd.Series(-0.08, index=b.index)).astype(float).abs().clip(lower=0.01).fillna(0.08)
    aligned_score = score if score.index.equals(b.index) else score.reindex(b.index).fillna(0.0)
    chosen = aligned_score.gt(0)
    is_exit = top.str.startswith("🔴") | top.str.startswith("🟠")
    n = max(int((chosen & ~is_exit).sum()), 1)
    per = min(MAX_SINGLE, gate["仓位上限"] / n)
    reasons = reasons or {}
    out = pd.DataFrame(index=b.index)
    out["选股分"] = aligned_score
    calls, size = [], []
    for t, sel, tp, rk in zip(b.index, chosen.to_numpy(), top.to_numpy(), risk.to_numpy()):
        if str(tp).startswith("🔴"):
            calls.append("🔴 离场（顶部 / 派发）")
            size.append(0.0)
        elif str(tp).startswith("🟠"):
            calls.append("🟠 减仓 1/3（顶部 / 派发）")
            size.append(0.0)
        elif sel and gate["状态"] == "关闭":
            calls.append("⏳ 等（大盘闸门关闭）")
            size.append(0.0)
        elif sel:
            s = round(min(RISK_PER_TRADE / float(rk), per), 4)
            calls.append("✅ 买（价值因子）" + ("，闸门减半" if gate["状态"] == "减半" else ""))
            size.append(s)
        elif t in reasons:
            calls.append(f"— 观察（{reasons[t]}）")
            size.append(0.0)
        else:
            calls.append("— 观察（未验证信号 0 权重）")
            size.append(0.0)
    out["统一结论"] = calls
    out["统一仓位"] = size
    out["过滤原因"] = [reasons.get(t, "") for t in b.index]
    return out.reset_index()
