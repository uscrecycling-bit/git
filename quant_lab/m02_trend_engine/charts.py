"""M02 Trend Lifecycle Multi-Panel Matplotlib Chart Renderer (validated by `validate_chart_png`)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from apps.sqrc_quant_bot.charting import validate_chart_png

PHASE_COLORS: dict[str, str] = {
    "early_trend": "#2563EB",
    "trend_continuation": "#16A34A",
    "trend_exhaustion": "#F59E0B",
    "trend_reversal": "#DC2626",
    "range_consolidation": "#6B7280",
    "unknown": "#CBD5E1",
}


def render_m02_trend_png(
    symbol: str,
    ohlcv: pd.DataFrame,
    weinstein_df: pd.DataFrame,
    turtle_df: pd.DataFrame,
    phases_df: pd.DataFrame,
    out_path: Path | str,
    *,
    murphy_df: pd.DataFrame | None = None,
    lookback_sessions: int = 504,
) -> tuple[Path, bool, str]:
    """Render a 3-panel M02 Trend Lifecycle PNG chart and validate via `validate_chart_png`."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    df = ohlcv.tail(lookback_sessions).copy()
    idx = df.index
    w = weinstein_df.reindex(idx)
    t = turtle_df.reindex(idx)
    p = phases_df.reindex(idx)
    m = murphy_df.reindex(idx) if (murphy_df is not None and not murphy_df.empty) else None

    fig, axes = plt.subplots(3, 1, figsize=(13, 9.5), dpi=130, sharex=True, gridspec_kw={"height_ratios": [3.0, 1.4, 1.3]})
    fig.patch.set_facecolor("#FFFFFF")

    # Panel 1: Price + SMA50/150/200 + Donchian 55/20 + Phase Background Shading
    ax0 = axes[0]
    ax0.plot(idx, df["Close"], color="#111827", lw=1.6, label=f"{symbol} Close")
    if "sma50" in w:
        ax0.plot(idx, w["sma50"], color="#2563EB", lw=1.0, alpha=0.85, label="SMA50 (10w)")
    if "sma150" in w:
        ax0.plot(idx, w["sma150"], color="#7C3AED", lw=1.2, alpha=0.9, label="SMA150 (30w Weinstein)")
    if "donchian_hi55" in t:
        ax0.plot(idx, t["donchian_hi55"], color="#16A34A", lw=0.8, ls="--", alpha=0.65, label="Turtle Hi55")
    if "donchian_lo20" in t:
        ax0.plot(idx, t["donchian_lo20"], color="#DC2626", lw=0.8, ls="--", alpha=0.65, label="Turtle Lo20")
    if "invalidation_price" in p:
        ax0.plot(idx, p["invalidation_price"], color="#EA580C", lw=0.85, ls=":", alpha=0.8, label="Invalidation Stop")

    ph_vals = p["phase"].fillna("unknown").tolist()
    run_start = 0
    for i in range(1, len(idx) + 1):
        if i == len(idx) or ph_vals[i] != ph_vals[run_start]:
            col = PHASE_COLORS.get(ph_vals[run_start], "#CBD5E1")
            ax0.axvspan(idx[run_start], idx[i - 1], color=col, alpha=0.14, lw=0)
            run_start = i
    ax0.set_title(f"SQRC V3.0 M02 Trend Lifecycle: {symbol} (Weinstein + Elliott + Turtle + Murphy | Observation 0-Weight)", fontsize=11, fontweight="bold")
    ax0.set_ylabel("Price")
    ax0.grid(alpha=0.25)
    ax0.legend(loc="upper left", ncol=3, fontsize=8, frameon=True)

    # Panel 2: Fusion Score (0-100 uncalibrated) & Exhaustion Flag Count
    ax1 = axes[1]
    if "trend_fusion_score" in p:
        ax1.plot(idx, p["trend_fusion_score"], color="#1D4ED8", lw=1.3, label="4-Pillar Fusion Score (0-100, uncalibrated)")
    ax1.axhline(70, color="#16A34A", lw=0.8, ls="--", alpha=0.6)
    ax1.axhline(35, color="#DC2626", lw=0.8, ls="--", alpha=0.6)
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("Fusion Score")
    ax1.grid(alpha=0.25)
    ax1_r = ax1.twinx()
    if "exhaustion_flags_count" in p:
        ax1_r.fill_between(idx, 0, p["exhaustion_flags_count"], color="#F59E0B", alpha=0.28, step="post", label="Exhaustion Flags (0-4)")
        ax1_r.set_ylim(0, 4.5)
        ax1_r.set_ylabel("Exhaustion Flags", color="#B45309")
    ax1.legend(loc="upper left", fontsize=8)

    # Panel 3: Murphy Intermarket Score (-100..+100) or Mansfield RS
    ax2 = axes[2]
    if m is not None and "murphy_score" in m and m["murphy_score"].notna().any():
        ms = m["murphy_score"]
        ax2.plot(idx, ms, color="#0F766E", lw=1.2, label="Murphy Intermarket Score (-100..+100)")
        ax2.fill_between(idx, 0, ms, where=ms.ge(0), color="#16A34A", alpha=0.18)
        ax2.fill_between(idx, 0, ms, where=ms.lt(0), color="#DC2626", alpha=0.18)
        ax2.axhline(0, color="#64748B", lw=0.8)
        ax2.set_ylim(-105, 105)
        ax2.set_ylabel("Murphy Score")
    elif "mansfield_rs" in w and w["mansfield_rs"].notna().any():
        ax2.plot(idx, 100.0 * w["mansfield_rs"], color="#0F766E", lw=1.2, label="Mansfield RS vs SPY (%)")
        ax2.axhline(0, color="#64748B", lw=0.8)
        ax2.set_ylabel("Mansfield RS (%)")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8)

    fig.tight_layout()
    fig.savefig(dest, dpi=130)
    plt.close(fig)

    ok, msg = validate_chart_png(dest)
    return dest, ok, msg
