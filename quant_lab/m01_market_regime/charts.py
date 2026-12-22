"""M01 Market Breadth & Regime Visualization (Matplotlib PNG + Stdlib SVG)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from apps.sqrc_quant_bot.charting import validate_chart_png

STATE_COLORS: dict[str, str] = {
    "strong_bull": "#dcfce7",
    "weak_bull": "#fef9c3",
    "top_risk": "#ffedd5",
    "bear": "#fee2e2",
    "bottom_building": "#e0e7ff",
    "recovery_confirmed": "#d1fae5",
    "unknown": "#f3f4f6",
}


def render_m01_overview_png(
    macro_panel: pd.DataFrame,
    states_df: pd.DataFrame,
    output_path: str | Path,
    *,
    breadth_df: pd.DataFrame | None = None,
    sector_rotation: dict[str, Any] | None = None,
    tail_sessions: int = 504,
) -> tuple[Path, bool, str]:
    """Render a 4-panel Market Regime & Breadth PNG chart and verify PNG header/dimensions."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    m = macro_panel.tail(tail_sessions).copy()
    st = states_df.reindex(m.index)
    b = breadth_df.reindex(m.index) if (breadth_df is not None and not breadth_df.empty) else pd.DataFrame(index=m.index)

    fig, axes = plt.subplots(4, 1, figsize=(13, 13), gridspec_kw={"height_ratios": [2.2, 1.4, 1.3, 1.3]})
    x = np.arange(len(m))
    as_of = m.index[-1].date().isoformat() if not m.empty else "unknown"
    cur_state = str(st["state"].iloc[-1]) if not st.empty else "unknown"
    fig.suptitle(f"SQRC V3.0 M01 Market Regime & Breadth Overview · As of {as_of} · State: {cur_state} (Observation)", fontsize=12)

    # Panel 1: SPY + SMA50/200 + Regime Shading
    ax0 = axes[0]
    if "SPY" in m and m["SPY"].notna().any():
        ax0.plot(x, m["SPY"], label="SPY Close", color="#0f172a", linewidth=1.3)
        if "spy_sma50" in m:
            ax0.plot(x, m["spy_sma50"], label="SMA50", color="#2563eb", linewidth=0.9)
        if "spy_sma200" in m:
            ax0.plot(x, m["spy_sma200"], label="SMA200", color="#dc2626", linewidth=1.0)
        # Shade regime bands
        state_vals = st["state"].fillna("unknown").tolist()
        seg_start = 0
        for i in range(1, len(state_vals) + 1):
            if i == len(state_vals) or state_vals[i] != state_vals[seg_start]:
                ax0.axvspan(seg_start, i - 1, color=STATE_COLORS.get(state_vals[seg_start], "#f3f4f6"), alpha=0.55, linewidth=0)
                seg_start = i
        ax0.legend(loc="upper left", ncol=3, fontsize=8)
    ax0.set_title("Panel 1: SPY Price, Moving Averages & Candidate Market Regime Shading")
    ax0.grid(alpha=0.25)

    # Panel 2: PIT Breadth (% above 20/50/200d) or RSP/SPY proxy
    ax1 = axes[1]
    if "above_200d" in b and b["above_200d"].notna().any():
        ax1.plot(x, b["above_200d"] * 100.0, label="% > 200d SMA", color="#7c3aed", linewidth=1.1)
        if "above_50d" in b:
            ax1.plot(x, b["above_50d"] * 100.0, label="% > 50d SMA", color="#2563eb", linewidth=0.9, alpha=0.85)
        if "above_20d" in b:
            ax1.plot(x, b["above_20d"] * 100.0, label="% > 20d SMA", color="#16a34a", linewidth=0.8, alpha=0.7)
        ax1.axhline(60, color="#16a34a", linestyle="--", linewidth=0.7)
        ax1.axhline(40, color="#dc2626", linestyle="--", linewidth=0.7)
        ax1.set_ylim(0, 100)
        ax1.set_ylabel("% PIT Members")
        ax1.legend(loc="upper left", ncol=3, fontsize=8)
        ax1.set_title("Panel 2: PIT Market Breadth (% Above 20/50/200d SMA)")
    elif "rsp_spy_ratio" in m and m["rsp_spy_ratio"].notna().any():
        ax1.plot(x, m["rsp_spy_ratio"], label="RSP / SPY Equal-Weight Ratio", color="#2563eb", linewidth=1.1)
        ax1.legend(loc="upper left", fontsize=8)
        ax1.set_title("Panel 2: Equal-Weight vs Cap-Weight Breadth Proxy (RSP/SPY)")
    ax1.grid(alpha=0.25)

    # Panel 3: VIX, VIX3M & Macro Risk Score
    ax2 = axes[2]
    if "VIX" in m and m["VIX"].notna().any():
        ax2.plot(x, m["VIX"], label="VIX", color="#dc2626", linewidth=1.0)
    if "VIX3M" in m and m["VIX3M"].notna().any():
        ax2.plot(x, m["VIX3M"], label="VIX3M", color="#f59e0b", linewidth=0.9)
    ax2.axhline(20, color="#64748b", linestyle=":", linewidth=0.8)
    ax2.axhline(25, color="#dc2626", linestyle="--", linewidth=0.8)
    ax2.set_ylabel("VIX / VIX3M")
    ax2.legend(loc="upper left", ncol=2, fontsize=8)
    if "macro_risk_score" in m and m["macro_risk_score"].notna().any():
        ax2_r = ax2.twinx()
        ax2_r.plot(x, m["macro_risk_score"], label="Macro Risk Score (0-100, uncalibrated)", color="#0ea5e9", linewidth=0.9, alpha=0.75)
        ax2_r.set_ylim(0, 100)
        ax2_r.set_ylabel("Macro Risk (0-100)")
    ax2.set_title("Panel 3: Volatility Term Structure (VIX/VIX3M) & Uncalibrated Macro Risk Score")
    ax2.grid(alpha=0.25)

    # Panel 4: Sector Rotation Ranking (3/6/12m momentum) or McClellan Oscillator
    ax3 = axes[3]
    rows = (sector_rotation or {}).get("rows") or []
    if rows:
        tks = [r["ticker"] for r in rows]
        moms = [float(r.get("momentum_3_6_12m") or 0.0) * 100.0 for r in rows]
        cols = ["#16a34a" if v >= 0 else "#dc2626" for v in moms]
        ax3.bar(tks, moms, color=cols, width=0.6)
        ax3.axhline(0, color="#475569", linewidth=0.8)
        ax3.set_ylabel("3/6/12M Mom (%)")
        ax3.set_title(f"Panel 4: GICS 11-Sector Rotation Ranking (as of {(sector_rotation or {}).get('as_of', 'unknown')})")
    elif "mcclellan_oscillator" in b and b["mcclellan_oscillator"].notna().any():
        ax3.bar(x, b["mcclellan_oscillator"], color="#6366f1", width=0.8)
        ax3.axhline(0, color="#475569", linewidth=0.8)
        ax3.set_title("Panel 4: Ratio-Adjusted McClellan Oscillator")
    ax3.grid(alpha=0.25)

    step = max(1, len(m) // 8)
    ticks = list(range(0, len(m), step))
    tick_labels = [m.index[i].strftime("%Y-%m-%d") for i in ticks]
    for ax in (ax0, ax1, ax2):
        ax.set_xticks(ticks, tick_labels, rotation=20, ha="right", fontsize=8)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=120)
    plt.close(fig)
    ok, msg = validate_chart_png(out)
    return out, ok, msg
