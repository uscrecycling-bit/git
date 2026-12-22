"""M01 Market Breadth Algorithms — strictly Point-in-Time (PIT) constituents, zero survivorship bias.

Reuses existing SQRC implementations:
- `quant_lab.reversal.mcclellan_breadth` (ratio-adjusted 19/39 EMA McClellan Oscillator)
- `quant_lab.breadth_divergence` (63-session index vs breadth divergence)
- `quant_lab.sector_rotation` (`SECTORS`, `mom`, `latest`)
- `quant_lab.sp500_members` (`parse_snapshots` for historical PIT S&P 500 membership)
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from quant_lab.reversal import mcclellan_breadth
from quant_lab.sector_rotation import SECTORS, latest as sector_rotation_latest, mom as sector_mom


def build_pit_membership_matrix(
    dates: pd.DatetimeIndex,
    pit_snapshots: pd.DataFrame,
    universe_columns: list[str] | pd.Index | None = None,
) -> pd.DataFrame:
    """Build a causal boolean membership matrix `(date x ticker)` from PIT constituent snapshots.

    Each trading date `t` uses ONLY the latest constituent snapshot with `snapshot_date <= t`
    (forward-only as-of join, zero lookahead, preventing survivorship bias).
    """
    if pit_snapshots is None or pit_snapshots.empty:
        raise ValueError("pit_snapshots must be non-empty")
    if not {"date", "set"}.issubset(pit_snapshots.columns):
        raise ValueError("pit_snapshots must contain 'date' and 'set' columns (from sp500_members.parse_snapshots)")
    idx = pd.DatetimeIndex(pd.to_datetime(dates)).normalize().sort_values().unique()
    snaps = pit_snapshots.sort_values("date").reset_index(drop=True)
    snap_dates = pd.DatetimeIndex(pd.to_datetime(snaps["date"])).normalize()

    if universe_columns is None:
        all_tickers = sorted({sym for s in snaps["set"] for sym in s})
    else:
        all_tickers = sorted({str(c).upper().replace(".", "-") for c in universe_columns})
    col_pos = {sym: i for i, sym in enumerate(all_tickers)}
    mat = np.zeros((len(idx), len(all_tickers)), dtype=bool)

    positions = snap_dates.searchsorted(idx, side="right") - 1
    for row_i, snap_i in enumerate(positions):
        if snap_i < 0:
            continue
        for sym in snaps.at[int(snap_i), "set"]:
            j = col_pos.get(sym)
            if j is not None:
                mat[row_i, j] = True
    return pd.DataFrame(mat, index=idx, columns=all_tickers, dtype=bool)


def compute_pit_breadth(
    close: pd.DataFrame,
    members: pd.DataFrame,
    *,
    high: pd.DataFrame | None = None,
    low: pd.DataFrame | None = None,
    spy_close: pd.Series | None = None,
    rsp_close: pd.Series | None = None,
    min_coverage: float = 0.80,
    divergence_lookback: int = 63,
) -> pd.DataFrame:
    """Compute all M01 market breadth indicators strictly over PIT `members` mask.

    Indicators returned (all causal, indexed by trading date):
    - `member_count`, `observed_count`, `coverage`
    - `above_20d`, `above_50d`, `above_200d`
    - `new_high_52w_count`, `new_low_52w_count`, `new_high_52w_pct`, `new_low_52w_pct`, `nh_nl_spread`
    - `advances`, `declines`, `ad_ratio`, `ad_net`, `ad_line`
    - `mcclellan_oscillator` (reused from `quant_lab.reversal.mcclellan_breadth`)
    - `rsp_spy_ratio`, `rsp_spy_rel_20d`, `rsp_spy_rel_63d` (when RSP & SPY provided)
    - `index_breadth_divergence_63d` (when SPY provided)
    - `breadth_score` (0–100 uncalibrated diagnostic composite)
    """
    if not 0 < min_coverage <= 1.0:
        raise ValueError("min_coverage must lie in (0, 1]")
    mem = members.astype(bool).sort_index()
    px = close.reindex(index=mem.index, columns=mem.columns)
    px = px.where(np.isfinite(px) & px.gt(0))

    hi = high.reindex(index=mem.index, columns=mem.columns) if high is not None else px
    lo = low.reindex(index=mem.index, columns=mem.columns) if low is not None else px
    hi = hi.where(np.isfinite(hi) & hi.gt(0))
    lo = lo.where(np.isfinite(lo) & lo.gt(0))

    member_count = mem.sum(axis=1).astype(float)
    valid_px = mem & px.notna()
    observed_count = valid_px.sum(axis=1).astype(float)
    coverage = (observed_count / member_count.where(member_count > 0)).fillna(0.0)
    ok_cov = coverage.ge(min_coverage)

    out = pd.DataFrame(index=mem.index)
    out["member_count"] = member_count
    out["observed_count"] = observed_count
    out["coverage"] = coverage

    # 1) % of PIT stocks above 20d / 50d / 200d SMA
    for win, min_p, col in ((20, 18, "above_20d"), (50, 45, "above_50d"), (200, 180, "above_200d")):
        sma = px.rolling(win, min_periods=min_p).mean()
        eligible = valid_px & sma.notna()
        denom = eligible.sum(axis=1)
        cov_w = denom / member_count.where(member_count > 0)
        out[col] = ((px.gt(sma) & eligible).sum(axis=1) / denom.where(denom > 0)).where(cov_w.ge(min_coverage))

    # 2) Causal 52-week (252 trading sessions) New Highs & New Lows
    # Compare day t against PRIOR 251 sessions (shift(1)) so no same-day circularity
    prior_high = hi.shift(1).rolling(251, min_periods=200).max()
    prior_low = lo.shift(1).rolling(251, min_periods=200).min()
    elig_52w = mem & hi.notna() & lo.notna() & prior_high.notna() & prior_low.notna()
    denom_52w = elig_52w.sum(axis=1)
    cov_52w = denom_52w / member_count.where(member_count > 0)
    nh_cnt = (hi.gt(prior_high) & elig_52w).sum(axis=1).astype(float)
    nl_cnt = (lo.lt(prior_low) & elig_52w).sum(axis=1).astype(float)
    out["new_high_52w_count"] = nh_cnt.where(cov_52w.ge(min_coverage))
    out["new_low_52w_count"] = nl_cnt.where(cov_52w.ge(min_coverage))
    out["new_high_52w_pct"] = (nh_cnt / denom_52w.where(denom_52w > 0)).where(cov_52w.ge(min_coverage))
    out["new_low_52w_pct"] = (nl_cnt / denom_52w.where(denom_52w > 0)).where(cov_52w.ge(min_coverage))
    out["nh_nl_spread"] = out["new_high_52w_pct"] - out["new_low_52w_pct"]

    # 3) Advances / Declines, A/D Ratio, A/D Line
    diff = px.diff().where(mem)
    adv = diff.gt(0).sum(axis=1).astype(float)
    dec = diff.lt(0).sum(axis=1).astype(float)
    moved = adv + dec
    out["advances"] = adv.where(ok_cov)
    out["declines"] = dec.where(ok_cov)
    out["ad_ratio"] = (adv / dec.where(dec > 0)).where(ok_cov)
    out["ad_net"] = ((adv - dec) / moved.where(moved > 0)).where(ok_cov)
    out["ad_line"] = (adv - dec).where(ok_cov, 0.0).cumsum().where(ok_cov)

    # 4) McClellan Oscillator — strictly reuse quant_lab.reversal.mcclellan_breadth
    mc = mcclellan_breadth(px, mem, min_coverage=min_coverage)
    out["mcclellan_oscillator"] = mc["oscillator"]

    # 5) Equal-weight (RSP) vs Cap-weight (SPY) relative performance
    if spy_close is not None and rsp_close is not None:
        spy_s = pd.to_numeric(spy_close, errors="coerce").reindex(mem.index)
        rsp_s = pd.to_numeric(rsp_close, errors="coerce").reindex(mem.index)
        ratio = rsp_s / spy_s.where(spy_s > 0)
        out["rsp_spy_ratio"] = ratio
        out["rsp_spy_rel_20d"] = ratio / ratio.shift(20) - 1.0
        out["rsp_spy_rel_63d"] = ratio / ratio.shift(63) - 1.0
    else:
        out["rsp_spy_ratio"] = np.nan
        out["rsp_spy_rel_20d"] = np.nan
        out["rsp_spy_rel_63d"] = np.nan

    # 6) Causal 63-session Index vs Breadth Divergence
    if spy_close is not None:
        spy_s = pd.to_numeric(spy_close, errors="coerce").reindex(mem.index)
        div_flags = pd.Series(False, index=mem.index, dtype=bool)
        if len(spy_s) > divergence_lookback:
            spy_vals = spy_s.to_numpy()
            a200_vals = out["above_200d"].to_numpy()
            adl_vals = out["ad_line"].to_numpy()
            for i in range(divergence_lookback, len(spy_vals)):
                cur_p = spy_vals[i]
                if not np.isfinite(cur_p):
                    continue
                prior_win = spy_vals[i - divergence_lookback:i]
                if not np.any(np.isfinite(prior_win)):
                    continue
                rel_peak = int(np.nanargmax(prior_win))
                peak_idx = i - divergence_lookback + rel_peak
                if cur_p > prior_win[rel_peak]:
                    a200_div = (
                        np.isfinite(a200_vals[i])
                        and np.isfinite(a200_vals[peak_idx])
                        and (a200_vals[i] < a200_vals[peak_idx] - 0.03)
                    )
                    adl_div = (
                        np.isfinite(adl_vals[i])
                        and np.isfinite(adl_vals[peak_idx])
                        and (adl_vals[i] < adl_vals[peak_idx])
                    )
                    div_flags.iloc[i] = bool(a200_div or adl_div)
        out["index_breadth_divergence_63d"] = div_flags
    else:
        out["index_breadth_divergence_63d"] = False

    # 7) Uncalibrated Breadth Diagnostic Score (0-100, strictly NOT a probability)
    # Weighted mean of available normalized components: above_200d (35%), above_50d (25%),
    # above_20d (15%), nh_nl_spread mapped [-0.15, +0.15]->[0,1] (15%), mcclellan mapped [-0.10,+0.10]->[0,1] (10%)
    nh_norm = ((out["nh_nl_spread"].clip(-0.15, 0.15) + 0.15) / 0.30)
    mc_norm = ((out["mcclellan_oscillator"].clip(-0.10, 0.10) + 0.10) / 0.20)
    comps = pd.DataFrame({
        "a200": out["above_200d"],
        "a50": out["above_50d"],
        "a20": out["above_20d"],
        "nhnl": nh_norm,
        "mc": mc_norm,
    }, index=mem.index)
    weights = pd.Series({"a200": 0.35, "a50": 0.25, "a20": 0.15, "nhnl": 0.15, "mc": 0.10})
    w_avail = comps.notna().mul(weights, axis=1).sum(axis=1)
    weighted_sum = comps.fillna(0.0).mul(weights, axis=1).sum(axis=1)
    out["breadth_score"] = (100.0 * weighted_sum / w_avail.where(w_avail >= 0.50)).round(2)

    return out


def compute_sector_rotation(
    sector_closes: pd.DataFrame,
    spy_close: pd.Series | None = None,
) -> dict[str, Any]:
    """Reuse `quant_lab.sector_rotation` and attach 20d/63d relative strength vs SPY."""
    if sector_closes is None or sector_closes.empty:
        return {"status": "missing", "as_of": None, "rows": [], "source": "quant_lab.sector_rotation"}
    base = sector_rotation_latest(sector_closes)
    if not base:
        return {"status": "missing", "as_of": None, "rows": [], "source": "quant_lab.sector_rotation"}
    close = sector_closes.reindex(columns=list(SECTORS)).dropna(how="all").sort_index()
    spy_aligned = pd.to_numeric(spy_close, errors="coerce").reindex(close.index) if spy_close is not None else None
    enriched_rows = []
    for row in base["rows"]:
        tk = row["ticker"]
        s = pd.to_numeric(close[tk], errors="coerce").dropna() if tk in close.columns else pd.Series(dtype=float)
        rs_20d = rs_63d = None
        if spy_aligned is not None and len(s) >= 21:
            sp = spy_aligned.reindex(s.index).dropna()
            common = s.index.intersection(sp.index)
            if len(common) >= 21:
                rel = s.loc[common] / sp.loc[common]
                rs_20d = round(float(rel.iloc[-1] / rel.iloc[-21] - 1.0), 4)
            if len(common) >= 64:
                rel = s.loc[common] / sp.loc[common]
                rs_63d = round(float(rel.iloc[-1] / rel.iloc[-64] - 1.0), 4)
        enriched_rows.append({
            "rank": int(row["rank"]),
            "ticker": tk,
            "name": row["name"],
            "momentum_3_6_12m": round(float(row["momentum"]), 4) if math.isfinite(float(row["momentum"])) else None,
            "above_10m_ma": bool(row["above_10m"]),
            "rs_vs_spy_20d": rs_20d,
            "rs_vs_spy_63d": rs_63d,
        })
    return {
        "status": "observation",
        "as_of": base["as_of"].isoformat() if hasattr(base["as_of"], "isoformat") else str(base["as_of"]),
        "source": base["source"],
        "period": base["period"],
        "coverage": round(len(enriched_rows) / len(SECTORS), 4),
        "rows": enriched_rows,
    }
