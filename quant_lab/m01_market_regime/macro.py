"""M01 Macro & Cross-Market Engine — explicit vintage/release-date PIT handling, fixed units,
strict staleness expiration, no zero-fill on missing RRP, and G01 Murphy reuse hook.

PR #169 Review Fixes:
1. True vintage / release-date PIT alignment (`align_vintage_series`) + honest disclosure when
   `fred_long.csv` lacks true ALFRED vintage dates (`vintage_verified=False`).
2. Zero full-sample median unit inference: fixed explicit `MACRO_SERIES_METADATA` unit multipliers.
3. Missing RRP / WALCL / TGA NEVER filled with 0.0 when computing Net Liquidity (`NaN` propagated).
4. Forward-fill strictly bounded by per-series `max_staleness_days`; expired values are masked to
   `NaN` so stale data NEVER participates in `macro_risk_score`, `credit_widening`, or state rules.
"""
from __future__ import annotations

import importlib
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quant_lab.regime import label as base_regime_label

ROOT = Path(__file__).resolve().parents[2]
CROSS_MARKET_ETFS = ("SPY", "QQQ", "IWM", "DIA", "RSP", "GLD", "USO", "TLT", "HYG")

# Explicit, fixed metadata per macro series (NO sample-median unit guessing!)
MACRO_SERIES_METADATA: dict[str, dict[str, Any]] = {
    "VIX": {
        "source_col": "VIX", "unit": "index_pct", "to_canonical_multiplier": 1.0,
        "frequency": "daily", "is_revisable": False, "estimated_lag_days": 0, "max_staleness_days": 5,
    },
    "VIX3M": {
        "source_col": "VIX3M", "unit": "index_pct", "to_canonical_multiplier": 1.0,
        "frequency": "daily", "is_revisable": False, "estimated_lag_days": 0, "max_staleness_days": 5,
    },
    "MOVE": {
        "source_col": "MOVE", "unit": "index_bps", "to_canonical_multiplier": 1.0,
        "frequency": "daily", "is_revisable": False, "estimated_lag_days": 0, "max_staleness_days": 5,
    },
    "DGS10": {
        "source_col": "10年美债", "unit": "percent", "to_canonical_multiplier": 1.0,
        "frequency": "daily", "is_revisable": False, "estimated_lag_days": 1, "max_staleness_days": 5,
    },
    "DGS2": {
        "source_col": "2年美债", "unit": "percent", "to_canonical_multiplier": 1.0,
        "frequency": "daily", "is_revisable": False, "estimated_lag_days": 1, "max_staleness_days": 5,
    },
    "T10Y2Y": {
        "source_col": "10Y减2Y利差", "unit": "percent", "to_canonical_multiplier": 1.0,
        "frequency": "daily", "is_revisable": False, "estimated_lag_days": 1, "max_staleness_days": 5,
    },
    "USD_INDEX": {
        "source_col": "美元广义指数", "unit": "index_jan2006_100", "to_canonical_multiplier": 1.0,
        "frequency": "daily", "is_revisable": True, "estimated_lag_days": 2, "max_staleness_days": 7,
    },
    "HY_SPREAD": {
        "source_col": "高收益债利差", "unit": "percent", "to_canonical_multiplier": 1.0,
        "frequency": "daily", "is_revisable": False, "estimated_lag_days": 1, "max_staleness_days": 5,
    },
    # FRED WALCL & WTREGEN (TGA) are officially published in Millions of USD -> fixed /1000.0 to Billions
    "WALCL": {
        "source_col": "美联储资产_周三_次日发布", "unit": "USD_millions", "to_canonical_multiplier": 0.001,
        "canonical_unit": "USD_billions", "frequency": "weekly_wed_h41",
        "is_revisable": True, "estimated_lag_days": 1, "max_staleness_days": 14,
    },
    "TGA": {
        "source_col": "TGA_周三_次日发布", "unit": "USD_millions", "to_canonical_multiplier": 0.001,
        "canonical_unit": "USD_billions", "frequency": "weekly_wed_h41",
        "is_revisable": True, "estimated_lag_days": 1, "max_staleness_days": 14,
    },
    # FRED RRPONTSYD is officially published in Billions of USD -> fixed *1.0
    "RRP": {
        "source_col": "逆回购", "unit": "USD_billions", "to_canonical_multiplier": 1.0,
        "canonical_unit": "USD_billions", "frequency": "daily",
        "is_revisable": False, "estimated_lag_days": 1, "max_staleness_days": 7,
    },
}


def _load_kline_col(root: Path, ticker: str, col: str = "Close") -> pd.Series | None:
    path = root / "data" / "kline" / f"{ticker}.csv"
    if not path.is_file():
        return None
    try:
        df = pd.read_csv(path).rename(columns={"日期": "Date"})
        if "Date" not in df.columns or col not in df.columns:
            return None
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce").dt.normalize()
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["Date", col]).sort_values("Date").drop_duplicates("Date", keep="last")
        if df.empty:
            return None
        return pd.Series(df[col].to_numpy(dtype=float), index=pd.DatetimeIndex(df["Date"]), name=f"{ticker}_{col}" if col != "Close" else ticker)
    except (OSError, ValueError, pd.errors.ParserError):
        return None


def _load_kline_close(root: Path, ticker: str) -> pd.Series | None:
    return _load_kline_col(root, ticker, "Close")


def _load_kline_open(root: Path, ticker: str) -> pd.Series | None:
    return _load_kline_col(root, ticker, "Open")


def load_vintage_macro_tables(root: Path | str = ROOT) -> dict[str, pd.DataFrame]:
    """Discover real PIT macro vintage CSVs under `data/macro/vintage/<FIELD>.csv`.

    Expected schema: `obs_date,release_date,value`.
    Returns an empty dict when no true vintage CSVs exist in the repository so callers
    explicitly degrade revisable macro series instead of assuming revised snapshots are PIT.
    """
    vdir = Path(root) / "data" / "macro" / "vintage"
    tables: dict[str, pd.DataFrame] = {}
    if not vdir.is_dir():
        return tables
    for field_name in MACRO_SERIES_METADATA:
        fp = vdir / f"{field_name}.csv"
        if not fp.is_file():
            continue
        try:
            df = pd.read_csv(fp)
            if {"obs_date", "release_date", "value"}.issubset(df.columns) and not df.empty:
                tables[field_name] = df[["obs_date", "release_date", "value"]].copy()
        except (OSError, ValueError, pd.errors.ParserError):
            continue
    return tables


def align_vintage_series(
    vintage_df: pd.DataFrame,
    idx: pd.DatetimeIndex,
    *,
    max_staleness_days: int,
    multiplier: float = 1.0,
) -> tuple[pd.Series, pd.Series]:
    """True Point-in-Time vintage alignment from `(obs_date, release_date, value)` records.

    For every target date `t` in `idx`:
    - Considers ONLY records with `release_date <= t` (strictly causal — no future revision leakage).
    - Picks the latest `obs_date` among available releases; if multiple revisions exist for that
      `obs_date` with `release_date <= t`, selects the latest `release_date <= t`.
    - Masks any value whose `t - obs_date > max_staleness_days` to `NaN` (no stale scoring!).
    Returns `(aligned_values, stale_mask)`.
    """
    required = {"obs_date", "release_date", "value"}
    if vintage_df is None or vintage_df.empty or not required <= set(vintage_df.columns):
        return pd.Series(np.nan, index=idx, dtype=float), pd.Series(True, index=idx, dtype=bool)
    df = vintage_df[["obs_date", "release_date", "value"]].copy()
    df["obs_date"] = pd.to_datetime(df["obs_date"], errors="coerce").dt.normalize()
    df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce").dt.normalize()
    df["value"] = pd.to_numeric(df["value"], errors="coerce") * float(multiplier)
    df = df.dropna(subset=["obs_date", "release_date", "value"]).sort_values(
        ["release_date", "obs_date"], kind="stable"
    )
    if df.empty:
        return pd.Series(np.nan, index=idx, dtype=float), pd.Series(True, index=idx, dtype=bool)

    rel_ns = df["release_date"].to_numpy(dtype="datetime64[ns]")
    obs_ns = df["obs_date"].to_numpy(dtype="datetime64[ns]")
    vals = df["value"].to_numpy(dtype=float)

    out_vals = np.full(len(idx), np.nan, dtype=float)
    stale_mask = np.ones(len(idx), dtype=bool)
    idx_ns = idx.to_numpy(dtype="datetime64[ns]")
    max_age_ns = np.timedelta64(int(max_staleness_days), "D")

    # Incrementally maintain latest-known value per obs_date as release_date <= t advances
    known_by_obs: dict[Any, float] = {}
    ptr = 0
    n_rows = len(rel_ns)
    latest_obs = None
    for i, t_ns in enumerate(idx_ns):
        while ptr < n_rows and rel_ns[ptr] <= t_ns:
            o = obs_ns[ptr]
            known_by_obs[o] = vals[ptr]
            if latest_obs is None or o > latest_obs:
                latest_obs = o
            ptr += 1
        if latest_obs is not None:
            age = t_ns - latest_obs
            if age <= max_age_ns:
                out_vals[i] = known_by_obs[latest_obs]
                stale_mask[i] = False
            else:
                out_vals[i] = np.nan
                stale_mask[i] = True
    return pd.Series(out_vals, index=idx, dtype=float), pd.Series(stale_mask, index=idx, dtype=bool)


def align_bounded_causal_series(
    series: pd.Series | None,
    idx: pd.DatetimeIndex,
    *,
    lag_days: int,
    max_staleness_days: int,
    multiplier: float = 1.0,
) -> tuple[pd.Series, pd.Series]:
    """Forward-only causal alignment with hard staleness cutoff (expired values become `NaN`).

    NOTE: When used without true ALFRED vintage tables, this only enforces an estimated release lag
    and DOES NOT eliminate historical macro data revisions; callers must disclose `vintage_verified=False`.
    """
    if series is None or series.dropna().empty:
        return pd.Series(np.nan, index=idx, dtype=float), pd.Series(True, index=idx, dtype=bool)
    s = pd.to_numeric(series, errors="coerce").dropna() * float(multiplier)
    if s.empty:
        return pd.Series(np.nan, index=idx, dtype=float), pd.Series(True, index=idx, dtype=bool)
    obs_dates = pd.DatetimeIndex(pd.to_datetime(s.index)).normalize()
    avail_dates = obs_dates + pd.Timedelta(days=int(lag_days))
    frame = pd.DataFrame({
        "obs_date": obs_dates,
        "release_date": avail_dates,
        "value": s.to_numpy(dtype=float),
    })
    return align_vintage_series(frame, idx, max_staleness_days=max_staleness_days, multiplier=1.0)


def resolve_murphy_intermarket(panel: pd.DataFrame) -> dict[str, Any]:
    """Reuse G01 Murphy Intermarket module if merged; otherwise return a minimal documented fallback."""
    for mod_name in ("quant_lab.intermarket", "quant_lab.murphy_intermarket", "quant_lab.v3.intermarket"):
        try:
            mod = importlib.import_module(mod_name)
            fn = getattr(mod, "evaluate_intermarket", None) or getattr(mod, "analyze", None)
            if callable(fn):
                res = fn(panel)
                return {"adapter_mode": f"reused_g01:{mod_name}", "result": res}
        except ImportError:
            continue

    if panel is None or panel.empty:
        return {"adapter_mode": "fallback_until_g01_merged", "status": "missing", "signals": {}}
    last = panel.iloc[-1]
    signals: dict[str, Any] = {}
    if "tlt_ret_63d" in panel and "spy_ret_63d" in panel:
        tlt_r, spy_r = last.get("tlt_ret_63d"), last.get("spy_ret_63d")
        if pd.notna(tlt_r) and pd.notna(spy_r):
            signals["stock_bond_alignment"] = (
                "risk_on_stocks_lead" if spy_r > 0 and spy_r > tlt_r
                else "flight_to_safety" if tlt_r > 0 and spy_r < 0
                else "dual_selloff_inflation_pressure" if tlt_r < -0.03 and spy_r < -0.03
                else "mixed"
            )
    if "usd_ret_63d" in panel and "gld_ret_63d" in panel:
        usd_r, gld_r = last.get("usd_ret_63d"), last.get("gld_ret_63d")
        if pd.notna(usd_r) and pd.notna(gld_r):
            signals["dollar_commodity_tone"] = (
                "strong_usd_headwind" if usd_r > 0.03
                else "weak_usd_tailwind" if usd_r < -0.03
                else "neutral_usd"
            )
    if "hyg_tlt_rel_20d" in panel and pd.notna(last.get("hyg_tlt_rel_20d")):
        v = float(last["hyg_tlt_rel_20d"])
        signals["credit_appetite"] = "risk_on" if v > 0.01 else ("credit_stress" if v < -0.02 else "neutral")
    return {
        "adapter_mode": "fallback_until_g01_merged",
        "status": "observation",
        "as_of": panel.index[-1].date().isoformat(),
        "signals": signals,
    }


def load_macro_and_cross_market_panel(
    root: Path | str = ROOT,
    *,
    etf_closes: dict[str, pd.Series] | None = None,
    etf_opens: dict[str, pd.Series] | None = None,
    fred_df: pd.DataFrame | None = None,
    vol_df: pd.DataFrame | None = None,
    move_series: pd.Series | None = None,
    vintage_tables: dict[str, pd.DataFrame] | None = None,
    unit_multipliers: dict[str, float] | None = None,
    staleness_overrides: dict[str, int] | None = None,
    exclude_unverified_revisable: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build causal daily Macro + Cross-Market DataFrame with strict staleness expiration,
    fixed units, executable `SPY_OPEN`, and explicit vintage degradation."""
    base = Path(root)
    sources: dict[str, dict[str, Any]] = {}
    merged_vintages = load_vintage_macro_tables(base)
    if vintage_tables:
        merged_vintages.update(vintage_tables)
    vintage_tables = merged_vintages
    unit_multipliers = unit_multipliers or {}
    staleness_overrides = staleness_overrides or {}

    etfs: dict[str, pd.Series] = {}
    spy_open_s: pd.Series | None = None
    if etf_closes is not None:
        for sym, s in etf_closes.items():
            if s is not None and not s.dropna().empty:
                etfs[sym.upper()] = pd.to_numeric(s, errors="coerce").dropna().sort_index()
                sources[f"etf:{sym.upper()}"] = {
                    "source": f"injected:{sym.upper()}",
                    "as_of": pd.DatetimeIndex(etfs[sym.upper()].index).max().date().isoformat(),
                    "status": "ok",
                }
        if etf_opens and "SPY" in etf_opens and etf_opens["SPY"] is not None:
            spy_open_s = pd.to_numeric(etf_opens["SPY"], errors="coerce").dropna().sort_index()
    else:
        for sym in CROSS_MARKET_ETFS:
            s = _load_kline_close(base, sym)
            if s is not None:
                etfs[sym] = s
                sources[f"etf:{sym}"] = {
                    "source": f"data/kline/{sym}.csv",
                    "as_of": s.index.max().date().isoformat(),
                    "status": "ok",
                }
            else:
                sources[f"etf:{sym}"] = {"source": f"data/kline/{sym}.csv", "as_of": None, "status": "missing"}
        spy_open_s = _load_kline_open(base, "SPY")

    if fred_df is None:
        fp = base / "data" / "macro" / "fred_long.csv"
        if fp.is_file():
            try:
                fred_df = pd.read_csv(fp, index_col=0, parse_dates=True).sort_index()
                sources["macro:fred_long"] = {
                    "source": "data/macro/fred_long.csv",
                    "as_of": fred_df.index.max().date().isoformat(),
                    "status": "ok",
                    "vintage_verified": False,
                    "note": "FRED 当前修订快照，不含 ALFRED 历史首次发布版本（vintage），修订类宏观序列已明确降级",
                }
            except (OSError, ValueError, pd.errors.ParserError):
                fred_df = pd.DataFrame()
                sources["macro:fred_long"] = {"source": "data/macro/fred_long.csv", "as_of": None, "status": "invalid"}
        else:
            fred_df = pd.DataFrame()
            sources["macro:fred_long"] = {"source": "data/macro/fred_long.csv", "as_of": None, "status": "missing"}
    else:
        sources["macro:fred_long"] = {
            "source": "injected:fred_long",
            "as_of": pd.DatetimeIndex(fred_df.index).max().date().isoformat() if not fred_df.empty else None,
            "status": "ok" if not fred_df.empty else "missing",
            "vintage_verified": False,
        }

    if vol_df is None:
        vp = base / "data" / "macro" / "vol_family.csv"
        if vp.is_file():
            try:
                vol_df = pd.read_csv(vp, index_col=0, parse_dates=True).sort_index()
                sources["macro:vol_family"] = {
                    "source": "data/macro/vol_family.csv",
                    "as_of": vol_df.index.max().date().isoformat(),
                    "status": "ok",
                    "vintage_verified": True,
                    "note": "交易所/Cboe 每日收盘指数，非修订型宏观统计",
                }
            except (OSError, ValueError, pd.errors.ParserError):
                vol_df = pd.DataFrame()
                sources["macro:vol_family"] = {"source": "data/macro/vol_family.csv", "as_of": None, "status": "invalid"}
        else:
            vol_df = pd.DataFrame()
            sources["macro:vol_family"] = {"source": "data/macro/vol_family.csv", "as_of": None, "status": "missing"}
    else:
        sources["macro:vol_family"] = {
            "source": "injected:vol_family",
            "as_of": pd.DatetimeIndex(vol_df.index).max().date().isoformat() if not vol_df.empty else None,
            "status": "ok" if not vol_df.empty else "missing",
            "vintage_verified": True,
        }

    if "SPY" in etfs:
        idx = pd.DatetimeIndex(etfs["SPY"].index).normalize().sort_values().unique()
    elif not vol_df.empty:
        idx = pd.DatetimeIndex(vol_df.index).normalize().sort_values().unique()
    elif not fred_df.empty:
        idx = pd.DatetimeIndex(fred_df.index).normalize().sort_values().unique()
    else:
        return pd.DataFrame(), {"sources": sources, "move_status": "missing", "coverage": 0.0, "staleness_audit": {}}

    panel = pd.DataFrame(index=idx)
    if spy_open_s is not None:
        panel["SPY_OPEN"] = spy_open_s.reindex(idx)
    for sym in CROSS_MARKET_ETFS:
        if sym in etfs:
            s = etfs[sym].reindex(idx)
            panel[sym] = s
            panel[f"{sym.lower()}_sma50"] = s.rolling(50, min_periods=40).mean()
            panel[f"{sym.lower()}_sma200"] = s.rolling(200, min_periods=150).mean()
            panel[f"{sym.lower()}_ret_20d"] = s / s.shift(20) - 1.0
            panel[f"{sym.lower()}_ret_63d"] = s / s.shift(63) - 1.0
        else:
            panel[sym] = np.nan

    if "QQQ" in etfs and "IWM" in etfs:
        panel["qqq_iwm_ratio"] = panel["QQQ"] / panel["IWM"].where(panel["IWM"] > 0)
        panel["qqq_iwm_ret_diff_63d"] = panel["qqq_ret_63d"] - panel["iwm_ret_63d"]
    if "RSP" in etfs and "SPY" in etfs:
        panel["rsp_spy_ratio"] = panel["RSP"] / panel["SPY"].where(panel["SPY"] > 0)
        panel["rsp_spy_rel_20d"] = panel["rsp_spy_ratio"] / panel["rsp_spy_ratio"].shift(20) - 1.0
        panel["rsp_spy_rel_63d"] = panel["rsp_spy_ratio"] / panel["rsp_spy_ratio"].shift(63) - 1.0
    if "HYG" in etfs and "TLT" in etfs:
        hyg_tlt = panel["HYG"] / panel["TLT"].where(panel["TLT"] > 0)
        panel["hyg_tlt_ratio"] = hyg_tlt
        panel["hyg_tlt_rel_20d"] = hyg_tlt / hyg_tlt.shift(20) - 1.0
    if "TLT" in etfs:
        panel["tlt_vol_20d"] = panel["TLT"].pct_change().rolling(20, min_periods=15).std() * math.sqrt(252)
    else:
        panel["tlt_vol_20d"] = np.nan

    staleness_audit: dict[str, dict[str, Any]] = {}
    vintage_status: dict[str, str] = {}

    def _align_macro_field(field_name: str, raw_series: pd.Series | None) -> pd.Series:
        spec = MACRO_SERIES_METADATA[field_name]
        mult = float(unit_multipliers.get(field_name, spec["to_canonical_multiplier"]))
        max_stale = int(staleness_overrides.get(field_name, spec["max_staleness_days"]))
        if field_name in vintage_tables:
            vals, stale_m = align_vintage_series(
                vintage_tables[field_name], idx, max_staleness_days=max_stale, multiplier=mult,
            )
            vintage_status[field_name] = "true_vintage_release_date"
        else:
            vals, stale_m = align_bounded_causal_series(
                raw_series, idx, lag_days=int(spec["estimated_lag_days"]),
                max_staleness_days=max_stale, multiplier=mult,
            )
            vintage_status[field_name] = (
                "non_revisable_market_series" if not spec["is_revisable"]
                else "degraded_missing_true_vintage"
            )
        staleness_audit[field_name] = {
            "unit": spec.get("canonical_unit") or spec["unit"],
            "multiplier_applied": mult,
            "max_staleness_days": max_stale,
            "latest_expired_or_missing": bool(stale_m.iloc[-1]) if len(stale_m) else True,
            "expired_sessions": int(stale_m.sum()),
            "valid_sessions": int((~stale_m).sum()),
            "vintage_mode": vintage_status[field_name],
        }
        return vals

    # Volatility: Cboe vol_family VIX/VIX3M (with strict 5-day staleness bound)
    vix_raw = vol_df["VIX"] if "VIX" in vol_df.columns else (fred_df["VIX"] if "VIX" in fred_df.columns else None)
    vix3m_raw = vol_df["VIX3M"] if "VIX3M" in vol_df.columns else None
    panel["VIX"] = _align_macro_field("VIX", vix_raw)
    panel["VIX3M"] = _align_macro_field("VIX3M", vix3m_raw)
    panel["vix_term_ratio"] = panel["VIX"] / panel["VIX3M"].where(panel["VIX3M"] > 0)

    if move_series is not None and not move_series.dropna().empty or "MOVE" in vintage_tables:
        panel["MOVE"] = _align_macro_field("MOVE", move_series)
        move_status = "ok"
        sources["macro:MOVE"] = {"source": "injected:MOVE", "as_of": panel["MOVE"].dropna().index.max().date().isoformat() if panel["MOVE"].notna().any() else None, "status": "ok"}
    else:
        panel["MOVE"] = np.nan
        move_status = "missing"
        sources["macro:MOVE"] = {"source": "MOVE_unavailable_in_repo", "as_of": None, "status": "missing"}
        staleness_audit["MOVE"] = {"unit": "index_bps", "max_staleness_days": 5, "latest_expired_or_missing": True, "expired_sessions": len(idx), "valid_sessions": 0, "vintage_mode": "missing"}

    # FRED rates, USD, credit spread, and Fed balance sheet (fixed units, bounded staleness!)
    for field_name in ("DGS10", "DGS2", "T10Y2Y", "USD_INDEX", "HY_SPREAD", "WALCL", "TGA", "RRP"):
        src_col = MACRO_SERIES_METADATA[field_name]["source_col"]
        raw_s = fred_df[src_col] if src_col in fred_df.columns else (fred_df[field_name] if field_name in fred_df.columns else None)
        panel[field_name] = _align_macro_field(field_name, raw_s)

    if panel["T10Y2Y"].isna().all() and panel["DGS10"].notna().any() and panel["DGS2"].notna().any():
        panel["T10Y2Y"] = panel["DGS10"] - panel["DGS2"]
    panel["usd_ret_63d"] = panel["USD_INDEX"] / panel["USD_INDEX"].shift(63) - 1.0
    panel["hy_spread_ma60"] = panel["HY_SPREAD"].rolling(60, min_periods=40).mean()
    panel["credit_widening"] = panel["HY_SPREAD"].gt(panel["hy_spread_ma60"]) & panel["HY_SPREAD"].notna()

    # STRICT FIX #2 & #3:
    # WALCL & TGA already converted via FIXED unit multiplier (0.001: millions -> billions);
    # RRP is NEVER zero-filled! Net Liquidity requires ALL THREE non-stale components.
    all_liq_present = panel["WALCL"].notna() & panel["TGA"].notna() & panel["RRP"].notna()
    panel["net_liquidity_b"] = (panel["WALCL"] - panel["TGA"] - panel["RRP"]).where(all_liq_present)
    panel["net_liq_chg_13w"] = panel["net_liquidity_b"] - panel["net_liquidity_b"].shift(65)

    if "SPY" in etfs and panel["VIX"].notna().any():
        base_lab = base_regime_label(panel["SPY"], panel["VIX"], panel["VIX3M"] if panel["VIX3M"].notna().any() else None)
        panel["base_regime_trend"] = base_lab["趋势"]
        panel["base_regime_vol"] = base_lab["波动"]
        if "期限" in base_lab.columns:
            panel["base_regime_term"] = base_lab["期限"]

    degraded_revisable = sorted(k for k, v in vintage_status.items() if v == "degraded_missing_true_vintage")
    liq_vintage_verified = ("WALCL" not in degraded_revisable) and ("TGA" not in degraded_revisable)

    # Uncalibrated Macro Risk Score (0-100): ONLY consumes non-expired (non-NaN) components,
    # AND degrades unverified revisable liquidity out of scoring when `exclude_unverified_revisable=True`!
    risk_components = pd.DataFrame(index=idx)
    risk_components["vix_stress"] = ((panel["VIX"].clip(12.0, 40.0) - 12.0) / 28.0)
    risk_components["term_inv"] = ((panel["vix_term_ratio"].clip(0.85, 1.15) - 0.85) / 0.30)
    risk_components["curve_inv"] = (((-panel["T10Y2Y"]).clip(-1.0, 1.0) + 1.0) / 2.0)
    risk_components["hy_stress"] = ((panel["HY_SPREAD"].clip(2.5, 8.5) - 2.5) / 6.0)
    if move_status == "ok":
        risk_components["bond_vol"] = ((panel["MOVE"].clip(60.0, 150.0) - 60.0) / 90.0)
    else:
        risk_components["bond_vol"] = ((panel["tlt_vol_20d"].clip(0.08, 0.30) - 0.08) / 0.22)
    if exclude_unverified_revisable and not liq_vintage_verified:
        risk_components["liq_drain"] = np.nan
    else:
        risk_components["liq_drain"] = np.where(panel["net_liq_chg_13w"].notna(), (panel["net_liq_chg_13w"] < 0).astype(float), np.nan)

    r_weights = pd.Series({
        "vix_stress": 0.25, "term_inv": 0.20, "curve_inv": 0.15,
        "hy_stress": 0.20, "bond_vol": 0.10, "liq_drain": 0.10,
    })
    avail_w = risk_components.notna().mul(r_weights, axis=1).sum(axis=1)
    panel["macro_risk_score"] = (100.0 * risk_components.fillna(0.0).mul(r_weights, axis=1).sum(axis=1) / avail_w.where(avail_w >= 0.40)).round(2)

    key_cols = ("SPY", "QQQ", "IWM", "DIA", "VIX", "VIX3M", "DGS10", "DGS2", "USD_INDEX", "GLD", "USO", "HY_SPREAD", "MOVE")
    present_latest = sum(1 for c in key_cols if c in panel.columns and pd.notna(panel[c].iloc[-1]))
    vintage_verified_all = len(degraded_revisable) == 0
    meta = {
        "sources": sources,
        "move_status": move_status,
        "bond_vol_note": "MOVE 可用" if move_status == "ok" else "MOVE 缺失，宏观波动子项暂以 TLT 20日年化波动率作代理并显式标注，不冒充 MOVE",
        "coverage": round(present_latest / len(key_cols), 4),
        "staleness_audit": staleness_audit,
        "vintage_verified_all": vintage_verified_all,
        "vintage_degraded": not vintage_verified_all,
        "degraded_revisable_series": degraded_revisable,
        "vintage_degradation_action": (
            "none_all_true_vintage_or_non_revisable"
            if vintage_verified_all
            else ("revisable_liquidity_excluded_from_macro_risk_score" if exclude_unverified_revisable else "revisable_fallback_opted_in_with_warning")
        ),
        "vintage_disclosure": (
            "所有宏观序列已接入真实历史发布版本（vintage）或非修订市场行情"
            if vintage_verified_all
            else f"仓库缺少真实 ALFRED/H.4.1 历史首次发布版本（data/macro/vintage/*.csv），已对修订型序列 {degraded_revisable} 明确降级并默认移出 macro_risk_score 评分"
        ),
        "intermarket": resolve_murphy_intermarket(panel),
    }
    return panel, meta
