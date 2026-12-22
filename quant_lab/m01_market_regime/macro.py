"""M01 Macro & Cross-Market Engine — reuses existing repo FRED/Alpaca/Cboe data and G01 Murphy hook.

Design rules:
- Zero paid subscriptions; uses existing `data/kline/` ETFs (`SPY`, `QQQ`, `IWM`, `DIA`, `RSP`,
  `GLD`, `USO`, `TLT`, `HYG`, `XL*`) and `data/macro/` (`fred_long.csv`, `vol_family.csv`,
  `credit_spread.csv`, `net_liquidity.csv`, `dollar_rates.csv`).
- Enforces strict PIT publication lags for macro series (weekly Fed WALCL/TGA shifted +1 calendar day,
  credit spread lagged +1 session) so revised/late releases never leak into earlier dates.
- Reuses G01 Murphy Intermarket module automatically if present; falls back cleanly to a minimal
  cross-market snapshot marked `fallback_until_g01_merged` without duplicating G01.
- Never fabricates MOVE bond volatility: marks `move_status="missing"` when absent and clearly
  tags `tlt_vol_20d` as a proxy when used.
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


def _load_kline_close(root: Path, ticker: str) -> pd.Series | None:
    path = root / "data" / "kline" / f"{ticker}.csv"
    if not path.is_file():
        return None
    try:
        df = pd.read_csv(path).rename(columns={"日期": "Date"})
        if "Date" not in df.columns or "Close" not in df.columns:
            return None
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce").dt.normalize()
        df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
        df = df.dropna(subset=["Date", "Close"]).sort_values("Date").drop_duplicates("Date", keep="last")
        if df.empty:
            return None
        return pd.Series(df["Close"].to_numpy(dtype=float), index=pd.DatetimeIndex(df["Date"]), name=ticker)
    except (OSError, ValueError, pd.errors.ParserError):
        return None


def _align_causal_macro(series: pd.Series | None, idx: pd.DatetimeIndex, lag_days: int = 0) -> pd.Series:
    """Align a macro series forward-only onto trading dates after applying publication lag."""
    if series is None or series.dropna().empty:
        return pd.Series(np.nan, index=idx, dtype=float)
    s = pd.to_numeric(series, errors="coerce").dropna()
    s.index = pd.DatetimeIndex(pd.to_datetime(s.index)).normalize() + pd.Timedelta(days=lag_days)
    s = s.sort_index()
    s = s[~s.index.duplicated(keep="last")]
    combined = s.reindex(s.index.union(idx)).sort_index().ffill()
    return combined.reindex(idx)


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

    # Minimal read-only fallback until G01 merges (does NOT duplicate G01's full intermarket framework)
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
    fred_df: pd.DataFrame | None = None,
    vol_df: pd.DataFrame | None = None,
    move_series: pd.Series | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build causal daily Macro + Cross-Market DataFrame and explicit provenance metadata."""
    base = Path(root)
    sources: dict[str, dict[str, Any]] = {}

    etfs: dict[str, pd.Series] = {}
    if etf_closes is not None:
        for sym, s in etf_closes.items():
            if s is not None and not s.dropna().empty:
                etfs[sym.upper()] = pd.to_numeric(s, errors="coerce").dropna().sort_index()
                sources[f"etf:{sym.upper()}"] = {
                    "source": f"injected:{sym.upper()}",
                    "as_of": pd.DatetimeIndex(etfs[sym.upper()].index).max().date().isoformat(),
                    "status": "ok",
                }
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

    # Load FRED long macro history
    if fred_df is None:
        fp = base / "data" / "macro" / "fred_long.csv"
        if fp.is_file():
            try:
                fred_df = pd.read_csv(fp, index_col=0, parse_dates=True).sort_index()
                sources["macro:fred_long"] = {
                    "source": "data/macro/fred_long.csv",
                    "as_of": fred_df.index.max().date().isoformat(),
                    "status": "ok",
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
        }

    # Load Cboe vol_family (VIX / VIX3M)
    if vol_df is None:
        vp = base / "data" / "macro" / "vol_family.csv"
        if vp.is_file():
            try:
                vol_df = pd.read_csv(vp, index_col=0, parse_dates=True).sort_index()
                sources["macro:vol_family"] = {
                    "source": "data/macro/vol_family.csv",
                    "as_of": vol_df.index.max().date().isoformat(),
                    "status": "ok",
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
        }

    # Master trading date index: SPY if available, else union of vol_family / fred_long
    if "SPY" in etfs:
        idx = pd.DatetimeIndex(etfs["SPY"].index).normalize().sort_values().unique()
    elif not vol_df.empty:
        idx = pd.DatetimeIndex(vol_df.index).normalize().sort_values().unique()
    elif not fred_df.empty:
        idx = pd.DatetimeIndex(fred_df.index).normalize().sort_values().unique()
    else:
        return pd.DataFrame(), {"sources": sources, "move_status": "missing", "coverage": 0.0}

    panel = pd.DataFrame(index=idx)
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

    # Cross-market ratios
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

    # Volatility: prefer Cboe vol_family VIX/VIX3M, fallback to fred_long VIX
    vix_s = vol_df["VIX"] if "VIX" in vol_df.columns else (fred_df["VIX"] if "VIX" in fred_df.columns else None)
    vix3m_s = vol_df["VIX3M"] if "VIX3M" in vol_df.columns else None
    panel["VIX"] = _align_causal_macro(vix_s, idx, lag_days=0)
    panel["VIX3M"] = _align_causal_macro(vix3m_s, idx, lag_days=0)
    panel["vix_term_ratio"] = panel["VIX"] / panel["VIX3M"].where(panel["VIX3M"] > 0)

    # MOVE Bond Volatility Index (strictly honest: never fabricated)
    if move_series is not None and not move_series.dropna().empty:
        panel["MOVE"] = _align_causal_macro(move_series, idx, lag_days=0)
        move_status = "ok"
        sources["macro:MOVE"] = {
            "source": "injected:MOVE",
            "as_of": pd.DatetimeIndex(move_series.dropna().index).max().date().isoformat(),
            "status": "ok",
        }
    else:
        panel["MOVE"] = np.nan
        move_status = "missing"
        sources["macro:MOVE"] = {
            "source": "MOVE_unavailable_in_repo",
            "as_of": None,
            "status": "missing",
        }

    # FRED rates, USD, credit spread, and PIT Fed Net Liquidity (WALCL - TGA - RRP, lagged +1 day for Thu release)
    col_map = {
        "DGS10": ("10年美债", 1),
        "DGS2": ("2年美债", 1),
        "T10Y2Y": ("10Y减2Y利差", 1),
        "USD_INDEX": ("美元广义指数", 1),
        "HY_SPREAD": ("高收益债利差", 1),
        "WALCL": ("美联储资产_周三_次日发布", 1),
        "TGA": ("TGA_周三_次日发布", 1),
        "RRP": ("逆回购", 1),
    }
    for dst, (src_col, lag) in col_map.items():
        if src_col in fred_df.columns:
            panel[dst] = _align_causal_macro(fred_df[src_col], idx, lag_days=lag)
        elif dst in fred_df.columns:
            panel[dst] = _align_causal_macro(fred_df[dst], idx, lag_days=lag)
        else:
            panel[dst] = np.nan

    if panel["T10Y2Y"].isna().all() and panel["DGS10"].notna().any() and panel["DGS2"].notna().any():
        panel["T10Y2Y"] = panel["DGS10"] - panel["DGS2"]
    panel["usd_ret_63d"] = panel["USD_INDEX"] / panel["USD_INDEX"].shift(63) - 1.0
    panel["hy_spread_ma60"] = panel["HY_SPREAD"].rolling(60, min_periods=40).mean()
    panel["credit_widening"] = panel["HY_SPREAD"].gt(panel["hy_spread_ma60"])
    # WALCL & TGA in fred_long are in millions USD; RRP in billions USD -> normalize to billions
    if panel["WALCL"].notna().any() and panel["TGA"].notna().any():
        walcl_b = panel["WALCL"] / 1000.0 if panel["WALCL"].dropna().median() > 100_000 else panel["WALCL"]
        tga_b = panel["TGA"] / 1000.0 if panel["TGA"].dropna().median() > 20_000 else panel["TGA"]
        rrp_b = panel["RRP"].fillna(0.0)
        panel["net_liquidity_b"] = walcl_b - tga_b - rrp_b
        panel["net_liq_chg_13w"] = panel["net_liquidity_b"] - panel["net_liquidity_b"].shift(65)
    else:
        panel["net_liquidity_b"] = np.nan
        panel["net_liq_chg_13w"] = np.nan

    # Reuse quant_lab.regime.label for baseline SPY/VIX/VIX3M regime columns
    if "SPY" in etfs and panel["VIX"].notna().any():
        base_lab = base_regime_label(panel["SPY"], panel["VIX"], panel["VIX3M"] if panel["VIX3M"].notna().any() else None)
        panel["base_regime_trend"] = base_lab["趋势"]
        panel["base_regime_vol"] = base_lab["波动"]
        if "期限" in base_lab.columns:
            panel["base_regime_term"] = base_lab["期限"]

    # Uncalibrated Macro Risk Score (0-100: higher = more macro stress; strictly NOT a probability)
    risk_components = pd.DataFrame(index=idx)
    risk_components["vix_stress"] = ((panel["VIX"].clip(12.0, 40.0) - 12.0) / 28.0)
    risk_components["term_inv"] = ((panel["vix_term_ratio"].clip(0.85, 1.15) - 0.85) / 0.30)
    risk_components["curve_inv"] = (((-panel["T10Y2Y"]).clip(-1.0, 1.0) + 1.0) / 2.0)
    risk_components["hy_stress"] = ((panel["HY_SPREAD"].clip(2.5, 8.5) - 2.5) / 6.0)
    if move_status == "ok":
        risk_components["bond_vol"] = ((panel["MOVE"].clip(60.0, 150.0) - 60.0) / 90.0)
    else:
        risk_components["bond_vol"] = ((panel["tlt_vol_20d"].clip(0.08, 0.30) - 0.08) / 0.22)
    risk_components["liq_drain"] = np.where(panel["net_liq_chg_13w"].notna(), (panel["net_liq_chg_13w"] < 0).astype(float), np.nan)

    r_weights = pd.Series({
        "vix_stress": 0.25, "term_inv": 0.20, "curve_inv": 0.15,
        "hy_stress": 0.20, "bond_vol": 0.10, "liq_drain": 0.10,
    })
    avail_w = risk_components.notna().mul(r_weights, axis=1).sum(axis=1)
    panel["macro_risk_score"] = (100.0 * risk_components.fillna(0.0).mul(r_weights, axis=1).sum(axis=1) / avail_w.where(avail_w >= 0.40)).round(2)

    key_cols = ("SPY", "QQQ", "IWM", "DIA", "VIX", "VIX3M", "DGS10", "DGS2", "USD_INDEX", "GLD", "USO", "HY_SPREAD", "MOVE")
    present_keys = sum(1 for c in key_cols if c in panel.columns and panel[c].notna().any())
    meta = {
        "sources": sources,
        "move_status": move_status,
        "bond_vol_note": "MOVE 可用" if move_status == "ok" else "MOVE 缺失，宏观波动子项暂以 TLT 20日年化波动率作代理并显式标注，不冒充 MOVE",
        "coverage": round(present_keys / len(key_cols), 4),
        "intermarket": resolve_murphy_intermarket(panel),
    }
    return panel, meta
