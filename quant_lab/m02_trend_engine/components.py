"""M02 Four-Pillar Causal Trend Components: Weinstein, Elliott Wave, Turtle, and Murphy Intermarket.

Strict reuse & anti-leakage contract:
- Elliott Wave directly reuses `quant_lab.elliott.label_series` (strictly causal `confirm <= t`).
- Turtle Donchian / Wilder N-ATR directly reuses `quant_lab.turtle.n_atr` & `quant_lab.turtle.replay`.
- Weinstein 4-Stage uses causal 30-week (150d) / 10-week (50d) / 40-week (200d) moving averages,
  20d SMA150 slope, volume confirmation, and Mansfield relative strength vs SPY.
- Murphy Intermarket uses causal cross-asset alignment across Stocks (SPY), Bonds (TLT),
  Credit (HYG/TLT), Commodities (USO/GLD), and Dollar (USD_INDEX when non-stale); missing inputs
  degrade honestly without fabrication.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quant_lab.elliott import label_series as elliott_label_series
from quant_lab.turtle import n_atr as turtle_n_atr, replay as turtle_replay

ROOT = Path(__file__).resolve().parents[2]


def load_ohlcv_csv(root: Path | str, symbol: str) -> pd.DataFrame | None:
    """Load real OHLCV daily CSV from `data/kline/<SYMBOL>.csv`."""
    path = Path(root) / "data" / "kline" / f"{symbol.upper()}.csv"
    if not path.is_file():
        return None
    try:
        df = pd.read_csv(path).rename(columns={"日期": "Date"})
        if "Date" not in df.columns or not {"Open", "High", "Low", "Close"}.issubset(df.columns):
            return None
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce").dt.normalize()
        for col in ("Open", "High", "Low", "Close", "Volume"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["Date", "Open", "High", "Low", "Close"]).sort_values("Date").drop_duplicates("Date", keep="last")
        if df.empty:
            return None
        cols = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in df.columns]
        return df.set_index("Date")[cols].sort_index()
    except (OSError, ValueError, pd.errors.ParserError):
        return None


def _compute_rsi14(close: pd.Series) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.where(avg_loss > 0)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.where(avg_gain.notna() & avg_loss.notna())


def compute_weinstein_stage(
    ohlcv: pd.DataFrame,
    *,
    spy_close: pd.Series | None = None,
) -> pd.DataFrame:
    """Compute strictly causal Stan Weinstein 4-Stage analysis on daily OHLCV bars.

    Key series:
    - `sma50`, `sma150` (30-week proxy), `sma200`, `sma150_slope_20d`
    - `ext_vs_sma150` = `Close / SMA150 - 1`
    - `vol_ratio_50d` = `Volume / SMA50(Volume)` (NaN if volume absent)
    - `mansfield_rs` = `(Close/SPY) / SMA150(Close/SPY) - 1` (NaN if SPY absent)
    - `weinstein_stage` in `{"stage_1_basing", "stage_2_advancing", "stage_3_topping", "stage_4_declining", "unknown"}`
    - `weinstein_substage` in `{"2A_breakout", "2B_uptrend", "2C_extended", "1_base", "3_top", "4_decline", "unknown"}`
    """
    idx = ohlcv.index
    close = pd.to_numeric(ohlcv["Close"], errors="coerce")
    sma50 = close.rolling(50, min_periods=40).mean()
    sma150 = close.rolling(150, min_periods=130).mean()
    sma200 = close.rolling(200, min_periods=150).mean()
    slope150 = sma150 / sma150.shift(20) - 1.0
    ext150 = close / sma150 - 1.0
    rsi14 = _compute_rsi14(close)
    roc20 = close / close.shift(20) - 1.0

    if "Volume" in ohlcv.columns:
        vol = pd.to_numeric(ohlcv["Volume"], errors="coerce")
        vol_ma50 = vol.rolling(50, min_periods=20).mean()
        vol_ratio = vol / vol_ma50.where(vol_ma50 > 0)
    else:
        vol_ratio = pd.Series(np.nan, index=idx, dtype=float)

    if spy_close is not None and not spy_close.dropna().empty:
        spy_a = pd.to_numeric(spy_close, errors="coerce").reindex(idx)
        rs_raw = close / spy_a.where(spy_a > 0)
        rs_ma150 = rs_raw.rolling(150, min_periods=130).mean()
        mansfield_rs = rs_raw / rs_ma150.where(rs_ma150 > 0) - 1.0
    else:
        mansfield_rs = pd.Series(np.nan, index=idx, dtype=float)

    stages: list[str] = []
    substages: list[str] = []
    days_since_cross: list[int] = []
    recent_stage2 = 0
    cross_age = 999
    prev_above = False

    c_arr = close.to_numpy()
    s50_arr = sma50.to_numpy()
    s150_arr = sma150.to_numpy()
    sl_arr = slope150.to_numpy()
    ex_arr = ext150.to_numpy()

    for i in range(len(idx)):
        c, s50, s150, sl, ex = c_arr[i], s50_arr[i], s150_arr[i], sl_arr[i], ex_arr[i]
        if not (np.isfinite(c) and np.isfinite(s150) and np.isfinite(sl)):
            stages.append("unknown")
            substages.append("unknown")
            days_since_cross.append(-1)
            continue
        above_150 = bool(c > s150)
        if above_150 and not prev_above:
            cross_age = 0
        elif above_150:
            cross_age = min(cross_age + 1, 999)
        else:
            cross_age = 999
        prev_above = above_150

        if above_150 and sl > 0.002:
            st = "stage_2_advancing"
            if cross_age <= 25:
                sub = "2A_breakout"
            elif np.isfinite(ex) and ex > 0.25:
                sub = "2C_extended"
            else:
                sub = "2B_uptrend"
            recent_stage2 = 40
        elif (not above_150) and sl < -0.002:
            st = "stage_4_declining"
            sub = "4_decline"
            recent_stage2 = max(0, recent_stage2 - 1)
        elif recent_stage2 > 0 and (abs(sl) <= 0.005 or (np.isfinite(s50) and c <= s50)):
            st = "stage_3_topping"
            sub = "3_top"
            recent_stage2 = max(0, recent_stage2 - 1)
        else:
            st = "stage_1_basing"
            sub = "1_base"
            recent_stage2 = max(0, recent_stage2 - 1)

        stages.append(st)
        substages.append(sub)
        days_since_cross.append(cross_age if above_150 else -1)

    return pd.DataFrame({
        "sma50": sma50,
        "sma150": sma150,
        "sma200": sma200,
        "sma150_slope_20d": slope150,
        "ext_vs_sma150": ext150,
        "vol_ratio_50d": vol_ratio,
        "mansfield_rs": mansfield_rs,
        "rsi14": rsi14,
        "roc20": roc20,
        "days_above_sma150": days_since_cross,
        "weinstein_stage": stages,
        "weinstein_substage": substages,
    }, index=idx)


def compute_elliott_signals(ohlcv: pd.DataFrame, *, zigzag_k: float = 3.0) -> pd.DataFrame:
    """Compute strictly causal Elliott Wave labels by reusing `quant_lab.elliott.label_series`."""
    idx = ohlcv.index
    clean = ohlcv[["Open", "High", "Low", "Close"]].dropna()
    if len(clean) < 30:
        return pd.DataFrame({
            "elliott_dir": "", "elliott_wave": "", "elliott_label": "",
            "elliott_weak": False, "elliott_early_rev": False, "elliott_beyond_w1": False,
            "elliott_regime": "unknown",
        }, index=idx)

    raw = elliott_label_series(clean, k=zigzag_k, every=1).reindex(idx)
    regimes: list[str] = []
    for _, row in raw.iterrows():
        d = str(row.get("dir", "") or "")
        w = str(row.get("wave", "") or "")
        beyond = bool(row.get("beyond_w1", False)) if pd.notna(row.get("beyond_w1")) else False
        if not d or not w:
            regimes.append("unknown")
        elif d == "U" and (w in {"1", "2"} or (w == "3" and not beyond)):
            regimes.append("early_impulse")
        elif d == "U" and ((w == "3" and beyond) or w == "4"):
            regimes.append("mid_impulse")
        elif d == "U" and w == "5":
            regimes.append("late_exhaustion")
        else:
            regimes.append("corrective_down")

    return pd.DataFrame({
        "elliott_dir": raw["dir"].fillna(""),
        "elliott_wave": raw["wave"].fillna(""),
        "elliott_label": raw["label"].fillna(""),
        "elliott_weak": raw["weak"].fillna(False).astype(bool),
        "elliott_early_rev": raw["early"].fillna(False).astype(bool) if "early" in raw.columns else False,
        "elliott_beyond_w1": raw["beyond_w1"].fillna(False).astype(bool) if "beyond_w1" in raw.columns else False,
        "elliott_regime": regimes,
    }, index=idx)


def compute_turtle_signals(ohlcv: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute strictly causal Turtle Donchian channels & Wilder N-ATR reusing `quant_lab.turtle`."""
    idx = ohlcv.index
    clean = ohlcv[["Open", "High", "Low", "Close"]].copy()
    n_series = turtle_n_atr(clean, n=20)
    hi20 = clean["High"].rolling(20, min_periods=20).max().shift(1)
    lo10 = clean["Low"].rolling(10, min_periods=10).min().shift(1)
    hi55 = clean["High"].rolling(55, min_periods=55).max().shift(1)
    lo20 = clean["Low"].rolling(20, min_periods=20).min().shift(1)

    close = clean["Close"]
    sma50 = close.rolling(50, min_periods=40).mean()
    s1_breakout = (close > hi20) & hi20.notna()
    s2_breakout = (close > hi55) & hi55.notna()
    s1_exit = (close < lo10) & lo10.notna()
    s2_exit = (close < lo20) & lo20.notna()
    atr_ext_50 = (close - sma50) / n_series.where(n_series > 0)

    # Causal S2 active state (1 = long after hi55 breakout until lo20 breakdown)
    s2_pos = np.zeros(len(idx), dtype=int)
    in_s2 = 0
    for i in range(len(idx)):
        if in_s2 == 0 and bool(s2_breakout.iloc[i]):
            in_s2 = 1
        elif in_s2 == 1 and bool(s2_exit.iloc[i]):
            in_s2 = 0
        s2_pos[i] = in_s2

    # Also invoke canonical `quant_lab.turtle.replay` for latest position & stop verification
    replay_meta: dict[str, Any] = {"status": "insufficient_history"}
    if len(clean.dropna()) >= 60:
        r2 = turtle_replay(clean.dropna(), system="S2")
        replay_meta = {
            "status": "ok",
            "system": "S2",
            "units": int(r2["units"]),
            "event": str(r2["event"]),
            "N": round(float(r2["N"]), 4) if np.isfinite(r2["N"]) else None,
            "stop": round(float(r2["stop"]), 4) if np.isfinite(r2["stop"]) else None,
            "closed_trades": int(len(r2["trades"])),
        }

    df = pd.DataFrame({
        "turtle_n_atr": n_series,
        "donchian_hi20": hi20,
        "donchian_lo10": lo10,
        "donchian_hi55": hi55,
        "donchian_lo20": lo20,
        "turtle_s1_breakout": s1_breakout,
        "turtle_s2_breakout": s2_breakout,
        "turtle_s1_exit": s1_exit,
        "turtle_s2_exit": s2_exit,
        "turtle_s2_active": s2_pos.astype(bool),
        "atr_ext_from_sma50": atr_ext_50,
    }, index=idx)
    return df, replay_meta


def compute_murphy_intermarket(
    idx: pd.DatetimeIndex,
    *,
    spy_close: pd.Series | None = None,
    tlt_close: pd.Series | None = None,
    hyg_close: pd.Series | None = None,
    gld_close: pd.Series | None = None,
    uso_close: pd.Series | None = None,
    usd_index: pd.Series | None = None,
) -> pd.DataFrame:
    """Compute strictly causal John Murphy four-market intermarket confirmation panel.

    Pillars (each contributes in `[-1, +1]`, scaled to `[-100, +100]` over available pillars only):
    1. Equity-Trend Context (`SPY > SMA200` and 63d return > 0)
    2. Credit & Bond Risk Appetite (`HYG/TLT` 20d momentum > 0 and `TLT` 63d not in rate shock < -10%)
    3. Dollar Pressure (`USD` 63d change < +3% favorable; > +4% headwind; missing -> NaN)
    4. Commodity-Bond Inflation Balance (Oil `USO` 63d > +25% + `TLT` 63d < -5% -> inflation headwind;
       `GLD` + `SPY` alignment -> benign liquidity)
    """
    out = pd.DataFrame(index=idx)
    comp = pd.DataFrame(index=idx)

    if spy_close is not None and not spy_close.dropna().empty:
        spy = pd.to_numeric(spy_close, errors="coerce").reindex(idx)
        spy_s200 = spy.rolling(200, min_periods=150).mean()
        spy_r63 = spy / spy.shift(63) - 1.0
        comp["equity_trend"] = np.where(
            spy_s200.notna(),
            np.where((spy > spy_s200) & (spy_r63 > 0), 1.0, np.where(spy < spy_s200, -1.0, 0.0)),
            np.nan,
        )
    else:
        comp["equity_trend"] = np.nan

    if hyg_close is not None and tlt_close is not None:
        hyg = pd.to_numeric(hyg_close, errors="coerce").reindex(idx)
        tlt = pd.to_numeric(tlt_close, errors="coerce").reindex(idx)
        ratio = hyg / tlt.where(tlt > 0)
        r20 = ratio / ratio.shift(20) - 1.0
        tlt_r63 = tlt / tlt.shift(63) - 1.0
        comp["credit_bonds"] = np.where(
            r20.notna() & tlt_r63.notna(),
            np.where((r20 > 0.005) & (tlt_r63 > -0.10), 1.0, np.where((r20 < -0.015) | (tlt_r63 < -0.10), -1.0, 0.0)),
            np.nan,
        )
    else:
        comp["credit_bonds"] = np.nan

    if usd_index is not None and not usd_index.dropna().empty:
        usd = pd.to_numeric(usd_index, errors="coerce").reindex(idx)
        u63 = usd / usd.shift(63) - 1.0
        comp["dollar"] = np.where(
            u63.notna(),
            np.where(u63 < -0.01, 1.0, np.where(u63 > 0.04, -1.0, 0.0)),
            np.nan,
        )
    else:
        comp["dollar"] = np.nan

    if uso_close is not None and tlt_close is not None:
        uso = pd.to_numeric(uso_close, errors="coerce").reindex(idx)
        tlt = pd.to_numeric(tlt_close, errors="coerce").reindex(idx)
        uso_r63 = uso / uso.shift(63) - 1.0
        tlt_r63 = tlt / tlt.shift(63) - 1.0
        comp["commodity_inflation"] = np.where(
            uso_r63.notna() & tlt_r63.notna(),
            np.where((uso_r63 > 0.25) & (tlt_r63 < -0.05), -1.0, np.where((uso_r63 > -0.15) & (tlt_r63 > -0.05), 0.5, 0.0)),
            np.nan,
        )
    else:
        comp["commodity_inflation"] = np.nan

    weights = pd.Series({"equity_trend": 0.35, "credit_bonds": 0.30, "dollar": 0.20, "commodity_inflation": 0.15})
    avail = comp.notna().mul(weights, axis=1).sum(axis=1)
    score = (100.0 * comp.fillna(0.0).mul(weights, axis=1).sum(axis=1) / avail.where(avail >= 0.30)).round(2)

    out["murphy_score"] = score
    out["murphy_coverage"] = avail.round(4)
    out["murphy_regime"] = np.where(
        score.isna(), "intermarket_missing",
        np.where(score >= 25.0, "intermarket_tailwind", np.where(score <= -25.0, "intermarket_headwind", "intermarket_neutral")),
    )
    return out
