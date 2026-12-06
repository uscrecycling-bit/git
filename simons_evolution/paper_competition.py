"""Paired, same-date paper comparison of the official SQM and research challenger."""
from __future__ import annotations
import math
import pandas as pd

CHAMPION = "统一模型"
CHALLENGER = "西蒙斯多信号"
ROUND_TRIP_COST = 0.002  # 0.10% per side, entry and exit

def compare_paired(scored: pd.DataFrame, *, horizon: int, champion: str = CHAMPION,
                   challenger: str = CHALLENGER) -> dict:
    """Compare matured returns on the exact same signal date and ticker.

    scored comes from model_scorecard.score: close signal, next open entry,
    H-session open exit; equity returns are benchmark-relative. Unmatched
    observations are excluded from paired statistics and reported in coverage.
    """
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    if scored.empty:
        return _empty(horizon, champion, challenger)
    required = {"模型", "日期", "代码", "方向收益"}
    if not required.issubset(scored.columns):
        raise ValueError(f"scored data missing columns: {sorted(required - set(scored.columns))}")
    x = scored.loc[scored["模型"].isin([champion, challenger]), list(required)].copy()
    if x.empty:
        return _empty(horizon, champion, challenger)
    x["日期"] = pd.to_datetime(x["日期"]).dt.strftime("%Y-%m-%d")
    x["代码"] = x["代码"].astype(str)
    x["方向收益"] = pd.to_numeric(x["方向收益"], errors="coerce")
    x = x.dropna(subset=["方向收益"]).drop_duplicates(["日期", "代码", "模型"], keep="last")
    wide = x.pivot(index=["日期", "代码"], columns="模型", values="方向收益")
    if champion not in wide or challenger not in wide:
        return _empty(horizon, champion, challenger, len(wide))
    paired = wide[[champion, challenger]].dropna().sort_index()
    if paired.empty:
        return _empty(horizon, champion, challenger, len(wide))
    delta = paired[challenger] - paired[champion]
    std = float(delta.std(ddof=1)) if len(delta) > 1 else math.nan
    t = float(delta.mean() / (std / math.sqrt(len(delta)))) if len(delta) > 1 and std > 0 else None
    rows = [{"date": d, "ticker": tkr, "champion_net": float(a - ROUND_TRIP_COST),
             "challenger_net": float(b - ROUND_TRIP_COST), "delta_net": float(b - a)}
            for (d, tkr), (a, b) in paired.iterrows()]
    return {
        "horizon": int(horizon), "champion": champion, "challenger": challenger,
        "status": "ok", "union_observations": int(len(wide)),
        "paired_observations": int(len(paired)),
        "paired_coverage": float(len(paired) / len(wide)) if len(wide) else 0.0,
        "mean_champion_net": float(paired[champion].mean() - ROUND_TRIP_COST),
        "mean_challenger_net": float(paired[challenger].mean() - ROUND_TRIP_COST),
        "mean_delta_net": float(delta.mean()), "challenger_win_rate": float((delta > 0).mean()),
        "paired_t": t, "paired_t_note": "descriptive_only_overlapping_horizons",
        "round_trip_cost": ROUND_TRIP_COST, "records": rows,
    }

def _empty(horizon: int, champion: str, challenger: str, union: int = 0) -> dict:
    return {
        "horizon": int(horizon), "champion": champion, "challenger": challenger,
        "status": "no_paired_observations", "union_observations": int(union),
        "paired_observations": 0, "paired_coverage": 0.0,
        "mean_champion_net": None, "mean_challenger_net": None,
        "mean_delta_net": None, "challenger_win_rate": None, "paired_t": None,
        "paired_t_note": "descriptive_only_overlapping_horizons",
        "round_trip_cost": ROUND_TRIP_COST, "records": [],
    }
