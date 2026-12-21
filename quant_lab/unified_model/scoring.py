"""Official SQM scoring weights, restricted to validated and implemented factors."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS = {"价值因子": 1.0}
IMPLEMENTED_FACTORS = {"价值因子"}
SECTOR_CAP = 0.30
VALUE_SIGNAL_PATH = ROOT / "data/signals/价值因子.csv"
VALUE_METRIC_PATH = ROOT / "data/value_factor_metrics.csv"
SECTOR_MAP_PATH = ROOT / "data/sector_map.csv"
CASHFLOW_FLAGS_PATH = ROOT / "data/cashflow_flags.csv"
W3DATA_PATH = ROOT / "data/w3data/latest.json"
# Higher-is-better unless the column is an explicit rank (1 = cheapest / best).
HIGHER_BETTER_COLS = ("盈利收益率", "价值分", "earnings_yield", "行业中性分")
LOWER_BETTER_COLS = ("行业中性排名", "sector_rank")
CASHFLOW_WARN = "⚠️ 现金流为负"
UNMAPPED_SECTOR_PREFIX = "未映射:"


def _approved(path: Path | None = None) -> list[str]:
    policy_path = path or ROOT / "data/simons/auto_upgrade.json"
    policy = json.loads(policy_path.read_text(encoding="utf-8")) if policy_path.is_file() else {}
    values = policy.get("当前可晋级因子", ["价值因子"])
    if not isinstance(values, list) or any(not isinstance(x, str) for x in values):
        raise ValueError("approved factor list is invalid")
    return values


def validate_weights(weights: dict, *, approved_factors: list[str]) -> dict[str, float]:
    if not isinstance(weights, dict) or not weights:
        raise ValueError("weight mapping must be a nonempty object")
    if set(weights) - set(approved_factors):
        raise ValueError("weight mapping contains a factor outside the approved factor list")
    if set(weights) - IMPLEMENTED_FACTORS:
        raise ValueError("weight mapping contains a factor not implemented by production scoring")
    clean = {}
    for name, value in weights.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"weight for {name} must be a finite number")
        if not 0 <= float(value) <= 1:
            raise ValueError(f"weight for {name} must be in [0, 1]")
        clean[name] = float(value)
    if not math.isclose(sum(clean.values()), 1.0, rel_tol=0.0, abs_tol=1e-8):
        raise ValueError("production weights must sum to 1")
    return clean


def load_weights(path: Path | None = None, policy_path: Path | None = None) -> dict[str, float]:
    path = path or ROOT / "data/simons/weights.json"
    weights = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else DEFAULT_WEIGHTS
    return validate_weights(weights, approved_factors=_approved(policy_path))


def _as_metric_series(metric) -> pd.Series | None:
    if metric is None:
        return None
    if isinstance(metric, pd.Series):
        s = pd.to_numeric(metric, errors="coerce")
    elif isinstance(metric, dict):
        s = pd.to_numeric(pd.Series(metric), errors="coerce")
    else:
        s = pd.to_numeric(pd.Series(metric), errors="coerce")
    s.index = s.index.astype(str)
    s = s[s.map(lambda x: isinstance(x, (int, float)) and math.isfinite(float(x)))]
    return s if len(s) else None


def _metric_from_frame(df: pd.DataFrame) -> tuple[pd.Series | None, bool]:
    """Return (metric, higher_is_better) from the first usable continuous column."""
    if df is None or df.empty:
        return None, True
    cols = {str(c): c for c in df.columns}
    ticker_col = cols.get("代码", cols.get("ticker"))
    if ticker_col is None:
        return None, True
    work = df.copy()
    if "日期" in work.columns:
        work["日期"] = work["日期"].astype(str)
        work = work[work["日期"] == work["日期"].max()]
    work[ticker_col] = work[ticker_col].astype(str)
    for name in HIGHER_BETTER_COLS:
        if name in work.columns:
            s = pd.to_numeric(work.set_index(ticker_col)[name], errors="coerce").dropna()
            if len(s) and s.nunique() > 1:
                return s, True
    for name in LOWER_BETTER_COLS:
        if name in work.columns:
            s = pd.to_numeric(work.set_index(ticker_col)[name], errors="coerce").dropna()
            if len(s) and s.nunique() > 1:
                return s, False
    if "强度" in work.columns:
        s = pd.to_numeric(work.set_index(ticker_col)["强度"], errors="coerce").dropna()
        if len(s) and s.nunique() > 1:
            return s, True
    return None, True


def load_value_metric(root: Path | None = None) -> tuple[pd.Series | None, bool]:
    """Load a continuous value metric if one is already stored; otherwise (None, True)."""
    root = Path(root) if root is not None else ROOT
    signal_path = root / "data/signals/价值因子.csv"
    if signal_path.is_file():
        metric, higher = _metric_from_frame(pd.read_csv(signal_path, dtype={"日期": str, "代码": str}))
        if metric is not None:
            return metric, higher
    metric_path = root / "data/value_factor_metrics.csv"
    if metric_path.is_file():
        metric, higher = _metric_from_frame(pd.read_csv(metric_path, dtype={"日期": str, "代码": str}))
        if metric is not None:
            return metric, higher
    w3_path = root / "data/w3data/latest.json"
    if w3_path.is_file():
        try:
            payload = json.loads(w3_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            payload = {}
        raw = (payload.get("价值前20") or {}).get("盈利收益率")
        metric = _as_metric_series(raw)
        if metric is not None and metric.nunique() > 1:
            return metric, True
    return None, True


def write_value_metrics(rows: dict[str, float], day, path: Path | None = None) -> Path:
    """Upsert one day's earnings-yield snapshot used by continuous SQM ranking."""
    path = Path(path) if path is not None else VALUE_METRIC_PATH
    day = pd.Timestamp(day).strftime("%Y-%m-%d")
    new = pd.DataFrame({"日期": day, "代码": list(rows), "盈利收益率": [float(rows[t]) for t in rows]})
    if path.is_file():
        old = pd.read_csv(path, dtype={"日期": str, "代码": str})
        new = pd.concat([old[old["日期"] != day], new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.sort_values(["日期", "代码"]).to_csv(path, index=False)
    return path


def load_sector_map(root: Path | None = None) -> dict[str, str]:
    path = (Path(root) if root is not None else ROOT) / "data/sector_map.csv"
    if not path.is_file():
        return {}
    df = pd.read_csv(path, dtype=str)
    if not {"代码", "行业ETF"} <= set(df.columns):
        return {}
    out = {}
    for code, sector in zip(df["代码"], df["行业ETF"]):
        if pd.isna(code) or pd.isna(sector) or not str(sector).strip():
            continue
        out[str(code)] = str(sector).strip()
    return out


def load_cashflow_flags(root: Path | None = None) -> pd.DataFrame | None:
    path = (Path(root) if root is not None else ROOT) / "data/cashflow_flags.csv"
    if not path.is_file():
        return None
    return pd.read_csv(path, dtype={"代码": str})


def cashflow_trap_reasons(flags: pd.DataFrame | None, tickers) -> dict[str, str]:
    """Severe cashflow traps = existing ⚠️ 现金流为负 flag (negative OCF, non-financial)."""
    if flags is None or getattr(flags, "empty", True) or "代码" not in flags.columns or "状态" not in flags.columns:
        return {}
    f = flags.drop_duplicates("代码", keep="last").set_index("代码")
    reasons = {}
    for t in tickers:
        t = str(t)
        if t not in f.index:
            continue
        status = str(f.at[t, "状态"])
        if status != CASHFLOW_WARN and not status.startswith("⚠️"):
            continue
        ocf = f.at[t, "经营现金流"] if "经营现金流" in f.columns else None
        filed = f.at[t, "申报日"] if "申报日" in f.columns else ""
        detail = ""
        if ocf is not None and pd.notna(ocf):
            detail = f"，经营现金流 {float(ocf) / 1e8:.1f} 亿美元"
        if filed and str(filed) not in ("", "nan"):
            detail += f"，{filed} 申报"
        reasons[t] = f"现金流陷阱{detail}"
    return reasons


def rank_value_names(tickers, metric=None, *, higher_is_better: bool = True) -> list[str]:
    """Deterministic order: continuous metric, then ticker. Missing metric ranks last."""
    names = [str(t) for t in tickers]
    metric = _as_metric_series(metric)
    if metric is None:
        return sorted(names)

    def key(t: str):
        if t in metric.index and pd.notna(metric.loc[t]):
            value = float(metric.loc[t])
            primary = -value if higher_is_better else value
            return (0, primary, t)
        return (1, 0.0, t)

    return sorted(names, key=key)


def continuous_value_scores(tickers, metric=None, *, higher_is_better: bool = True) -> pd.Series:
    """Map in-list ranks onto (0, 100]. Missing metric column → flat 100."""
    names = [str(t) for t in tickers]
    metric = _as_metric_series(metric)
    usable = metric.reindex(names).dropna() if metric is not None else pd.Series(dtype=float)
    if metric is None or usable.empty or (usable.nunique() <= 1 and len(usable) == len(names)):
        return pd.Series(100.0, index=names, dtype=float)
    ordered = rank_value_names(names, metric, higher_is_better=higher_is_better)
    n = max(len(ordered), 1)
    return pd.Series({t: 100.0 * (n - i) / n for i, t in enumerate(ordered)}, dtype=float).reindex(names)


def apply_sector_cap(ranked: list[str], sectors: dict[str, str] | None, cap: float = SECTOR_CAP) -> tuple[list[str], dict[str, str]]:
    """Keep highest-ranked names; drop lowest-ranked overflow until each mapped sector ≤ cap.

    Unmapped tickers are not grouped into one synthetic sector. Lists too small to
    admit even one name per sector under the cap (n < 1/cap) are left unchanged.
    """
    selected = [str(t) for t in ranked]
    reasons: dict[str, str] = {}
    if not selected or not sectors or cap <= 0:
        return selected, reasons
    sectors = {str(k): str(v) for k, v in sectors.items() if v}

    def sector_of(t: str) -> str | None:
        sec = sectors.get(t)
        return sec if sec else None

    while selected:
        n = len(selected)
        counts: dict[str, int] = {}
        for t in selected:
            sec = sector_of(t)
            if sec:
                counts[sec] = counts.get(sec, 0) + 1
        # Drop only when the sector still has a lower-ranked name to spare.
        # A last remaining name is kept even if n is too small for the share cap.
        overflow = {sec for sec, c in counts.items() if c > 1 and (c / n) > cap + 1e-12}
        if not overflow:
            break
        drop = None
        for t in reversed(selected):
            sec = sector_of(t)
            if sec in overflow:
                drop = t
                break
        if drop is None:
            break
        selected.remove(drop)
        reasons[drop] = f"行业上限 {cap:.0%}（{sector_of(drop)}）"
    return selected, reasons


def select_value_book(tickers, value_picks: set, *, value_metric=None, higher_is_better: bool = True,
                      sectors: dict[str, str] | None = None, cashflow_flags: pd.DataFrame | None = None,
                      sector_cap: float | None = SECTOR_CAP) -> tuple[pd.Series, dict[str, str]]:
    """Filter traps, rank the remaining value list, then apply the single-sector cap."""
    index = pd.Index([str(t) for t in tickers])
    picks = [str(t) for t in value_picks if str(t) in set(index)]
    reasons = cashflow_trap_reasons(cashflow_flags, picks)
    eligible = [t for t in picks if t not in reasons]
    ranked = rank_value_names(eligible, value_metric, higher_is_better=higher_is_better)
    kept, cap_reasons = (ranked, {})
    if sector_cap is not None:
        kept, cap_reasons = apply_sector_cap(ranked, sectors or {}, cap=sector_cap)
    reasons.update(cap_reasons)
    raw = continuous_value_scores(kept, value_metric, higher_is_better=higher_is_better)
    scores = pd.Series(0.0, index=index, dtype=float)
    for t, v in raw.items():
        if t in scores.index:
            scores.loc[t] = float(v)
    return scores, reasons


def score_candidates(tickers: pd.Index, value_picks: set, weights: dict[str, float] | None = None,
                     policy_path: Path | None = None, *, value_metric=None, higher_is_better: bool = True,
                     sectors: dict[str, str] | None = None, cashflow_flags: pd.DataFrame | None = None,
                     sector_cap: float | None = None, return_reasons: bool = False):
    """Return 0–100 scores. Without a continuous metric, value-list membership stays binary 100.

    Sector-cap and cashflow filters run only when the corresponding inputs are supplied,
    so existing callers keep the previous membership scores unless they opt in.
    """
    approved = _approved(policy_path)
    if weights is None:
        try:
            weights = load_weights(policy_path=policy_path)
        except (ValueError, OSError) as e:  # Claude 审核 #73：权重文件坏了不能让每日 SQM 崩，退回已验证的默认权重并报警
            import warnings

            warnings.warn(f"SQM 权重文件无效，退回默认权重：{e}")
            weights = validate_weights(DEFAULT_WEIGHTS, approved_factors=approved)
    else:
        weights = validate_weights(weights, approved_factors=approved)
    value_weight = float(weights.get("价值因子", 0.0))
    scores, reasons = select_value_book(
        tickers, value_picks, value_metric=value_metric, higher_is_better=higher_is_better,
        sectors=sectors, cashflow_flags=cashflow_flags, sector_cap=sector_cap,
    )
    scores = scores * value_weight
    if return_reasons:
        return scores, reasons
    return scores
