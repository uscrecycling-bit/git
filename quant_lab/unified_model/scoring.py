"""Official SQM scoring weights, restricted to validated and implemented factors."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS = {"价值因子": 1.0}
IMPLEMENTED_FACTORS = {"价值因子"}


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


def score_candidates(tickers: pd.Index, value_picks: set, weights: dict[str, float] | None = None,
                     policy_path: Path | None = None) -> pd.Series:
    """Return 0–100 scores. Current one-factor portfolio is membership-weighted only."""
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
    return pd.Series(tickers.isin(value_picks), index=tickers, dtype=float) * (100.0 * value_weight)
