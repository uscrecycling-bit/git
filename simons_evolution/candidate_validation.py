"""Deterministic, provenance-tracked validation for SEE research candidates.

Signals are observed at close on date t and execute at the next session's open.
Returns are measured open-to-open, with 10 bps charged on each unit of turnover.
This module is research-only: it never changes the production model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from quant_lab.overfit import deflated_sharpe

DEFAULT_PARAMETERS = {
    "cost_bps_one_way": 10.0,
    "discovery_fraction": 0.70,
    "minimum_validation_observations": 30,
    "minimum_validation_t": 2.0,
    "maximum_validation_p": 0.01,
    "minimum_deflated_sharpe_probability": 0.95,
    "n_trials": 1,
    "seed": 0,
}


class CandidateValidationError(ValueError):
    """Input does not satisfy the preregistered candidate validation contract."""


def _canonical_hash(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _load_csv(path: str | Path, required: set[str], label: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = required - set(frame.columns)
    if missing:
        raise CandidateValidationError(f"{label} missing columns: {sorted(missing)}")
    if "Date" not in frame:
        raise CandidateValidationError(f"{label} requires Date")
    frame["Date"] = pd.to_datetime(frame["Date"], errors="raise").dt.tz_localize(None)
    if frame["Date"].duplicated().any():
        raise CandidateValidationError(f"{label} has duplicate dates")
    return frame.set_index("Date").sort_index()


def _newey_west_t(values: pd.Series, max_lags: int = 5) -> float:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return float("nan")
    centered = x - x.mean()
    lags = min(max_lags, n - 1)
    long_run_var = float(centered @ centered) / n
    for lag in range(1, lags + 1):
        covariance = float(centered[lag:] @ centered[:-lag]) / n
        long_run_var += 2.0 * (1.0 - lag / (lags + 1.0)) * covariance
    if long_run_var <= 0:
        return float("nan")
    return float(x.mean() / np.sqrt(long_run_var / n))


def _period_metrics(strategy: pd.Series, benchmark: pd.Series, n_trials: int) -> dict[str, Any]:
    strategy = strategy.dropna().astype(float)
    benchmark = benchmark.reindex(strategy.index).dropna().astype(float)
    strategy = strategy.reindex(benchmark.index)
    excess = strategy - benchmark
    n = len(excess)
    t_value = _newey_west_t(excess)
    p_value = float(2 * student_t.sf(abs(t_value), max(n - 1, 1))) if np.isfinite(t_value) else None
    sd = float(strategy.std(ddof=1)) if n > 1 else float("nan")
    sharpe = float(strategy.mean() / sd * np.sqrt(252)) if sd > 0 else None
    dsr = deflated_sharpe(strategy.to_numpy(), n_trials=n_trials)
    return {
        "observations": n,
        "strategy_total_return": float((1 + strategy).prod() - 1) if n else None,
        "benchmark_total_return": float((1 + benchmark).prod() - 1) if n else None,
        "excess_total_return": float((1 + strategy).prod() - (1 + benchmark).prod()) if n else None,
        "annualized_sharpe": sharpe,
        "newey_west_excess_t": t_value if np.isfinite(t_value) else None,
        "two_sided_p_value": p_value,
        "deflated_sharpe_probability": dsr if np.isfinite(dsr) else None,
    }


def validate_candidate(
    signal_path: str | Path,
    prices_path: str | Path,
    output_path: str | Path,
    *,
    parameters: dict[str, Any] | None = None,
    code_commit: str | None = None,
) -> dict[str, Any]:
    """Run reproducible, chronological discovery/validation on an explicit data snapshot.

    signal CSV columns: Date, Signal (target exposure in [0, 1]); price CSV: Date, Open.
    All parameters and files are hashed and included in the report. seed is recorded
    for reproducibility, though this deterministic evaluator uses no randomness.
    """
    params = {**DEFAULT_PARAMETERS, **(parameters or {})}
    fraction = float(params["discovery_fraction"])
    cost_bps = float(params["cost_bps_one_way"])
    n_trials = int(params["n_trials"])
    seed = int(params["seed"])
    if not 0.5 <= fraction < 0.9:
        raise CandidateValidationError("discovery_fraction must be in [0.5, 0.9)")
    locked = {"cost_bps_one_way", "minimum_validation_observations", "minimum_validation_t",
              "maximum_validation_p", "minimum_deflated_sharpe_probability"}
    changed = [key for key in locked if params[key] != DEFAULT_PARAMETERS[key]]
    if changed:
        raise CandidateValidationError(f"standard validation gates are locked: {sorted(changed)}")
    if n_trials < 1:
        raise CandidateValidationError("n_trials must be positive")

    sig_path, px_path = Path(signal_path), Path(prices_path)
    signals = _load_csv(sig_path, {"Signal"}, "signals")
    prices = _load_csv(px_path, {"Open"}, "prices")
    signals["Signal"] = pd.to_numeric(signals["Signal"], errors="raise")
    prices["Open"] = pd.to_numeric(prices["Open"], errors="raise")
    if not signals["Signal"].between(0, 1).all():
        raise CandidateValidationError("Signal must be a target exposure in [0, 1]")
    if (prices["Open"] <= 0).any() or not np.isfinite(prices["Open"]).all():
        raise CandidateValidationError("Open prices must be finite and positive")

    if len(signals) < 4:
        raise CandidateValidationError("need at least four signal sessions")
    expected_sessions = prices.index[(prices.index >= signals.index.min()) & (prices.index <= signals.index.max())]
    if not signals.index.equals(expected_sessions):
        raise CandidateValidationError("signals must include every price session in their date range")
    aligned = prices.loc[signals.index].join(signals[["Signal"]], how="inner").sort_index()
    if len(aligned) < 4:
        raise CandidateValidationError("need at least four aligned sessions")
    open_returns = aligned["Open"].shift(-1).div(aligned["Open"]).sub(1)
    # Signal stamped after close t is held beginning at open t+1.
    position = aligned["Signal"].shift(1).fillna(0.0)
    turnover = position.diff().abs()
    turnover.iloc[0] = position.iloc[0]
    strategy_returns = (position * open_returns - turnover * cost_bps / 10_000).dropna()
    if strategy_returns.empty:
        raise CandidateValidationError("no executable next-open returns")

    dates = strategy_returns.index
    split_idx = int(np.floor(len(dates) * fraction))
    if split_idx < 1 or split_idx >= len(dates):
        raise CandidateValidationError("split produced an empty discovery or validation period")
    split_date = dates[split_idx]
    discovery_mask = dates < split_date
    validation_mask = dates >= split_date
    discovery_returns = strategy_returns.loc[discovery_mask]
    validation_returns = strategy_returns.loc[validation_mask]

    # Fair timing benchmark: constant exposure equal to discovery-period mean exposure.
    # Exposure is chosen without looking at validation returns; only entry/exit friction
    # at the two validation boundaries is charged.
    benchmark_exposure = float(position.loc[discovery_returns.index].mean())
    benchmark_returns = benchmark_exposure * open_returns.loc[validation_returns.index]
    boundary_turnover = pd.Series(0.0, index=validation_returns.index)
    if len(boundary_turnover):
        boundary_turnover.iloc[0] += benchmark_exposure
        boundary_turnover.iloc[-1] += benchmark_exposure
    benchmark_returns = benchmark_returns - boundary_turnover * cost_bps / 10_000

    discovery_benchmark = benchmark_exposure * open_returns.loc[discovery_returns.index]
    discovery_boundary_turnover = pd.Series(0.0, index=discovery_returns.index)
    if len(discovery_boundary_turnover):
        discovery_boundary_turnover.iloc[0] += benchmark_exposure
        discovery_boundary_turnover.iloc[-1] += benchmark_exposure
    discovery_benchmark = discovery_benchmark - discovery_boundary_turnover * cost_bps / 10_000
    discovery_result = _period_metrics(discovery_returns, discovery_benchmark, n_trials)
    validation_result = _period_metrics(validation_returns, benchmark_returns, n_trials)
    min_n = int(params["minimum_validation_observations"])
    min_t = float(params["minimum_validation_t"])
    max_p = float(params["maximum_validation_p"])
    min_dsr = float(params["minimum_deflated_sharpe_probability"])
    passed = (
        validation_result["observations"] >= min_n
        and (validation_result["newey_west_excess_t"] or 0.0) >= min_t
        and validation_result["two_sided_p_value"] is not None
        and validation_result["two_sided_p_value"] < max_p
        and validation_result["deflated_sharpe_probability"] is not None
        and validation_result["deflated_sharpe_probability"] >= min_dsr
        and (validation_result["excess_total_return"] or 0.0) > 0
        and (discovery_result["excess_total_return"] or 0.0) > 0
    )
    snapshot = {
        "signals_sha256": _file_hash(sig_path),
        "prices_sha256": _file_hash(px_path),
    }
    report = {
        "schema_version": "1.0",
        "candidate_status": "passed_research_gate" if passed else "not_validated",
        "production_weight": 0,
        "production_upgrade_allowed": False,
        "provenance": {
            "code_commit": code_commit or _git_commit(),
            "data_snapshot": snapshot,
            "data_snapshot_sha256": _canonical_hash(snapshot),
            "parameters": params,
            "parameters_sha256": _canonical_hash(params),
            "random_seed": seed,
        },
        "execution_standard": {
            "signal_timing": "close_t",
            "execution": "next_session_open",
            "return_interval": "open_to_next_open",
            "one_way_cost_bps": cost_bps,
            "benchmark": "constant exposure fixed to discovery-period mean; same validation calendar",
            "split_date": split_date.date().isoformat(),
            "discovery_start": dates[discovery_mask][0].date().isoformat(),
            "discovery_end": dates[discovery_mask][-1].date().isoformat(),
            "validation_start": dates[validation_mask][0].date().isoformat(),
            "validation_end": dates[validation_mask][-1].date().isoformat(),
            "overlapping_labels": False,
        },
        "discovery": discovery_result,
        "validation": validation_result,
        "limitations": [
            "Research gate only; requires independent review and user approval for any model change.",
            "Deflated Sharpe is a probability estimate and depends on the declared number of trials.",
            "The evaluator does not verify point-in-time correctness of supplied signals or survivorship bias in the input universe.",
        ],
    }
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signals", required=True, help="CSV with Date,Signal (close-time target exposure)")
    parser.add_argument("--prices", required=True, help="CSV with Date,Open")
    parser.add_argument("--output", required=True, help="JSON report destination")
    parser.add_argument("--parameters", help="Optional JSON parameter file")
    parser.add_argument("--code-commit", help="Explicit source commit SHA; defaults to current git HEAD")
    args = parser.parse_args()
    params = json.loads(Path(args.parameters).read_text(encoding="utf-8")) if args.parameters else None
    result = validate_candidate(args.signals, args.prices, args.output, parameters=params, code_commit=args.code_commit)
    print(json.dumps({"candidate_status": result["candidate_status"], "report": args.output}, ensure_ascii=False))


if __name__ == "__main__":
    main()
