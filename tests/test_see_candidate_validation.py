from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from simons_evolution.candidate_validation import (
    CandidateValidationError,
    validate_candidate,
)


def _write_inputs(tmp_path, n=80):
    dates = pd.bdate_range("2020-01-01", periods=n)
    # Deterministic rising open series; strategy remains fully invested.
    prices = pd.DataFrame({"Date": dates, "Open": 100 * (1.001 ** np.arange(n))})
    signals = pd.DataFrame({"Date": dates, "Signal": np.ones(n)})
    signal_path, prices_path = tmp_path / "signals.csv", tmp_path / "prices.csv"
    signals.to_csv(signal_path, index=False)
    prices.to_csv(prices_path, index=False)
    return signal_path, prices_path


def test_candidate_validation_is_reproducible_and_records_provenance(tmp_path):
    sig, px = _write_inputs(tmp_path)
    params = {"seed": 123, "n_trials": 4}
    report_a = validate_candidate(sig, px, tmp_path / "a.json", parameters=params, code_commit="a" * 40)
    report_b = validate_candidate(sig, px, tmp_path / "b.json", parameters=params, code_commit="a" * 40)
    assert report_a == report_b
    assert report_a["provenance"]["data_snapshot_sha256"]
    assert report_a["provenance"]["parameters"]["seed"] == 123
    assert report_a["provenance"]["code_commit"] == "a" * 40
    assert report_a["production_weight"] == 0
    assert report_a["production_upgrade_allowed"] is False
    assert json.loads((tmp_path / "a.json").read_text()) == report_a


def test_close_signal_executes_at_next_open_and_charges_one_way_turnover_cost(tmp_path):
    dates = pd.bdate_range("2020-01-01", periods=5)
    pd.DataFrame({"Date": dates, "Open": [100, 100, 110, 110, 110]}).to_csv(tmp_path / "prices.csv", index=False)
    pd.DataFrame({"Date": dates, "Signal": [0, 1, 1, 1, 1]}).to_csv(tmp_path / "signals.csv", index=False)
    report = validate_candidate(
        tmp_path / "signals.csv", tmp_path / "prices.csv", tmp_path / "result.json",
        parameters={"discovery_fraction": 0.5, "minimum_validation_observations": 1,
                    "minimum_validation_t": 999, "maximum_validation_p": 0,
                    "minimum_deflated_sharpe_probability": 1},
        code_commit="b" * 40,
    )
    # Close signal on day 1 enters day 2 open (100); next open is day 3 (110).
    # Later rows are flat; the entry return is therefore 9.9% net of 10 bps.
    assert report["execution_standard"]["execution"] == "next_session_open"
    assert report["execution_standard"]["one_way_cost_bps"] == 10
    assert report["validation"]["strategy_total_return"] == pytest.approx(-0.001)


def test_rejects_invalid_exposures_and_duplicate_dates(tmp_path):
    sig, px = _write_inputs(tmp_path, n=10)
    frame = pd.read_csv(sig)
    frame.loc[0, "Signal"] = 1.5
    frame.to_csv(sig, index=False)
    with pytest.raises(CandidateValidationError, match="target exposure"):
        validate_candidate(sig, px, tmp_path / "out.json", code_commit="c" * 40)

    frame = pd.read_csv(sig)
    frame.loc[0, "Signal"] = 1
    frame.loc[1, "Date"] = frame.loc[0, "Date"]
    frame.to_csv(sig, index=False)
    with pytest.raises(CandidateValidationError, match="duplicate dates"):
        validate_candidate(sig, px, tmp_path / "out.json", code_commit="c" * 40)

def test_rejects_missing_signal_sessions_and_gate_overrides(tmp_path):
    sig, px = _write_inputs(tmp_path, n=12)
    frame = pd.read_csv(sig).drop(index=4)
    frame.to_csv(sig, index=False)
    with pytest.raises(CandidateValidationError, match="every price session"):
        validate_candidate(sig, px, tmp_path / "out.json", code_commit="d" * 40)

    sig, px = _write_inputs(tmp_path, n=12)
    with pytest.raises(CandidateValidationError, match="gates are locked"):
        validate_candidate(sig, px, tmp_path / "out.json",
                           parameters={"cost_bps_one_way": 5}, code_commit="d" * 40)
