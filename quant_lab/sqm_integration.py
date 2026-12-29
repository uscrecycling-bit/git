"""SQM integration entry point: production decisions and isolated SEE diagnostics."""
from pathlib import Path
from importlib.util import find_spec
from .unified_model import load_inputs, market_gate, panic_subsiding, vol_factor, unified_calls


def run_model(root, board, verified_picks, *, asof, above200, flush=False, oneil=None):
    """Preserve existing decision rules; never consume research weights."""
    if asof is None:
        raise ValueError("explicit asof required")
    root = Path(root)
    vf, fc = load_inputs(root)
    gate = market_gate(above200, flush, panic_subsiding(vf, asof=asof),
                       vol_factor(fc, asof=asof), oneil)
    return {"gate": gate, "calls": unified_calls(board, verified_picks, gate)}


def research_status(root):
    """Separate read-only diagnostics; never feed historical labels into decisions."""
    root = Path(root)
    result = {"mode": "research_only", "formal_weights_changed": False}
    if find_spec("ssd") is None:
        result["ssd"] = {"status": "not_installed"}
    else:
        from ssd.data_access import catalog_dict
        result["ssd"] = {"status": "available", "catalog": catalog_dict(root)}
    if find_spec("simons_evolution") is None:
        result["see"] = {"status": "not_installed"}
    else:
        from simons_evolution.forecast_review import load_forecasts, review
        path = root / "data/forecast/spy_oos.csv"
        result["see"] = review(load_forecasts(path)) if path.is_file() else {"status": "missing_data"}
    return result
