"""SQRC V3.0 M02 趋势识别引擎（温斯坦 + 艾略特波浪 + 海龟 + 墨菲跨市场）。"""
from .backtest import (
    M02_INDEPENDENT_UNIVERSE,
    M02_PHASE_EXPOSURE,
    M02_PREREGISTRATION_LEDGER,
    evaluate_single_asset_m02_vs_baselines,
    run_independent_multi_asset_validation,
    summarize_phase_forward_non_overlap,
)
from .charts import PHASE_COLORS, render_m02_trend_png
from .components import (
    compute_elliott_signals,
    compute_murphy_intermarket,
    compute_turtle_signals,
    compute_weinstein_stage,
    load_ohlcv_csv,
)
from .engine import M02Report, M02TrendEngine
from .phases import PHASE_DEFINITIONS, classify_trend_phases

__all__ = [
    "M02TrendEngine",
    "M02Report",
    "load_ohlcv_csv",
    "compute_weinstein_stage",
    "compute_elliott_signals",
    "compute_turtle_signals",
    "compute_murphy_intermarket",
    "PHASE_DEFINITIONS",
    "classify_trend_phases",
    "M02_INDEPENDENT_UNIVERSE",
    "M02_PHASE_EXPOSURE",
    "M02_PREREGISTRATION_LEDGER",
    "summarize_phase_forward_non_overlap",
    "evaluate_single_asset_m02_vs_baselines",
    "run_independent_multi_asset_validation",
    "PHASE_COLORS",
    "render_m02_trend_png",
]
