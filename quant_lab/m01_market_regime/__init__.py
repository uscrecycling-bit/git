"""SQRC V3.0 M01 市场环境识别引擎（G02）。"""
from .backtest import HISTORICAL_PERIODS, rolling_oos_validation, run_historical_backtest
from .breadth import build_pit_membership_matrix, compute_pit_breadth, compute_sector_rotation
from .charts import STATE_COLORS, render_m01_overview_png
from .engine import M01MarketRegimeEngine, M01Report
from .macro import CROSS_MARKET_ETFS, load_macro_and_cross_market_panel, resolve_murphy_intermarket
from .states import STATE_DEFINITIONS, classify_market_states, compute_risk_warnings, evaluate_warning_signals

__all__ = [
    "M01MarketRegimeEngine",
    "M01Report",
    "build_pit_membership_matrix",
    "compute_pit_breadth",
    "compute_sector_rotation",
    "CROSS_MARKET_ETFS",
    "load_macro_and_cross_market_panel",
    "resolve_murphy_intermarket",
    "STATE_DEFINITIONS",
    "compute_risk_warnings",
    "classify_market_states",
    "evaluate_warning_signals",
    "HISTORICAL_PERIODS",
    "run_historical_backtest",
    "rolling_oos_validation",
    "STATE_COLORS",
    "render_m01_overview_png",
]
