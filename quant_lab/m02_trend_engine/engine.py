"""SQRC V3.0 M02 Trend Identification Engine (`M02TrendEngine`) — Weinstein + Elliott + Turtle + Murphy.

Strict boundaries:
- Observation-only (`status="observation"`, `vote_weight=0.0`); NEVER modifies SQM formal weights.
- Uncalibrated fusion score (0–100) is NEVER presented as a real probability (`is_calibrated_probability=False`).
- Seamless SQRC V3.0 `AnalysisResult` (`domain="trend"`, `domain_zh="趋势识别"`) adapter.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any

import pandas as pd

from .components import (
    compute_elliott_signals,
    compute_murphy_intermarket,
    compute_turtle_signals,
    compute_weinstein_stage,
    load_ohlcv_csv,
)
from .phases import PHASE_DEFINITIONS, classify_trend_phases

ROOT = Path(__file__).resolve().parents[2]


def _clean_num(val: Any, digits: int = 4) -> float | None:
    try:
        x = float(val)
        return round(x, digits) if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class M02Report:
    model_id: str
    model_version: str
    symbol: str
    as_of: str | None
    current_phase: str
    current_phase_zh: str
    phase_math_definition: str
    trigger_conditions: str
    confirmation_sessions_required: int
    confirmation_streak: int
    invalidation_condition: str
    invalidation_price: float | None
    trend_fusion_score: float | None
    is_calibrated_probability: bool
    exhaustion_flags_count: int
    exhaustion_reasons: list[str]
    weinstein_snapshot: dict[str, Any]
    elliott_snapshot: dict[str, Any]
    turtle_snapshot: dict[str, Any]
    murphy_snapshot: dict[str, Any]
    provenance: dict[str, Any]
    status: str = "observation"
    vote_weight: float = 0.0

    def __post_init__(self) -> None:
        if self.vote_weight != 0.0:
            raise ValueError("M02 unvalidated trend signals must stay observation-only with vote_weight=0.0")
        if self.is_calibrated_probability:
            raise ValueError("M02 trend_fusion_score is uncalibrated and must never be marked as a real probability")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def render_markdown_report(self) -> str:
        ex_txt = "、".join(self.exhaustion_reasons) if self.exhaustion_reasons else "无"
        lines = [
            f"# SQRC V3.0 · M02 趋势识别深度分析报告 — {self.symbol}（截至 {self.as_of or '未知'}）",
            "",
            "> **验证与合规声明**：本报告为 SQRC V3.0 M02 观察层结果（`status=observation`, `vote_weight=0`），"
            "**不修改 SQM 正式权重、不构成自动交易指令**；融合评分均为**未经概率校准的诊断分，不得表述为真实概率**。",
            "",
            "## 1. 当前趋势生命周期阶段（四阶段核心识别）",
            f"- **当前阶段**：**{self.current_phase_zh}**（`{self.current_phase}`，连续确认 {self.confirmation_streak}/{self.confirmation_sessions_required} 个交易日）",
            f"- **数学定义**：`{self.phase_math_definition}`",
            f"- **触发条件**：{self.trigger_conditions}",
            f"- **动态失效参考位**：`{self.invalidation_price if self.invalidation_price is not None else '数据不足'}`（{self.invalidation_condition}）",
            f"- **四维趋势融合分（0–100，未校准）**：`{self.trend_fusion_score if self.trend_fusion_score is not None else '数据不足'}`",
            f"- **趋势衰竭证据数**：`{self.exhaustion_flags_count}`（明细：{ex_txt}）",
            "",
            "## 2. 四大算法维度快照",
            f"- **温斯坦（Weinstein 4-Stage）**：阶段 `{self.weinstein_snapshot.get('stage')}`（子阶段 `{self.weinstein_snapshot.get('substage')}`），"
            f"Close={self.weinstein_snapshot.get('close')} | SMA50={self.weinstein_snapshot.get('sma50')} | SMA150={self.weinstein_snapshot.get('sma150')} | "
            f"150日斜率={self.weinstein_snapshot.get('sma150_slope_20d')} | Mansfield RS={self.weinstein_snapshot.get('mansfield_rs')}",
            f"- **艾略特波浪（复用 `quant_lab.elliott` 因果数浪）**：标签 `{self.elliott_snapshot.get('label') or '未知'}`，"
            f"状态 `{self.elliott_snapshot.get('regime')}`，弱势标志=`{self.elliott_snapshot.get('weak')}`，提前反转预警=`{self.elliott_snapshot.get('early_rev')}`",
            f"- **海龟交易（复用 `quant_lab.turtle`）**：N-ATR={self.turtle_snapshot.get('n_atr')} | "
            f"Hi20={self.turtle_snapshot.get('donchian_hi20')} | Lo20={self.turtle_snapshot.get('donchian_lo20')} | "
            f"Hi55={self.turtle_snapshot.get('donchian_hi55')} | S2活跃=`{self.turtle_snapshot.get('s2_active')}` | 距50日线N倍数={self.turtle_snapshot.get('atr_ext_from_sma50')}",
            f"- **墨菲跨市场（Murphy Intermarket）**：状态 `{self.murphy_snapshot.get('regime')}`，"
            f"跨市场评分=`{self.murphy_snapshot.get('score')}`（覆盖率 `{self.murphy_snapshot.get('coverage')}`）",
            "",
            "## 3. 数据来源与覆盖率",
            f"- 来源：`{self.provenance.get('source')}` | 有效交易日数：`{self.provenance.get('sessions')}` | 数据状态：`{self.provenance.get('data_quality_status')}`",
            "",
            "*研究观察报告，不构成投资建议。*",
        ]
        return "\n".join(lines)

    def to_v3_analysis_result(self) -> dict[str, Any]:
        """Convert M02Report into SQRC V3.0 `sqrc.analysis_result.v1` compatible dict (`domain='trend'`, `vote_weight=0.0`)."""
        direction = (
            "bullish" if self.current_phase in {"early_trend", "trend_continuation"}
            else "bearish" if self.current_phase == "trend_reversal"
            else "unavailable" if self.current_phase == "unknown"
            else "neutral"
        )
        return {
            "schema_version": "sqrc.analysis_result.v1",
            "domain": "trend",
            "domain_zh": "趋势识别",
            "instrument_id": f"US:EQUITY:{self.symbol}",
            "symbol": self.symbol,
            "signal_time": self.as_of,
            "algorithm_id": self.model_id,
            "algorithm_version": self.model_version,
            "status": "observation",
            "vote_weight": 0.0,
            "direction": direction,
            "score": self.trend_fusion_score,
            "probability": None,
            "probability_calibrated": False,
            "confidence": None,
            "invalidation": f"price={self.invalidation_price} ({self.invalidation_condition})",
            "coverage": self.provenance.get("coverage", 0.0),
            "data_quality_status": self.provenance.get("data_quality_status", "partial"),
            "provenance": self.provenance,
            "m02_detail": {
                "current_phase": self.current_phase,
                "current_phase_zh": self.current_phase_zh,
                "exhaustion_flags_count": self.exhaustion_flags_count,
                "exhaustion_reasons": self.exhaustion_reasons,
                "invalidation_price": self.invalidation_price,
                "weinstein": self.weinstein_snapshot,
                "elliott": self.elliott_snapshot,
                "turtle": self.turtle_snapshot,
                "murphy": self.murphy_snapshot,
            },
        }


class M02TrendEngine:
    """SQRC V3.0 M02 Trend Identification Engine combining Weinstein, Elliott, Turtle, and Murphy."""

    MODEL_ID = "sqrc.v3.m02_trend_engine"
    MODEL_VERSION = "1.0.0"

    def __init__(self, root: Path | str = ROOT):
        self.root = Path(root)

    def _load_intermarket_series(self) -> dict[str, pd.Series | None]:
        out: dict[str, pd.Series | None] = {}
        for sym in ("SPY", "TLT", "HYG", "GLD", "USO"):
            df = load_ohlcv_csv(self.root, sym)
            out[sym] = df["Close"] if df is not None else None
        return out

    def evaluate(
        self,
        symbol: str,
        *,
        ohlcv: pd.DataFrame | None = None,
        spy_close: pd.Series | None = None,
        tlt_close: pd.Series | None = None,
        hyg_close: pd.Series | None = None,
        gld_close: pd.Series | None = None,
        uso_close: pd.Series | None = None,
        usd_index: pd.Series | None = None,
    ) -> tuple[M02Report, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Run full causal M02 evaluation for `symbol`.

        Returns `(M02Report, ohlcv, weinstein_df, elliott_df, turtle_df, phases_df)`.
        """
        sym = symbol.upper()
        src = f"injected:{sym}"
        if ohlcv is None:
            ohlcv = load_ohlcv_csv(self.root, sym)
            src = f"data/kline/{sym}.csv"
        if ohlcv is None or ohlcv.empty:
            defn = PHASE_DEFINITIONS["unknown"]
            empty = M02Report(
                model_id=self.MODEL_ID, model_version=self.MODEL_VERSION, symbol=sym, as_of=None,
                current_phase="unknown", current_phase_zh=defn["zh"],
                phase_math_definition=defn["math_definition"], trigger_conditions=defn["trigger"],
                confirmation_sessions_required=defn["confirm_sessions"], confirmation_streak=0,
                invalidation_condition=defn["invalidation"], invalidation_price=None,
                trend_fusion_score=None, is_calibrated_probability=False,
                exhaustion_flags_count=0, exhaustion_reasons=[],
                weinstein_snapshot={}, elliott_snapshot={}, turtle_snapshot={}, murphy_snapshot={},
                provenance={"source": src, "sessions": 0, "coverage": 0.0, "data_quality_status": "missing"},
            )
            empty_df = pd.DataFrame()
            return empty, empty_df, empty_df, empty_df, empty_df, empty_df

        df = ohlcv.sort_index()
        if spy_close is None and tlt_close is None and hyg_close is None:
            im = self._load_intermarket_series()
            spy_close = im.get("SPY")
            tlt_close = im.get("TLT")
            hyg_close = im.get("HYG")
            gld_close = im.get("GLD")
            uso_close = im.get("USO")

        w_df = compute_weinstein_stage(df, spy_close=spy_close)
        e_df = compute_elliott_signals(df)
        t_df, turtle_replay_meta = compute_turtle_signals(df)
        m_df = compute_murphy_intermarket(
            df.index, spy_close=spy_close, tlt_close=tlt_close, hyg_close=hyg_close,
            gld_close=gld_close, uso_close=uso_close, usd_index=usd_index,
        )
        p_df = classify_trend_phases(df, w_df, e_df, t_df, m_df)

        last_ts = df.index[-1]
        as_of = pd.Timestamp(last_ts).date().isoformat()
        cur_ph = str(p_df["phase"].iloc[-1])
        defn = PHASE_DEFINITIONS[cur_ph]
        ex_raw = str(p_df["exhaustion_reasons"].iloc[-1] or "")
        ex_list = [x for x in ex_raw.split(",") if x]

        w_snap = {
            "close": _clean_num(df["Close"].iloc[-1], 4),
            "sma50": _clean_num(w_df["sma50"].iloc[-1], 4),
            "sma150": _clean_num(w_df["sma150"].iloc[-1], 4),
            "sma200": _clean_num(w_df["sma200"].iloc[-1], 4),
            "sma150_slope_20d": _clean_num(w_df["sma150_slope_20d"].iloc[-1], 4),
            "ext_vs_sma150": _clean_num(w_df["ext_vs_sma150"].iloc[-1], 4),
            "mansfield_rs": _clean_num(w_df["mansfield_rs"].iloc[-1], 4),
            "stage": str(w_df["weinstein_stage"].iloc[-1]),
            "substage": str(w_df["weinstein_substage"].iloc[-1]),
        }
        e_snap = {
            "dir": str(e_df["elliott_dir"].iloc[-1]),
            "wave": str(e_df["elliott_wave"].iloc[-1]),
            "label": str(e_df["elliott_label"].iloc[-1]),
            "regime": str(e_df["elliott_regime"].iloc[-1]),
            "weak": bool(e_df["elliott_weak"].iloc[-1]),
            "early_rev": bool(e_df["elliott_early_rev"].iloc[-1]),
            "beyond_w1": bool(e_df["elliott_beyond_w1"].iloc[-1]),
        }
        t_snap = {
            "n_atr": _clean_num(t_df["turtle_n_atr"].iloc[-1], 4),
            "donchian_hi20": _clean_num(t_df["donchian_hi20"].iloc[-1], 4),
            "donchian_lo10": _clean_num(t_df["donchian_lo10"].iloc[-1], 4),
            "donchian_hi55": _clean_num(t_df["donchian_hi55"].iloc[-1], 4),
            "donchian_lo20": _clean_num(t_df["donchian_lo20"].iloc[-1], 4),
            "s1_breakout": bool(t_df["turtle_s1_breakout"].iloc[-1]),
            "s2_breakout": bool(t_df["turtle_s2_breakout"].iloc[-1]),
            "s2_active": bool(t_df["turtle_s2_active"].iloc[-1]),
            "atr_ext_from_sma50": _clean_num(t_df["atr_ext_from_sma50"].iloc[-1], 2),
            "replay_s2": turtle_replay_meta,
        }
        m_snap = {
            "score": _clean_num(m_df["murphy_score"].iloc[-1], 2),
            "coverage": _clean_num(m_df["murphy_coverage"].iloc[-1], 4),
            "regime": str(m_df["murphy_regime"].iloc[-1]),
        }

        has_enough = cur_ph != "unknown"
        report = M02Report(
            model_id=self.MODEL_ID,
            model_version=self.MODEL_VERSION,
            symbol=sym,
            as_of=as_of,
            current_phase=cur_ph,
            current_phase_zh=defn["zh"],
            phase_math_definition=defn["math_definition"],
            trigger_conditions=defn["trigger"],
            confirmation_sessions_required=int(defn["confirm_sessions"]),
            confirmation_streak=int(p_df["confirmation_streak"].iloc[-1]),
            invalidation_condition=defn["invalidation"],
            invalidation_price=_clean_num(p_df["invalidation_price"].iloc[-1], 4),
            trend_fusion_score=_clean_num(p_df["trend_fusion_score"].iloc[-1], 2),
            is_calibrated_probability=False,
            exhaustion_flags_count=int(p_df["exhaustion_flags_count"].iloc[-1]),
            exhaustion_reasons=ex_list,
            weinstein_snapshot=w_snap,
            elliott_snapshot=e_snap,
            turtle_snapshot=t_snap,
            murphy_snapshot=m_snap,
            provenance={
                "source": src,
                "as_of": as_of,
                "sessions": int(len(df)),
                "coverage": 1.0 if has_enough else round(min(len(df) / 150.0, 1.0), 4),
                "data_quality_status": "ok" if has_enough else "partial",
                "murphy_coverage": m_snap["coverage"],
                "reused_modules": ["quant_lab.elliott.label_series", "quant_lab.turtle.n_atr", "quant_lab.turtle.replay"],
            },
        )
        return report, df, w_df, e_df, t_df, p_df
