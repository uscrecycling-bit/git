"""M01 Market Environment Identification Engine (`M01MarketRegimeEngine`) — integrated into SQRC V3.0.

Strict boundaries (Section VII & VIII):
- Unified output: current state (+ unknown), trend strength, breadth score, top/bottom risk
  evidence, sector rotation ranking, macro risk, data provenance (source, time, coverage),
  and detailed Chinese report.
- Uncalibrated risk scores are NEVER called real probabilities (`is_calibrated_probability=False`).
- Observation-only (`vote_weight=0.0`); NEVER modifies SQM formal weights or builds a second
  composite scoring engine.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any

import pandas as pd

from quant_lab.sector_rotation import SECTORS
from quant_lab.unified_model.gate import market_gate, panic_subsiding, vol_factor

from .backtest import M01_PREREGISTRATION_LEDGER
from .breadth import compute_pit_breadth, compute_sector_rotation
from .macro import _load_kline_close, load_macro_and_cross_market_panel
from .states import STATE_DEFINITIONS, classify_market_states, compute_risk_warnings

ROOT = Path(__file__).resolve().parents[2]


def _clean_num(val: Any, digits: int = 4) -> float | None:
    try:
        x = float(val)
        return round(x, digits) if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class M01Report:
    model_id: str
    model_version: str
    as_of: str | None
    current_state: str
    current_state_zh: str
    state_math_definition: str
    trigger_conditions: str
    confirmation_sessions_required: int
    confirmation_streak: int
    invalidation_condition: str
    trend_strength: float | None
    breadth_score: float | None
    macro_risk_score: float | None
    is_calibrated_probability: bool
    sqm_gate_reference: dict[str, Any]
    top_risk_evidence: list[dict[str, Any]]
    bottom_risk_evidence: list[dict[str, Any]]
    active_warnings: list[str]
    sector_rotation_ranking: list[dict[str, Any]]
    macro_snapshot: dict[str, Any]
    intermarket_adapter: dict[str, Any]
    provenance: dict[str, Any]
    status: str = "observation"
    vote_weight: float = 0.0

    def __post_init__(self) -> None:
        if self.vote_weight != 0.0:
            raise ValueError("M01 unvalidated signals must stay observation-only with vote_weight=0.0")
        if self.is_calibrated_probability:
            raise ValueError("M01 risk scores are uncalibrated and must not be marked as calibrated probabilities")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def render_markdown_report(self) -> str:
        top_ev = "\n".join(f"- **{e['signal']}**：{e['detail']}" for e in self.top_risk_evidence) or "- 当前无显著顶部风险预警"
        bot_ev = "\n".join(f"- **{e['signal']}**：{e['detail']}" for e in self.bottom_risk_evidence) or "- 当前无显著底部构筑/修复信号"
        sec_rows_md = []
        for r in self.sector_rotation_ranking:
            rs63 = r.get("rs_vs_spy_63d")
            rs63_txt = f"{rs63:+.2%}" if rs63 is not None else "—"
            mom_val = r.get("momentum_3_6_12m")
            mom_txt = f"{mom_val:.2%}" if mom_val is not None else "—"
            sec_rows_md.append(
                f"| {r['rank']} | {r['ticker']} ({r['name']}) | {mom_txt} | {'是' if r['above_10m_ma'] else '否'} | {rs63_txt} |"
            )
        sec_lines = "\n".join(sec_rows_md) or "| — | 数据不足 | — | — | — |"
        lines = [
            f"# SQRC V3.0 · M01 市场环境深度分析报告（截至 {self.as_of or '未知'}）",
            "",
            "> **验证与合规声明**：本报告属于 SQRC V3.0 M01 观察层输出（`status=observation`, `vote_weight=0`），"
            "**不修改 SQM 正式权重、不构成自动交易指令**；广度评分、趋势强度与宏观风险评分均为**未经概率校准的诊断分，不得表述为真实概率**。",
            "",
            "## 1. 当前市场状态与核心诊断",
            f"- **当前候选状态**：**{self.current_state_zh}**（`{self.current_state}`，连续确认 {self.confirmation_streak}/{self.confirmation_sessions_required} 个交易日）",
            f"- **数学定义**：`{self.state_math_definition}`",
            f"- **触发条件**：{self.trigger_conditions}",
            f"- **失效条件**：{self.invalidation_condition}",
            f"- **趋势强度（0–100，未校准）**：{self.trend_strength if self.trend_strength is not None else '数据不足'}",
            f"- **市场广度评分（0–100，未校准）**：{self.breadth_score if self.breadth_score is not None else '数据不足'}",
            f"- **宏观风险评分（0–100，未校准）**：{self.macro_risk_score if self.macro_risk_score is not None else '数据不足'}",
            f"- **现有 SQM 大盘闸门对照**：状态 `{self.sqm_gate_reference.get('状态', '未知')}`，仓位上限 `{self.sqm_gate_reference.get('仓位上限', '未知')}`",
            f"- **当前触发预警**：{', '.join(self.active_warnings) if self.active_warnings else '无'}",
            "",
            "## 2. 顶部风险与底部修复证据",
            "### 顶部风险证据",
            top_ev,
            "",
            "### 底部风险 / 修复证据",
            bot_ev,
            "",
            "## 3. 宏观与跨市场快照",
            f"- SPY={self.macro_snapshot.get('SPY')} | QQQ={self.macro_snapshot.get('QQQ')} | IWM={self.macro_snapshot.get('IWM')} | DIA={self.macro_snapshot.get('DIA')}",
            f"- VIX={self.macro_snapshot.get('VIX')} | VIX3M={self.macro_snapshot.get('VIX3M')} | VIX/VIX3M={self.macro_snapshot.get('vix_term_ratio')} | MOVE={self.macro_snapshot.get('MOVE') or '缺失（不伪造）'}",
            f"- 10Y={self.macro_snapshot.get('DGS10')} | 2Y={self.macro_snapshot.get('DGS2')} | 10Y-2Y={self.macro_snapshot.get('T10Y2Y')} | USD={self.macro_snapshot.get('USD_INDEX')}",
            f"- GLD={self.macro_snapshot.get('GLD')} | USO={self.macro_snapshot.get('USO')} | HY利差={self.macro_snapshot.get('HY_SPREAD')} | 净流动性(B$)={self.macro_snapshot.get('net_liquidity_b')}",
            f"- 跨市场适配器：`{self.intermarket_adapter.get('adapter_mode', 'unknown')}`",
            "",
            "## 4. 行业板块轮动排名（复用 `quant_lab.sector_rotation`）",
            "| 排名 | 板块 | 3/6/12月动量 | 站上10月均线 | 63日相对SPY强度 |",
            "|---:|---|---:|:---:|---:|",
            sec_lines,
            "",
            "## 5. 数据来源、时间、Vintage 与过期审计",
            f"- 宏观新鲜覆盖率：`{self.provenance.get('macro_coverage')}` | 广度模式：`{self.provenance.get('breadth_mode')}` | PIT成分验证：`{self.provenance.get('pit_verified')}`",
            f"- MOVE 状态：`{self.provenance.get('move_status')}`（{self.provenance.get('bond_vol_note', '')}）",
            f"- 宏观 Vintage 状态：`vintage_verified_all={self.provenance.get('vintage_verified_all')}`（{self.provenance.get('vintage_disclosure', '')}）",
            f"- 过期宏观序列（已屏蔽为 NaN、不参与评分）：{', '.join(k for k, v in (self.provenance.get('staleness_audit') or {}).items() if v.get('latest_expired_or_missing')) or '无'}",
            "",
            "*研究观察报告，不构成投资建议。*",
        ]
        return "\n".join(lines)

    def to_v3_analysis_result(self) -> dict[str, Any]:
        """Convert M01Report into SQRC V3.0 `sqrc.analysis_result.v1` compatible dict (vote_weight=0.0)."""
        direction = (
            "bullish" if self.current_state in {"strong_bull", "recovery_confirmed"}
            else "bearish" if self.current_state in {"bear", "top_risk"}
            else "unavailable" if self.current_state == "unknown"
            else "neutral"
        )
        return {
            "schema_version": "sqrc.analysis_result.v1",
            "domain": "market_regime",
            "domain_zh": "市场环境",
            "instrument_id": "US:MARKET:SPY",
            "symbol": "SPY",
            "signal_time": self.as_of,
            "algorithm_id": self.model_id,
            "algorithm_version": self.model_version,
            "status": "observation",
            "vote_weight": 0.0,
            "direction": direction,
            "score": self.breadth_score,
            "probability": None,
            "probability_calibrated": False,
            "confidence": None,
            "invalidation": self.invalidation_condition,
            "coverage": self.provenance.get("macro_coverage", 0.0),
            "data_quality_status": "ok" if self.current_state != "unknown" else "partial",
            "provenance": self.provenance,
            "m01_detail": {
                "current_state": self.current_state,
                "current_state_zh": self.current_state_zh,
                "trend_strength": self.trend_strength,
                "breadth_score": self.breadth_score,
                "macro_risk_score": self.macro_risk_score,
                "active_warnings": self.active_warnings,
            },
        }


class M01MarketRegimeEngine:
    """SQRC V3.0 M01 Market Environment Identification Engine."""

    MODEL_ID = "sqrc.v3.m01_market_regime"
    MODEL_VERSION = "1.0.0"

    def __init__(self, root: Path | str = ROOT):
        self.root = Path(root)

    def _load_sector_closes(self) -> pd.DataFrame:
        cols = {}
        for sym in SECTORS:
            s = _load_kline_close(self.root, sym)
            if s is not None:
                cols[sym] = s
        return pd.DataFrame(cols).sort_index() if cols else pd.DataFrame()

    def evaluate(
        self,
        *,
        pit_close: pd.DataFrame | None = None,
        pit_high: pd.DataFrame | None = None,
        pit_low: pd.DataFrame | None = None,
        pit_members: pd.DataFrame | None = None,
        pit_verified: bool = False,
        etf_closes: dict[str, pd.Series] | None = None,
        sector_closes: pd.DataFrame | None = None,
        fred_df: pd.DataFrame | None = None,
        vol_df: pd.DataFrame | None = None,
        move_series: pd.Series | None = None,
        vintage_tables: dict[str, pd.DataFrame] | None = None,
    ) -> tuple[M01Report, pd.DataFrame, pd.DataFrame | None, pd.DataFrame]:
        """Run full M01 evaluation; returns `(M01Report, macro_panel, breadth_df, states_df)`."""
        macro_panel, macro_meta = load_macro_and_cross_market_panel(
            self.root,
            etf_closes=etf_closes,
            fred_df=fred_df,
            vol_df=vol_df,
            move_series=move_series,
            vintage_tables=vintage_tables,
        )
        breadth_df: pd.DataFrame | None = None
        breadth_mode = "unavailable_macro_etf_proxy"
        if pit_close is not None and pit_members is not None and not pit_close.empty and not pit_members.empty:
            breadth_df = compute_pit_breadth(
                pit_close,
                pit_members,
                high=pit_high,
                low=pit_low,
                spy_close=macro_panel.get("SPY") if not macro_panel.empty else None,
                rsp_close=macro_panel.get("RSP") if not macro_panel.empty else None,
            )
            breadth_mode = "pit_constituents_full" if pit_verified else "constituent_panel_unverified_pit"

        if sector_closes is None:
            sector_closes = self._load_sector_closes()
        sec_rot = compute_sector_rotation(sector_closes, spy_close=macro_panel.get("SPY") if not macro_panel.empty else None)

        if macro_panel.empty:
            defn = STATE_DEFINITIONS["unknown"]
            empty_report = M01Report(
                model_id=self.MODEL_ID, model_version=self.MODEL_VERSION, as_of=None,
                current_state="unknown", current_state_zh=defn["zh"],
                state_math_definition=defn["math_definition"], trigger_conditions=defn["trigger"],
                confirmation_sessions_required=defn["confirm_sessions"], confirmation_streak=0,
                invalidation_condition=defn["invalidation"], trend_strength=None,
                breadth_score=None, macro_risk_score=None, is_calibrated_probability=False,
                sqm_gate_reference={}, top_risk_evidence=[], bottom_risk_evidence=[],
                active_warnings=[], sector_rotation_ranking=sec_rot.get("rows", []),
                macro_snapshot={}, intermarket_adapter=macro_meta.get("intermarket", {}),
                provenance={"macro_coverage": 0.0, "breadth_mode": breadth_mode, "pit_verified": pit_verified,
                            "move_status": macro_meta.get("move_status", "missing"),
                            "bond_vol_note": macro_meta.get("bond_vol_note", ""),
                            "sources": macro_meta.get("sources", {})},
            )
            return empty_report, macro_panel, breadth_df, pd.DataFrame()

        warnings_df = compute_risk_warnings(macro_panel, breadth_df)
        states_df = classify_market_states(macro_panel, breadth_df, warnings_df)

        last_idx = macro_panel.index[-1]
        as_of = last_idx.date().isoformat()
        cur_state = str(states_df["state"].iloc[-1])
        defn = STATE_DEFINITIONS[cur_state]
        streak = int(states_df["confirmation_streak"].iloc[-1])
        t_str = _clean_num(states_df["trend_strength"].iloc[-1], 2)

        b_score = None
        above200_latest = None
        if breadth_df is not None and not breadth_df.empty and last_idx in breadth_df.index:
            b_score = _clean_num(breadth_df.at[last_idx, "breadth_score"], 2)
            above200_latest = _clean_num(breadth_df.at[last_idx, "above_200d"], 4)

        m_risk = _clean_num(macro_panel["macro_risk_score"].iloc[-1], 2) if "macro_risk_score" in macro_panel else None
        active_w = [col for col in warnings_df.columns if bool(warnings_df[col].iloc[-1])]

        top_evidence: list[dict[str, Any]] = []
        bottom_evidence: list[dict[str, Any]] = []
        warn_descriptions = {
            "W1_index_up_breadth_down": ("top", "指数 20 日上涨超过 2% 但市场广度下降"),
            "W2_new_high_narrow_participation": ("top", "指数创 63 日新高但参与度/广度缩窄"),
            "W3_tech_smallcap_divergence": ("top", "科技股 QQQ 强于 50 日线而小盘股 IWM 弱于 50 日线且 63 日差值 >6%"),
            "W4_vix_bond_vol_stress": ("top", "VIX 与债券波动率同步异常升温"),
            "W5_expanding_new_lows": ("top", "52 周新低股票比例持续扩大"),
            "W6_breadth_repair_from_extreme": ("bottom", "市场广度由极弱区间转向修复（20日广度反弹 + 动能转正）"),
        }
        for w in active_w:
            side, desc = warn_descriptions.get(w, ("top", w))
            item = {"signal": w, "as_of": as_of, "detail": desc}
            if side == "top":
                top_evidence.append(item)
            else:
                bottom_evidence.append(item)

        # Reference existing SQM market_gate (strictly read-only comparison, never writes weights)
        vf_df = pd.DataFrame({"VIX": macro_panel["VIX"], "VIX3M": macro_panel["VIX3M"]}, index=macro_panel.index)
        panic_ref = panic_subsiding(vf_df, asof=as_of)
        fc_path = self.root / "data" / "forecast" / "spy_oos.csv"
        fc_df = pd.read_csv(fc_path, index_col=0, parse_dates=True).sort_index() if fc_path.is_file() else None
        vol_ref = vol_factor(fc_df, asof=as_of)
        sqm_gate_ref = market_gate(above200_latest, "W6_breadth_repair_from_extreme" in active_w, panic_ref, vol_ref)
        if panic_ref.get("消退"):
            bottom_evidence.append({"signal": "SQM_VIX_panic_subsiding", "as_of": as_of, "detail": f"VIX/VIX3M 从高位 {panic_ref.get('近期最高')} 回落至 {panic_ref.get('比值')}"})

        macro_snap_keys = (
            "SPY", "QQQ", "IWM", "DIA", "RSP", "GLD", "USO", "TLT", "HYG",
            "VIX", "VIX3M", "vix_term_ratio", "MOVE", "tlt_vol_20d",
            "DGS10", "DGS2", "T10Y2Y", "USD_INDEX", "HY_SPREAD", "net_liquidity_b",
        )
        macro_snapshot = {k: _clean_num(macro_panel[k].iloc[-1], 4) for k in macro_snap_keys if k in macro_panel.columns}

        provenance = {
            "as_of": as_of,
            "macro_coverage": macro_meta.get("coverage", 0.0),
            "sector_coverage": sec_rot.get("coverage", 0.0),
            "breadth_mode": breadth_mode,
            "pit_verified": bool(pit_verified),
            "move_status": macro_meta.get("move_status", "missing"),
            "bond_vol_note": macro_meta.get("bond_vol_note", ""),
            "vintage_verified_all": bool(macro_meta.get("vintage_verified_all", False)),
            "vintage_degraded": bool(macro_meta.get("vintage_degraded", True)),
            "degraded_revisable_series": list(macro_meta.get("degraded_revisable_series", [])),
            "vintage_degradation_action": macro_meta.get("vintage_degradation_action", ""),
            "vintage_disclosure": macro_meta.get("vintage_disclosure", ""),
            "staleness_audit": macro_meta.get("staleness_audit", {}),
            "preregistration": M01_PREREGISTRATION_LEDGER,
            "sources": macro_meta.get("sources", {}),
        }

        report = M01Report(
            model_id=self.MODEL_ID,
            model_version=self.MODEL_VERSION,
            as_of=as_of,
            current_state=cur_state,
            current_state_zh=defn["zh"],
            state_math_definition=defn["math_definition"],
            trigger_conditions=defn["trigger"],
            confirmation_sessions_required=int(defn["confirm_sessions"]),
            confirmation_streak=streak,
            invalidation_condition=defn["invalidation"],
            trend_strength=t_str,
            breadth_score=b_score,
            macro_risk_score=m_risk,
            is_calibrated_probability=False,
            sqm_gate_reference=sqm_gate_ref,
            top_risk_evidence=top_evidence,
            bottom_risk_evidence=bottom_evidence,
            active_warnings=active_w,
            sector_rotation_ranking=sec_rot.get("rows", []),
            macro_snapshot=macro_snapshot,
            intermarket_adapter=macro_meta.get("intermarket", {}),
            provenance=provenance,
        )
        return report, macro_panel, breadth_df, states_df
