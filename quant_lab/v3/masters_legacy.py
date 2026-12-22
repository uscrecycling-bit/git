"""Master Algorithms Integration Registry & Legacy Composite Models Retirement Map.

Requirement 4:
- Integrate existing master algorithms (Murphy, Wyckoff, Weinstein, Minervini, O'Neil,
  Turtle, Elliott, SEC Value/Piotroski F-Score) into V3.0's 10 domains while keeping ALL
  original code, backtest records, and validated factors intact.
- Retire legacy composite models (`大道至简`, `六A / 6A`, `三合一`, `pro_model`) from
  authoritative formal scoring (`formal_authority=False`, `vote_weight=0.0`,
  `can_write_weights=False`), keeping them available solely as read-only historical
  benchmarks and rollback references.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .contracts import DOMAIN_ID_TO_ZH

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class MasterAlgorithmEntry:
    algorithm_id: str
    master_name: str
    v3_domain: str
    source_module: str
    entry_symbol: str
    validation_status: str  # "validated_factor" | "observation_only"
    preserves_legacy_code: bool = True
    notes: str = ""

    def __post_init__(self) -> None:
        if self.v3_domain not in DOMAIN_ID_TO_ZH:
            raise ValueError(f"unknown v3_domain: {self.v3_domain!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LegacyModelEntry:
    model_id: str
    display_name: str
    status: str  # "deprecated_from_formal_scoring" | "independent_observation"
    replaced_by: str
    preserved_paths: tuple[str, ...]
    formal_authority: bool = False
    vote_weight: float = 0.0
    can_write_weights: bool = False
    rollback_retained: bool = True
    notes: str = ""

    def __post_init__(self) -> None:
        if self.formal_authority or self.can_write_weights or self.vote_weight != 0.0:
            raise ValueError("Legacy composite models cannot hold formal_authority, non-zero vote_weight, or weight write access")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


MASTER_ALGORITHMS: tuple[MasterAlgorithmEntry, ...] = (
    MasterAlgorithmEntry(
        algorithm_id="master.value_earnings_yield",
        master_name="格雷厄姆/价值因子（盈利收益率前20%）",
        v3_domain="valuation",
        source_module="quant_lab.unified_model.scoring",
        entry_symbol="score_candidates",
        validation_status="validated_factor",
        notes="当前 SQM 唯一正式获批权重因子（权重 1.0，冻结）。",
    ),
    MasterAlgorithmEntry(
        algorithm_id="master.weinstein_stage",
        master_name="温斯坦四阶段（Stan Weinstein）",
        v3_domain="trend",
        source_module="scripts.resonance_board",
        entry_symbol="stage",
        validation_status="observation_only",
        notes="整合进趋势识别域，保留原共振榜阶段实现。",
    ),
    MasterAlgorithmEntry(
        algorithm_id="master.elliott_wave",
        master_name="艾略特波浪（EWT ZigZag）",
        v3_domain="trend",
        source_module="quant_lab.elliott",
        entry_symbol="label_series",
        validation_status="observation_only",
        notes="整合进趋势识别域，标明确认拐点与暂定状态。",
    ),
    MasterAlgorithmEntry(
        algorithm_id="master.wyckoff_events",
        master_name="威科夫量价结构（Wyckoff）",
        v3_domain="bottom",
        source_module="quant_lab.four_masters",
        entry_symbol="institution_wyckoff_row",
        validation_status="observation_only",
        notes="吸筹/弹簧映射到底部识别域，派发/上冲回落映射到顶部识别域。",
    ),
    MasterAlgorithmEntry(
        algorithm_id="master.turtle_s1_s2",
        master_name="海龟交易系统 S1/S2（Richard Dennis）",
        v3_domain="breakout_growth",
        source_module="quant_lab.turtle",
        entry_symbol="replay",
        validation_status="observation_only",
        notes="整合进突破成长域与风险控制止损参考。",
    ),
    MasterAlgorithmEntry(
        algorithm_id="master.minervini_vcp",
        master_name="米勒维尼 VCP（Mark Minervini）",
        v3_domain="breakout_growth",
        source_module="scripts.resonance_board",
        entry_symbol="vcp",
        validation_status="observation_only",
        notes="整合进突破成长域。",
    ),
    MasterAlgorithmEntry(
        algorithm_id="master.oneil_can_slim",
        master_name="欧奈尔大盘状态与量价突破（William O'Neil）",
        v3_domain="market_regime",
        source_module="quant_lab.four_masters",
        entry_symbol="price_signal_row",
        validation_status="observation_only",
        notes="市场状态沿用 SQM 大盘闸门参数；个股 RS 观察保留。",
    ),
    MasterAlgorithmEntry(
        algorithm_id="master.piotroski_fscore",
        master_name="Piotroski F分数与现金流质量",
        v3_domain="valuation",
        source_module="quant_lab.master_screens",
        entry_symbol="scores",
        validation_status="observation_only",
        notes="整合进智能估值域，基于 SEC 按申报日 PIT 基本面。",
    ),
)

LEGACY_MODELS: tuple[LegacyModelEntry, ...] = (
    LegacyModelEntry(
        model_id="legacy.dadao_zhijian",
        display_name="大道至简（旧纪律/趋势综合模型）",
        status="deprecated_from_formal_scoring",
        replaced_by="SQM (quant_lab.unified_model)",
        preserved_paths=("quant_lab/unified_model/discipline.py", "shared/三套模型.md"),
        notes="顶部退出与止损纪律已吸收至 SQM 第三层；不再作为独立正式评分模型。",
    ),
    LegacyModelEntry(
        model_id="legacy.six_a",
        display_name="六A / 6A（旧六维综合打分模型）",
        status="deprecated_from_formal_scoring",
        replaced_by="SQM (quant_lab.unified_model) + V3 10-Domain Observations",
        preserved_paths=("quant_lab/six_a.py", "quant_lab/sixa.py", "scripts/sixa_v2.py", "docs/sixa.json"),
        notes="历史代码与 docs/sixa.json 兼容输出完整保留；逐步退出正式评分入口。",
    ),
    LegacyModelEntry(
        model_id="legacy.pro_model",
        display_name="三合一 / Pro Model（旧多因子综合原型）",
        status="deprecated_from_formal_scoring",
        replaced_by="SQM (quant_lab.unified_model)",
        preserved_paths=("quant_lab/pro_model.py",),
        notes="历史代码与回测对照完整保留；不参与正式评分与权重决策。",
    ),
    LegacyModelEntry(
        model_id="legacy.lucky_model",
        display_name="幸运模型（W3Data 10 仪表盘独立观察）",
        status="independent_observation",
        replaced_by="SQM (formal) / V3 market_regime (observation)",
        preserved_paths=("shared/幸运模型.md", "shared/W3Data学习笔记.md"),
        notes="保留为独立观察基准，不进 SQM 正式权重。",
    ),
)


def list_masters_by_domain(domain_id: str | None = None) -> list[dict[str, Any]]:
    items = MASTER_ALGORITHMS if domain_id is None else [m for m in MASTER_ALGORITHMS if m.v3_domain == domain_id]
    return [m.to_dict() for m in items]


def verify_legacy_preservation(root: Path | str = ROOT) -> dict[str, Any]:
    """Check that historical models and files remain preserved (Requirement 4 & 7)."""
    base = Path(root)
    report: dict[str, Any] = {"all_preserved": True, "models": {}}
    for entry in LEGACY_MODELS:
        status_map = {rel: (base / rel).exists() for rel in entry.preserved_paths}
        preserved = all(status_map.values())
        if not preserved:
            report["all_preserved"] = False
        report["models"][entry.model_id] = {
            "display_name": entry.display_name,
            "status": entry.status,
            "formal_authority": entry.formal_authority,
            "vote_weight": entry.vote_weight,
            "preserved": preserved,
            "files": status_map,
        }
    return report


def build_legacy_comparison_record(
    *,
    legacy_model_id: str,
    symbol: str,
    as_of: str | None,
    legacy_signal: Any,
    sqm_decision: dict[str, Any],
    notes: str = "",
) -> dict[str, Any]:
    """Create a read-only side-by-side comparison record between a retired legacy model and SQM."""
    known = {m.model_id: m for m in LEGACY_MODELS}
    if legacy_model_id not in known:
        raise ValueError(f"unknown legacy_model_id: {legacy_model_id!r}")
    meta = known[legacy_model_id]
    return {
        "role": "legacy_comparison",
        "formal_authority": False,
        "vote_weight": 0.0,
        "legacy_model_id": meta.model_id,
        "legacy_status": meta.status,
        "symbol": symbol,
        "as_of": as_of,
        "legacy_signal": legacy_signal,
        "sqm_formal_score": sqm_decision.get("选股分"),
        "sqm_formal_call": sqm_decision.get("统一结论"),
        "sqm_formal_position": sqm_decision.get("统一仓位"),
        "notes": notes or meta.notes,
    }
