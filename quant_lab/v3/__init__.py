"""SQRC V3.0 自主进化量化研究系统 — 统一核心架构入口（只读适配与单一 SQM 门面）。

依据已合并的 PR #164、#165 实施：
- 统一不可变数据接口：`DataSnapshot` / `SnapshotBundle` / `DataCenterAdapter`（复用现有数据中心，不重复建库）
- 统一分析接口：`AnalysisResult` + 十大专业分析域（`TEN_DOMAINS`, `DOMAIN_RUNNERS`, `run_all_domains`）
- 唯一正式综合评分入口：`SQMFacade` / `SQMResult`（严格委托现有 `quant_lab.unified_model`，冻结正式权重）
- 大师算法整合与旧综合模型退役对照：`MASTER_ALGORITHMS` / `LEGACY_MODELS` / `verify_legacy_preservation`
- AQMRE + SEE 研究验证与新旧对照：`compare_champion_vs_challenger` / `ResearchComparisonReport` / `SEEFeedbackEntry`
- 全量来源/时间/覆盖率/质量门禁：`audit_provenance_completeness`
"""
from .contracts import (
    ANALYSIS_RESULT_SCHEMA,
    DATA_SNAPSHOT_SCHEMA,
    DOMAIN_IDS,
    DOMAIN_ID_TO_ZH,
    SQM_RESULT_SCHEMA,
    TEN_DOMAINS,
    AnalysisResult,
    DataQuality,
    DataSnapshot,
    EvidenceItem,
    SQMResult,
    SnapshotBundle,
    audit_provenance_completeness,
    compute_content_hash,
    compute_parameters_hash,
)
from .data_center import DataCenterAdapter
from .domains import (
    DOMAIN_RUNNERS,
    run_all_domains,
    run_bottom,
    run_breakout_growth,
    run_capital_flow,
    run_market_regime,
    run_options,
    run_risk_control,
    run_sentiment,
    run_top,
    run_trend,
    run_valuation,
)
from .masters_legacy import (
    LEGACY_MODELS,
    MASTER_ALGORITHMS,
    LegacyModelEntry,
    MasterAlgorithmEntry,
    build_legacy_comparison_record,
    list_masters_by_domain,
    verify_legacy_preservation,
)
from .research_bridge import (
    ModelPerformanceSummary,
    ResearchComparisonReport,
    SEEFeedbackEntry,
    compare_champion_vs_challenger,
    summarize_return_series,
)
from .sqm_facade import SQMFacade, to_sixa_compat_view

__all__ = [
    "DATA_SNAPSHOT_SCHEMA",
    "ANALYSIS_RESULT_SCHEMA",
    "SQM_RESULT_SCHEMA",
    "TEN_DOMAINS",
    "DOMAIN_IDS",
    "DOMAIN_ID_TO_ZH",
    "DataQuality",
    "DataSnapshot",
    "SnapshotBundle",
    "EvidenceItem",
    "AnalysisResult",
    "SQMResult",
    "compute_content_hash",
    "compute_parameters_hash",
    "audit_provenance_completeness",
    "DataCenterAdapter",
    "DOMAIN_RUNNERS",
    "run_all_domains",
    "run_market_regime",
    "run_trend",
    "run_bottom",
    "run_top",
    "run_breakout_growth",
    "run_capital_flow",
    "run_options",
    "run_sentiment",
    "run_valuation",
    "run_risk_control",
    "SQMFacade",
    "to_sixa_compat_view",
    "MasterAlgorithmEntry",
    "LegacyModelEntry",
    "MASTER_ALGORITHMS",
    "LEGACY_MODELS",
    "list_masters_by_domain",
    "verify_legacy_preservation",
    "build_legacy_comparison_record",
    "ModelPerformanceSummary",
    "SEEFeedbackEntry",
    "ResearchComparisonReport",
    "summarize_return_series",
    "compare_champion_vs_challenger",
]
