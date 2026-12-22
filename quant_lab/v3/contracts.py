"""SQRC V3.0 Unified Core Contracts: DataSnapshot, AnalysisResult, SQMResult, and 10 Domains.

Aligned with merged PR #164 (`SQRC总体升级框架-V3.0-提案.md`) and PR #165
(`SQRC-V3.0-现状审计与统一接口方案-2026-12-22.md`):
- Immutable `DataSnapshot` (`sqrc.data_snapshot.v1`) with strict separation between
  market content hash (`content_hash` / `snapshot_id`) and delivery timestamps
  (`generated_at` / `checked_at`).
- Uniform, auditable `AnalysisResult` (`sqrc.analysis_result.v1`) across all 10
  professional analysis domains; unvalidated signals are hard-locked to
  `status="observation"` and `vote_weight=0.0`, and uncalibrated scores must never
  populate `probability`.
- Single authoritative scoring output `SQMResult` (`sqrc.sqm_result.v1`) delegating
  exclusively to frozen SQM (`quant_lab.unified_model`).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
import hashlib
import json
import math
from typing import Any

DATA_SNAPSHOT_SCHEMA = "sqrc.data_snapshot.v1"
ANALYSIS_RESULT_SCHEMA = "sqrc.analysis_result.v1"
SQM_RESULT_SCHEMA = "sqrc.sqm_result.v1"

VALID_QUALITY_STATUSES = frozenset({
    "ok",
    "partial",
    "stale",
    "missing",
    "unavailable",
    "invalid",
    "provisional",
})

VALID_ANALYSIS_STATUSES = frozenset({
    "observation",
    "formal",
    "unavailable",
    "degraded",
})

VALID_DIRECTIONS = frozenset({
    "bullish",
    "bearish",
    "neutral",
    "unavailable",
})

VALID_CONFIRMATION_STATUSES = frozenset({
    "confirmed",
    "provisional",
    "unavailable",
})

# Ten professional analysis domains for SQRC V3.0 (ordered canonically)
TEN_DOMAINS: tuple[tuple[str, str], ...] = (
    ("market_regime", "市场环境"),
    ("trend", "趋势识别"),
    ("bottom", "底部识别"),
    ("top", "顶部识别"),
    ("breakout_growth", "突破成长"),
    ("capital_flow", "主力资金"),
    ("options", "期权分析"),
    ("sentiment", "市场情绪"),
    ("valuation", "智能估值"),
    ("risk_control", "风险控制"),
)

DOMAIN_ID_TO_ZH: dict[str, str] = dict(TEN_DOMAINS)
DOMAIN_IDS: tuple[str, ...] = tuple(domain_id for domain_id, _ in TEN_DOMAINS)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _canonical_json(obj: Any) -> str:
    def _clean(val: Any) -> Any:
        if isinstance(val, float):
            if not math.isfinite(val):
                return None
            return round(val, 8)
        if isinstance(val, dict):
            return {str(k): _clean(v) for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))}
        if isinstance(val, (list, tuple)):
            return [_clean(v) for v in val]
        if isinstance(val, (date, datetime)):
            return val.isoformat()
        return val

    return json.dumps(_clean(obj), sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def compute_content_hash(payload: dict[str, Any]) -> str:
    """Deterministic SHA-256 over immutable market content only.

    Explicitly excludes delivery/check timestamps (`generated_at`, `checked_at`, `received_at`)
    so two agents reading the same market snapshot obtain the exact same `content_hash` / `snapshot_id`.
    """
    excluded = {"generated_at", "checked_at", "received_at", "transport_lag_seconds"}
    stripped = {k: v for k, v in payload.items() if k not in excluded}
    return hashlib.sha256(_canonical_json(stripped).encode("utf-8")).hexdigest()


def compute_parameters_hash(params: dict[str, Any] | None) -> str:
    return hashlib.sha256(_canonical_json(params or {}).encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class DataQuality:
    status: str
    coverage: float
    missing_fields: tuple[str, ...] = ()
    reason: str = ""
    checked_at: str = field(default_factory=utc_now_iso)
    is_realtime: bool = False

    def __post_init__(self) -> None:
        if self.status not in VALID_QUALITY_STATUSES:
            raise ValueError(f"invalid quality.status: {self.status!r}")
        if not (0.0 <= float(self.coverage) <= 1.0):
            raise ValueError(f"quality.coverage must be in [0, 1], got {self.coverage!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "coverage": round(float(self.coverage), 4),
            "missing_fields": list(self.missing_fields),
            "reason": self.reason,
            "checked_at": self.checked_at,
            "is_realtime": bool(self.is_realtime),
        }


@dataclass(frozen=True)
class DataSnapshot:
    """Unified, immutable data interface (`sqrc.data_snapshot.v1`) over existing SQRC data center."""

    instrument_id: str
    symbol: str
    asset_class: str
    dataset: str
    frequency: str
    session: str
    timezone: str
    calendar_version: str
    as_of: str | None
    event_time: str | None
    available_at: str | None
    generated_at: str
    source: str
    provider: str
    feed: str
    license_scope: str
    adjustment: str
    units: str
    corporate_action_version: str
    manifest_version: str
    quality: DataQuality
    payload: dict[str, Any] = field(default_factory=dict)
    content_hash: str = ""
    snapshot_id: str = ""
    schema_version: str = DATA_SNAPSHOT_SCHEMA

    def __post_init__(self) -> None:
        if not self.source:
            raise ValueError("DataSnapshot.source must be non-empty")
        if not self.dataset:
            raise ValueError("DataSnapshot.dataset must be non-empty")
        if not self.content_hash:
            canonical = {
                "instrument_id": self.instrument_id,
                "symbol": self.symbol,
                "dataset": self.dataset,
                "frequency": self.frequency,
                "session": self.session,
                "as_of": self.as_of,
                "event_time": self.event_time,
                "available_at": self.available_at,
                "source": self.source,
                "provider": self.provider,
                "feed": self.feed,
                "adjustment": self.adjustment,
                "units": self.units,
                "quality_status": self.quality.status,
                "coverage": round(float(self.quality.coverage), 4),
                "missing_fields": list(self.quality.missing_fields),
                "payload": self.payload,
            }
            digest = compute_content_hash(canonical)
            object.__setattr__(self, "content_hash", digest)
        if not self.snapshot_id:
            snap_id = f"snap:{self.dataset}:{self.symbol}:{self.as_of or 'none'}:{self.content_hash[:16]}"
            object.__setattr__(self, "snapshot_id", snap_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "snapshot_id": self.snapshot_id,
            "content_hash": self.content_hash,
            "manifest_version": self.manifest_version,
            "instrument_id": self.instrument_id,
            "symbol": self.symbol,
            "asset_class": self.asset_class,
            "dataset": self.dataset,
            "frequency": self.frequency,
            "session": self.session,
            "timezone": self.timezone,
            "calendar_version": self.calendar_version,
            "as_of": self.as_of,
            "event_time": self.event_time,
            "available_at": self.available_at,
            "generated_at": self.generated_at,
            "source": self.source,
            "provider": self.provider,
            "feed": self.feed,
            "license_scope": self.license_scope,
            "adjustment": self.adjustment,
            "units": self.units,
            "corporate_action_version": self.corporate_action_version,
            "quality": self.quality.to_dict(),
            "payload": self.payload,
        }


@dataclass(frozen=True)
class SnapshotBundle:
    """Multi-dataset immutable bundle for an instrument with explicit cross-domain as_of spread."""

    instrument_id: str
    symbol: str
    snapshots: dict[str, DataSnapshot]
    stale_policy: str = "allow_mixed_as_of_with_explicit_delta"
    generated_at: str = field(default_factory=utc_now_iso)
    raw_frames: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @property
    def snapshot_ids(self) -> tuple[str, ...]:
        return tuple(self.snapshots[k].snapshot_id for k in sorted(self.snapshots))

    @property
    def as_of_dates(self) -> list[str]:
        dates = []
        for snap in self.snapshots.values():
            if snap.as_of and len(snap.as_of) >= 10:
                dates.append(snap.as_of[:10])
        return sorted(set(dates))

    @property
    def as_of_min(self) -> str | None:
        d = self.as_of_dates
        return d[0] if d else None

    @property
    def as_of_max(self) -> str | None:
        d = self.as_of_dates
        return d[-1] if d else None

    @property
    def as_of_delta_days(self) -> int | None:
        d = self.as_of_dates
        if len(d) < 2:
            return 0 if len(d) == 1 else None
        try:
            return (date.fromisoformat(d[-1]) - date.fromisoformat(d[0])).days
        except ValueError:
            return None

    def get(self, dataset: str) -> DataSnapshot | None:
        return self.snapshots.get(dataset)

    def provenance_summary(self) -> dict[str, dict[str, Any]]:
        return {
            name: {
                "snapshot_id": snap.snapshot_id,
                "source": snap.source,
                "as_of": snap.as_of,
                "coverage": round(float(snap.quality.coverage), 4),
                "quality_status": snap.quality.status,
                "is_realtime": snap.quality.is_realtime,
            }
            for name, snap in sorted(self.snapshots.items())
        }


@dataclass(frozen=True)
class EvidenceItem:
    name: str
    value: Any
    unit: str
    snapshot_id: str
    source: str
    as_of: str | None
    algorithm_version: str
    confirmation_status: str = "provisional"
    note: str = ""

    def __post_init__(self) -> None:
        if self.confirmation_status not in VALID_CONFIRMATION_STATUSES:
            raise ValueError(f"invalid confirmation_status: {self.confirmation_status!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AnalysisResult:
    """Unified, auditable output contract (`sqrc.analysis_result.v1`) for each of the 10 domains."""

    domain: str
    instrument_id: str
    symbol: str
    signal_time: str | None
    snapshot_ids: tuple[str, ...]
    algorithm_id: str
    algorithm_version: str
    parameters_hash: str
    status: str
    direction: str
    score: float | None
    probability: float | None
    confidence: float | None
    evidence: tuple[EvidenceItem, ...]
    valid_until: str | None
    invalidation: str
    coverage: float
    missing_fields: tuple[str, ...]
    data_quality_status: str
    provenance: dict[str, Any]
    signal_style: str = "diagnostic"
    vote_weight: float = 0.0
    probability_calibrated: bool = False
    domain_zh: str = ""
    generated_at: str = field(default_factory=utc_now_iso)
    schema_version: str = ANALYSIS_RESULT_SCHEMA

    def __post_init__(self) -> None:
        if self.domain not in DOMAIN_ID_TO_ZH:
            raise ValueError(f"unknown V3 analysis domain: {self.domain!r}")
        if not self.domain_zh:
            object.__setattr__(self, "domain_zh", DOMAIN_ID_TO_ZH[self.domain])
        if self.status not in VALID_ANALYSIS_STATUSES:
            raise ValueError(f"invalid analysis status: {self.status!r}")
        if self.direction not in VALID_DIRECTIONS:
            raise ValueError(f"invalid direction: {self.direction!r}")
        if self.data_quality_status not in VALID_QUALITY_STATUSES:
            raise ValueError(f"invalid data_quality_status: {self.data_quality_status!r}")
        if not (0.0 <= float(self.coverage) <= 1.0):
            raise ValueError(f"coverage must be in [0, 1], got {self.coverage!r}")
        # Hard contract from PR #164 / #165: unvalidated/observation signals must stay 0 weight
        if self.status != "formal" and float(self.vote_weight) != 0.0:
            raise ValueError("non-formal AnalysisResult must have vote_weight=0.0")
        # Hard contract: uncalibrated scores may NEVER be placed in `probability`
        if self.probability is not None and not self.probability_calibrated:
            raise ValueError("uncalibrated probability is forbidden; set probability=None or provide calibrated probability")
        if self.probability is not None and not (0.0 <= float(self.probability) <= 1.0):
            raise ValueError("calibrated probability must lie in [0, 1]")
        if self.confidence is not None and not (0.0 <= float(self.confidence) <= 1.0):
            raise ValueError("confidence must lie in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "domain": self.domain,
            "domain_zh": self.domain_zh,
            "instrument_id": self.instrument_id,
            "symbol": self.symbol,
            "signal_time": self.signal_time,
            "snapshot_ids": list(self.snapshot_ids),
            "algorithm_id": self.algorithm_id,
            "algorithm_version": self.algorithm_version,
            "parameters_hash": self.parameters_hash,
            "status": self.status,
            "vote_weight": float(self.vote_weight),
            "signal_style": self.signal_style,
            "direction": self.direction,
            "score": self.score,
            "probability": self.probability,
            "probability_calibrated": self.probability_calibrated,
            "confidence": self.confidence,
            "evidence": [item.to_dict() for item in self.evidence],
            "valid_until": self.valid_until,
            "invalidation": self.invalidation,
            "coverage": round(float(self.coverage), 4),
            "missing_fields": list(self.missing_fields),
            "data_quality_status": self.data_quality_status,
            "provenance": self.provenance,
            "generated_at": self.generated_at,
        }


@dataclass(frozen=True)
class SQMResult:
    """Single authoritative SQM formal evaluation output (`sqrc.sqm_result.v1`)."""

    model_id: str
    model_version: str
    weights_version: str
    frozen_weights: dict[str, float]
    as_of: str | None
    snapshot_ids: tuple[str, ...]
    gate: dict[str, Any]
    official_decisions: list[dict[str, Any]]
    factor_contributions: dict[str, dict[str, float]]
    observations: dict[str, dict[str, Any]]
    legacy_comparisons: list[dict[str, Any]]
    provenance: dict[str, Any]
    generated_at: str = field(default_factory=utc_now_iso)
    schema_version: str = SQM_RESULT_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "weights_version": self.weights_version,
            "frozen_weights": dict(self.frozen_weights),
            "as_of": self.as_of,
            "snapshot_ids": list(self.snapshot_ids),
            "gate": self.gate,
            "official_decisions": self.official_decisions,
            "factor_contributions": self.factor_contributions,
            "observations": self.observations,
            "legacy_comparisons": self.legacy_comparisons,
            "provenance": self.provenance,
            "generated_at": self.generated_at,
        }


def audit_provenance_completeness(obj: DataSnapshot | AnalysisResult | SQMResult) -> tuple[bool, list[str]]:
    """Verify Requirement 6: every data/analysis/SQM artifact declares source, time, coverage, and quality."""
    issues: list[str] = []
    if isinstance(obj, DataSnapshot):
        if not obj.source:
            issues.append("missing_source")
        if not obj.generated_at:
            issues.append("missing_generated_at")
        if obj.quality.status not in VALID_QUALITY_STATUSES:
            issues.append("invalid_quality_status")
        if not (0.0 <= float(obj.quality.coverage) <= 1.0):
            issues.append("invalid_coverage")
        if obj.quality.status in {"ok", "stale", "partial"} and not obj.as_of:
            issues.append("missing_as_of_for_populated_snapshot")
        return not issues, issues

    if isinstance(obj, AnalysisResult):
        if not obj.snapshot_ids:
            issues.append("missing_snapshot_ids")
        if obj.data_quality_status not in VALID_QUALITY_STATUSES:
            issues.append("invalid_data_quality_status")
        if not (0.0 <= float(obj.coverage) <= 1.0):
            issues.append("invalid_coverage")
        prov = obj.provenance if isinstance(obj.provenance, dict) else {}
        if not prov.get("sources"):
            issues.append("missing_provenance_sources")
        if "as_of" not in prov:
            issues.append("missing_provenance_as_of")
        if "coverage" not in prov:
            issues.append("missing_provenance_coverage")
        if "quality_status" not in prov:
            issues.append("missing_provenance_quality_status")
        return not issues, issues

    if isinstance(obj, SQMResult):
        if not obj.weights_version or not obj.frozen_weights:
            issues.append("missing_frozen_weights")
        prov = obj.provenance if isinstance(obj.provenance, dict) else {}
        if "datasets" not in prov:
            issues.append("missing_dataset_provenance")
        return not issues, issues

    return False, ["unsupported_object_type"]
