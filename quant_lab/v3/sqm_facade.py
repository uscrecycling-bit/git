"""SQRC V3.0 Single Formal Scoring Entry: SQM Facade (`quant_lab.unified_model`).

Contract (PR #164 & PR #165 §4.3):
- SQM (`quant_lab.unified_model`) is the ONLY authoritative formal scoring entry
  (gate -> validated scoring -> exit/position discipline).
- Reads frozen weights (`data/simons/weights.json`) via `scoring.load_weights()`;
  NEVER modifies production weights, NEVER initiates trading, and NEVER lets
  unvalidated 10-domain `observation` scores enter formal scoring.
- Provides `to_sixa_compat_view(sqm_result)` to preserve backward-compatible
  field semantics for existing `docs/sixa.json` consumers.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from quant_lab.unified_model import (
    apply_discipline,
    market_gate,
    panic_subsiding,
    score_candidates,
    vol_factor,
)
from quant_lab.unified_model.scoring import DEFAULT_WEIGHTS, load_weights

from .contracts import AnalysisResult, SQMResult, SnapshotBundle
from .domains import run_all_domains

ROOT = Path(__file__).resolve().parents[2]


def _weights_version(weights: dict[str, float]) -> str:
    encoded = json.dumps(weights, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return "sqm_weights:" + hashlib.sha256(encoded).hexdigest()[:16]


class SQMFacade:
    """Sole authoritative formal scoring facade delegating strictly to `quant_lab.unified_model`."""

    MODEL_ID = "SQM"
    MODEL_VERSION = "sqm.v1_frozen_champion_via_v3_facade"

    def __init__(
        self,
        *,
        root: Path | str = ROOT,
        weights_path: Path | None = None,
        policy_path: Path | None = None,
    ):
        self.root = Path(root)
        self.weights_path = weights_path or (self.root / "data" / "simons" / "weights.json")
        self.policy_path = policy_path or (self.root / "data" / "simons" / "auto_upgrade.json")

    def frozen_weights(self) -> dict[str, float]:
        """Read-only view of frozen production SQM weights (never mutates file)."""
        try:
            return load_weights(path=self.weights_path, policy_path=self.policy_path)
        except (ValueError, OSError):
            return dict(DEFAULT_WEIGHTS)

    def evaluate(
        self,
        bundles: SnapshotBundle | list[SnapshotBundle],
        *,
        value_picks: set[str] | None = None,
        board_overrides: pd.DataFrame | None = None,
        oneil: dict[str, Any] | None = None,
        run_domains: bool = True,
        legacy_comparisons: list[dict[str, Any]] | None = None,
    ) -> SQMResult:
        """Evaluate one or more SnapshotBundles through the single frozen SQM pipeline.

        - Gate: reuses `quant_lab.unified_model.gate` (`panic_subsiding`, `vol_factor`, `market_gate`).
        - Scoring: reuses `quant_lab.unified_model.scoring.score_candidates` with frozen weights ONLY.
        - Discipline: reuses `quant_lab.unified_model.discipline.apply_discipline`.
        - Observations: optional 10-domain `AnalysisResult` diagnostics strictly isolated (`vote_weight=0.0`).
        """
        bundle_list = [bundles] if isinstance(bundles, SnapshotBundle) else list(bundles)
        if not bundle_list:
            raise ValueError("SQMFacade.evaluate requires at least one SnapshotBundle")

        weights = self.frozen_weights()
        weights_ver = _weights_version(weights)

        # 1) Market Gate (from first bundle's shared market_context snapshot)
        mkt_bundle = bundle_list[0]
        mkt_snap = mkt_bundle.get("market_context")
        mkt_raw = (mkt_bundle.raw_frames.get("market_context") or {}) if mkt_bundle.raw_frames else {}
        as_of_candidates = [s.as_of for b in bundle_list for s in b.snapshots.values() if s.as_of]
        as_of = max(as_of_candidates) if as_of_candidates else None

        panic = panic_subsiding(mkt_raw.get("vol_family"), asof=mkt_snap.as_of if mkt_snap else as_of)
        vol = vol_factor(mkt_raw.get("spy_forecast"), asof=mkt_snap.as_of if mkt_snap else as_of)
        above200 = mkt_snap.payload.get("above_200d") if mkt_snap else None
        flush = bool(mkt_snap.payload.get("breadth_flush", False)) if mkt_snap else False
        gate = market_gate(above200, flush, panic, vol, oneil=oneil)
        gate_with_meta = {
            **gate,
            "data_quality_status": mkt_snap.quality.status if mkt_snap else "missing",
            "as_of": mkt_snap.as_of if mkt_snap else None,
            "missing_fields": list(mkt_snap.quality.missing_fields) if mkt_snap else ["vol_family", "spy_oos", "w3data"],
        }

        # 2) Validated value picks (either explicitly supplied or derived from W3Data snapshot)
        if value_picks is None:
            w3 = mkt_raw.get("w3data") if isinstance(mkt_raw, dict) else None
            val20 = (w3.get("价值前20") if isinstance(w3, dict) else None) or {}
            picks = {str(sym).upper() for sym in (val20.get("名单") or [])}
        else:
            picks = {str(sym).upper() for sym in value_picks}

        # 3) Build board DataFrame matching `unified_calls` contract
        if board_overrides is not None:
            board_df = board_overrides.copy()
            if "代码" not in board_df.columns:
                raise ValueError("board_overrides must include '代码' column")
        else:
            rows = []
            for b in bundle_list:
                rows.append({"代码": b.symbol, "顶部结论": "", "止损%": -0.08})
            board_df = pd.DataFrame(rows)

        indexed_board = board_df.set_index("代码")
        scores = score_candidates(
            indexed_board.index,
            picks,
            weights=weights,
            policy_path=self.policy_path,
        )
        decisions_df = apply_discipline(indexed_board, scores, gate)

        official_decisions = [
            {
                "代码": str(row["代码"]),
                "选股分": float(row["选股分"]),
                "统一结论": str(row["统一结论"]),
                "统一仓位": float(row["统一仓位"]),
            }
            for _, row in decisions_df.iterrows()
        ]
        factor_contributions = {
            str(sym): {"价值因子": round(float(scores.loc[sym]) / 100.0 * float(weights.get("价值因子", 0.0)), 6)}
            for sym in indexed_board.index
        }

        # 4) Isolated 10-domain observations (strictly vote_weight=0.0, NEVER mixed into official scores)
        observations: dict[str, dict[str, Any]] = {}
        if run_domains:
            for b in bundle_list:
                domain_results: dict[str, AnalysisResult] = run_all_domains(b)
                for res in domain_results.values():
                    if res.vote_weight != 0.0:
                        raise RuntimeError(f"observation domain {res.domain} attempted non-zero vote_weight")
                observations[b.symbol] = {
                    domain_id: res.to_dict() for domain_id, res in domain_results.items()
                }

        all_snapshot_ids = tuple(sorted({sid for b in bundle_list for sid in b.snapshot_ids}))
        provenance = {
            "model_authority": "sole_official_sqm_facade",
            "weights_frozen": True,
            "weights_path": str(self.weights_path),
            "as_of": as_of,
            "datasets": {b.symbol: b.provenance_summary() for b in bundle_list},
            "cross_domain_as_of_delta_days": {b.symbol: b.as_of_delta_days for b in bundle_list},
        }
        return SQMResult(
            model_id=self.MODEL_ID,
            model_version=self.MODEL_VERSION,
            weights_version=weights_ver,
            frozen_weights=weights,
            as_of=as_of,
            snapshot_ids=all_snapshot_ids,
            gate=gate_with_meta,
            official_decisions=official_decisions,
            factor_contributions=factor_contributions,
            observations=observations,
            legacy_comparisons=list(legacy_comparisons or []),
            provenance=provenance,
        )


def to_sixa_compat_view(sqm_result: SQMResult) -> dict[str, Any]:
    """Map `SQMResult` to backward-compatible `docs/sixa.json` consumer semantics.

    Explicitly preserves `schema_version` as `sixa.compat.v2_from_v3` rather than faking
    a 2.0 payload as 3.0, while keeping `market`, `instruments`, and `formal_model_registry`.
    """
    decision_map = {item["代码"]: item for item in sqm_result.official_decisions}
    instruments: dict[str, Any] = {}
    for symbol, decision in decision_map.items():
        obs = sqm_result.observations.get(symbol, {})
        instruments[symbol] = {
            "as_of": sqm_result.as_of,
            "source": "quant_lab.v3.sqm_facade",
            "status": "formal_sqm_compat",
            "model_version": sqm_result.model_version,
            "weights_version": sqm_result.weights_version,
            "formal_score": decision["选股分"],
            "formal_call": decision["统一结论"],
            "formal_position": decision["统一仓位"],
            "observation_domains": {
                dom: {
                    "direction": d.get("direction"),
                    "score": d.get("score"),
                    "status": d.get("status"),
                    "vote_weight": d.get("vote_weight", 0.0),
                    "data_quality_status": d.get("data_quality_status"),
                    "as_of": d.get("signal_time"),
                }
                for dom, d in obs.items()
            },
        }
    return {
        "schema_version": "sixa.compat.v2_from_v3",
        "generated_at": sqm_result.generated_at,
        "last_allowed_close": sqm_result.as_of,
        "formal_model_registry": {
            name: {"weight": weight, "authority": "SQM_FROZEN", "weights_version": sqm_result.weights_version}
            for name, weight in sqm_result.frozen_weights.items()
        },
        "market": {
            "as_of": sqm_result.gate.get("as_of") or sqm_result.as_of,
            "source": "quant_lab.unified_model.gate",
            "status": sqm_result.gate.get("data_quality_status", "unknown"),
            "gate_state": sqm_result.gate.get("状态"),
            "position_cap": sqm_result.gate.get("仓位上限"),
            "reasons": sqm_result.gate.get("理由", []),
        },
        "instruments": instruments,
    }
