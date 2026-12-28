"""Typed records for OCIM V3 pairing, quotes, and sidecar rows."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Print:
    print_id: str
    underlying: str
    symbol: str
    expiry: str
    strike: float
    right: str
    size: int
    price: float
    ts_ns: int
    multiplier: float = 100.0
    settlement: str = "PM"
    condition: str = ""
    codes: str = ""
    multi: bool = False
    native_combo_id: str | None = None
    native_combo_id_verified: bool = False
    exchange: str | None = None
    bid: float | None = None
    ask: float | None = None
    quote_ts_ns: int | None = None
    iv: float | None = None
    delta: float | None = None
    greeks_asof_ns: int | None = None
    greeks_source: str | None = None
    spot: float | None = None
    native_side: str | None = None
    native_side_verified: bool = False
    native_complex_bid: float | None = None
    native_complex_ask: float | None = None
    native_complex_quote_ts_ns: int | None = None
    stock_leg: bool = False
    prev_price: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def notional(self) -> float:
        shares = 1.0 if self.stock_leg or self.right == "S" else self.multiplier
        return abs(self.price * self.size * shares)


@dataclass
class Quote:
    bid: float | None
    ask: float | None
    quote_ts_ns: int | None
    source: str = "leg"


@dataclass
class GatedQuote:
    ok: bool
    bid: float | None
    ask: float | None
    quote_ts_ns: int | None
    quote_age_ms: float | None
    reason: str
    source: str = "leg"


@dataclass
class Allocation:
    print_id: str
    quantity: int


@dataclass
class Candidate:
    candidate_id: str
    print_ids: tuple[str, ...]
    allocations: tuple[Allocation, ...]
    ratios: tuple[int, ...]
    reason: str
    native: bool = False


@dataclass
class PairGroup:
    group_id: str
    prints: list[Print]
    allocations: list[Allocation]
    kind: str  # COMBO / STANDALONE / COMBO_LEG / UNKNOWN
    reason: str
    candidates: list[Candidate] = field(default_factory=list)
    residual: dict[str, int] = field(default_factory=dict)


@dataclass
class StructureMatch:
    structure_type: str
    signed_ratios: tuple[int, ...]
    volatility_label: str
    financing_candidate: bool = False
    stock_tied: bool = False
    complete: bool = True
    notes: str = ""
    confidence: float = 0.0


@dataclass
class NetQuote:
    p: float
    b: float
    a: float
    lam: float | None
    source: str
    reason: str
    quote_age_ms: float | None = None


@dataclass
class Envelope:
    net_delta: float | None
    delta_lower: float | None
    delta_upper: float | None
    gross_abs: float | None
    known_ratio: float | None
    reason: str


@dataclass
class Classification:
    classifier_version: str
    group_id: str
    structure_type: str
    direction_label: str
    direction_source: str
    evidence_grade: str
    direction_confidence: float
    structure_confidence: float
    volatility_label: str
    greeks_source: str
    quote_age_ms: float | None
    net_delta: float | None
    delta_lower: float | None
    delta_upper: float | None
    known_ratio: float | None
    gross_premium: float
    net_debit_credit: float | None
    dollar_delta: float | None
    classified_at: str
    available_at: str
    reason_code: str
    print_ids: tuple[str, ...]
    allocated_quantities: tuple[int, ...]
    financing_candidate: bool = False
    lambda_value: float | None = None
    quote_source: str = ""
    notes: str = ""

    def as_sidecar(self) -> dict[str, Any]:
        return {
            "classifier_version": self.classifier_version,
            "group_id": self.group_id,
            "structure_type": self.structure_type,
            "direction_label": self.direction_label,
            "direction_source": self.direction_source,
            "evidence_grade": self.evidence_grade,
            "direction_confidence": self.direction_confidence,
            "structure_confidence": self.structure_confidence,
            "volatility_label": self.volatility_label,
            "greeks_source": self.greeks_source,
            "quote_age_ms": self.quote_age_ms,
            "net_delta": self.net_delta,
            "delta_lower": self.delta_lower,
            "delta_upper": self.delta_upper,
            "known_ratio": self.known_ratio,
            "gross_premium": self.gross_premium,
            "net_debit_credit": self.net_debit_credit,
            "dollar_delta": self.dollar_delta,
            "classified_at": self.classified_at,
            "available_at": self.available_at,
            "reason_code": self.reason_code,
            "print_ids": "|".join(self.print_ids),
            "allocated_quantities": "|".join(str(q) for q in self.allocated_quantities),
            "financing_candidate": self.financing_candidate,
            "lambda_value": self.lambda_value,
            "quote_source": self.quote_source,
            "notes": self.notes,
        }
