"""SQRC-OIE O02 shadow: CP-SAT set-partition pairing of recorded option prints.

Observation only. PRODUCTION_WEIGHT stays 0.0. Does not change live_window
`/data`, OCIM V3 pairing, recorder outputs, alerts, or archives.

Off unless `--enable` or `SQRC_ORTOOLS_SHADOW=1`. Writes compact rows to
`data/live_window/shadow_combo/<day>.jsonl`.

Formulation (per same-underlying time cluster):
  maximize  sum_c score(c) * x_c
  s.t.      for every print i:  sum_{c ni i} x_c  <= 1
            x_c in {0, 1}
Unselected prints stay single-leg. Equal-score alternate optima, solver
timeout, and unresolvable sides stay `?` — no guessing.

ortools is optional. Missing import leaves this module inert.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from math import gcd
from pathlib import Path
from typing import Any, Iterable

from quant_lab.ocim_v3.constants import (
    PAIR_WINDOW_MS,
    PRODUCTION_WEIGHT,
    QUOTE_AGE_MS,
)
from quant_lab.ocim_v3.live import row_to_print as live_row_to_print
from quant_lab.ocim_v3.pairing import is_multileg_print, pair_prints
from quant_lab.ocim_v3.quotes import gate_quote
from quant_lab.ocim_v3.recording import (
    default_ocim01_dir,
    load_jsonl,
    parse_condition_flags,
    parse_contract,
    sidecar_path as ocim01_sidecar_path,
)
from quant_lab.ocim_v3.templates import match_structure, reduced_ratios
from quant_lab.ocim_v3.types import Print

assert PRODUCTION_WEIGHT == 0.0

ROOT = Path(__file__).resolve().parents[1]
SHADOW_SCHEMA = "sqrc-ortools-shadow-combo-v1"
ENABLE_ENV = "SQRC_ORTOOLS_SHADOW"
DEFAULT_WINDOW_MS = 1000
DEFAULT_SOLVER_MS = 200
DEFAULT_MAX_CLUSTER = 12
LISTED_RATIOS = frozenset({
    (1, 1), (1, 2), (2, 1), (1, 3), (3, 1), (2, 3), (3, 2),
    (1, 1, 1), (1, 2, 1), (1, 3, 1),
    (1, 1, 1, 1),
})
NAMED_STRUCTURES = frozenset({
    "VERTICAL",
    "RATIO",
    "CALENDAR",
    "DIAGONAL",
    "STRADDLE_OR_SYNTHETIC",
    "STRANGLE_OR_RISK_REVERSAL",
    "RISK_REVERSAL",
    "BUTTERFLY",
    "BROKEN_WING_BUTTERFLY",
    "BOX",
    "IRON_BUTTERFLY",
    "IRON_CONDOR",
    "STRADDLE_CALENDAR",
})
NEUT_STRUCTURES = frozenset({
    "BOX",
    "IRON_BUTTERFLY",
    "IRON_CONDOR",
    "LONG_STRADDLE",
    "SHORT_STRADDLE",
    "STRADDLE",
    "LONG_STRANGLE",
    "SHORT_STRANGLE",
    "STRANGLE",
    "BUTTERFLY",
    "BROKEN_WING_BUTTERFLY",
    "STRADDLE_CALENDAR",
})
STRUCTURE_QUALITY = {
    "BOX": 180,
    "IRON_CONDOR": 170,
    "IRON_BUTTERFLY": 170,
    "BUTTERFLY": 150,
    "BROKEN_WING_BUTTERFLY": 120,
    "STRADDLE_CALENDAR": 140,
    "VERTICAL": 110,
    "STRADDLE_OR_SYNTHETIC": 105,
    "CALENDAR": 95,
    "STRANGLE_OR_RISK_REVERSAL": 90,
    "RISK_REVERSAL": 90,
    "RATIO": 70,
    "DIAGONAL": 65,
}

try:
    from ortools.sat.python import cp_model

    HAS_ORTOOLS = True
    ORTOOLS_IMPORT_ERROR = None
    try:
        import ortools as _ortools

        ORTOOLS_VERSION = getattr(_ortools, "__version__", None)
    except Exception:
        ORTOOLS_VERSION = None
except Exception as exc:  # pragma: no cover - exercised when ortools is absent
    cp_model = None
    HAS_ORTOOLS = False
    ORTOOLS_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
    ORTOOLS_VERSION = None


def ortools_status() -> dict:
    return {
        "has_ortools": HAS_ORTOOLS,
        "version": ORTOOLS_VERSION,
        "error": ORTOOLS_IMPORT_ERROR,
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "production_weight": PRODUCTION_WEIGHT,
    }


def require_ortools() -> None:
    if HAS_ORTOOLS:
        return
    raise RuntimeError(
        "Google OR-Tools is not importable on this interpreter "
        f"({ORTOOLS_IMPORT_ERROR}). Install with `pip install -r requirements-ortools.txt` "
        "(CPython 3.15 on Windows needs the 10.0.0rc1 wheel and `pip --pre`). "
        "Shadow pairing stays off; live 8765 outputs are unchanged."
    )


def shadow_enabled(flag: bool = False) -> bool:
    if flag:
        return True
    return os.environ.get(ENABLE_ENV, "").strip() in {"1", "true", "TRUE", "yes", "YES"}


def default_shadow_dir(root: str | Path | None = None) -> Path:
    env = os.environ.get("LIVE_WINDOW_SHADOW_COMBO_DIR", "").strip()
    if env:
        return Path(env)
    base = Path(root) if root is not None else ROOT
    return base / "data" / "live_window" / "shadow_combo"


def shadow_path(day: str, root: str | Path | None = None) -> Path:
    return default_shadow_dir(root) / f"{str(day)[:10]}.jsonl"


def _finite(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out and out not in (float("inf"), float("-inf")) else None


def _int(value):
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _codes_of(p: Print) -> set[str]:
    raw = p.codes or p.condition or ""
    if "," in raw or " " in raw:
        return {c.strip() for c in raw.replace(" ", ",").split(",") if c.strip()}
    return {c for c in raw if c.strip()}


def is_multileg(p: Print) -> bool:
    if is_multileg_print(p):
        return True
    flags = p.extra.get("condition_flags") if isinstance(p.extra, dict) else None
    if isinstance(flags, dict) and (flags.get("multi_leg") or flags.get("stock_tied")):
        return True
    parsed = parse_condition_flags(p.codes or p.condition)
    return bool(parsed.get("multi_leg") or parsed.get("stock_tied"))


def _compatible(a: Print, b: Print) -> bool:
    if a.underlying != b.underlying:
        return False
    if round(a.multiplier, 6) != round(b.multiplier, 6):
        return False
    if a.settlement != b.settlement:
        return False
    if a.exchange and b.exchange and a.exchange != b.exchange:
        return False
    return True


def ocim_row_to_print(row: dict, idx: int = 0) -> Print | None:
    """Reuse OCIM V3 Print fields from OCIM-01 or live-tape rows."""
    if not isinstance(row, dict):
        return None
    if row.get("is_cancel") or row.get("is_duplicate"):
        return None
    # Live-tape shape used by 8765 / OCIM V3 live adapter.
    if row.get("id") is not None and (row.get("ticker") or row.get("ns") is not None) and row.get("exp"):
        try:
            p = live_row_to_print(row)
        except Exception:
            p = None
        if p is not None:
            p.exchange = row.get("exchange") or p.exchange
            p.native_combo_id = row.get("native_complex_id") or row.get("native_combo_id")
            p.extra = dict(row)
            return p
    symbol = str(row.get("symbol") or "")
    spec = parse_contract(symbol) if symbol else {}
    ns = _int(row.get("execution_ts") if row.get("execution_ts") is not None else row.get("ns"))
    price = _finite(row.get("price"))
    size = _finite(row.get("size"))
    if ns is None or price is None or size is None or size <= 0:
        return None
    right = str(row.get("right") or spec.get("right") or "")
    strike = _finite(row.get("strike") if row.get("strike") is not None else spec.get("strike"))
    expiry = str(row.get("expiry") or row.get("exp") or spec.get("expiry") or "")
    underlying = str(row.get("underlying") or row.get("ticker") or spec.get("root") or "")
    if not underlying or not right or strike is None:
        return None
    codes = row.get("condition") or row.get("codes") or ""
    flags = row.get("condition_flags") if isinstance(row.get("condition_flags"), dict) else parse_condition_flags(codes)
    pid = str(row.get("event_key") or row.get("id") or row.get("print_id") or f"{symbol}|{ns}|{idx}")
    quote_ts = _int(row.get("quote_ts") if row.get("quote_ts") is not None else row.get("quote_ts_ns"))
    return Print(
        print_id=pid,
        underlying=underlying,
        symbol=symbol,
        expiry=expiry,
        strike=float(strike),
        right=right,
        size=int(size),
        price=float(price),
        ts_ns=int(ns),
        multiplier=float(row.get("multiplier") or spec.get("multiplier") or 100.0),
        settlement=str(row.get("settlement") or "PM"),
        condition=str(row.get("how") or codes or ""),
        codes=str(codes or ""),
        multi=bool(row.get("multi") or flags.get("multi_leg")),
        native_combo_id=row.get("native_complex_id") or row.get("native_combo_id"),
        native_combo_id_verified=bool(row.get("native_complex_id_available") and row.get("native_complex_id")),
        exchange=None if row.get("exchange") in (None, "") else str(row.get("exchange")),
        bid=_finite(row.get("bid")),
        ask=_finite(row.get("ask")),
        quote_ts_ns=quote_ts,
        iv=_finite(row.get("iv")),
        delta=_finite(row.get("delta")),
        spot=_finite(row.get("underlying_price") if row.get("underlying_price") is not None else row.get("spot")),
        extra=dict(row),
    )


def prints_from_rows(rows: Iterable[dict]) -> list[Print]:
    out: list[Print] = []
    seen: set[str] = set()
    for i, row in enumerate(rows):
        p = ocim_row_to_print(row, i)
        if p is None or p.print_id in seen:
            continue
        seen.add(p.print_id)
        out.append(p)
    return out


def cluster_prints(prints: list[Print], window_ms: int) -> list[list[Print]]:
    """Same underlying, max_ts-min_ts <= window. No transitive span."""
    window_ns = int(window_ms) * 1_000_000
    by_und: dict[str, list[Print]] = defaultdict(list)
    for p in prints:
        by_und[p.underlying].append(p)
    clusters: list[list[Print]] = []
    for group in by_und.values():
        ordered = sorted(group, key=lambda p: (p.ts_ns, p.print_id))
        current: list[Print] = []
        for p in ordered:
            if not current:
                current = [p]
                continue
            span_ok = (p.ts_ns - current[0].ts_ns) <= window_ns
            compat = all(_compatible(current[0], q) for q in current) and _compatible(current[0], p)
            if span_ok and compat:
                current.append(p)
            else:
                clusters.append(current)
                current = [p]
        if current:
            clusters.append(current)
    return clusters


def _sizes_ok(legs: list[Print]) -> bool:
    sizes = [int(p.size) for p in legs]
    if any(s <= 0 for s in sizes):
        return False
    ratios = reduced_ratios(sizes)
    if any(r <= 0 for r in ratios):
        return False
    if len(set(sizes)) == 1:
        return True
    key = tuple(sorted(ratios))
    if tuple(ratios) in LISTED_RATIOS or key in LISTED_RATIOS:
        return True
    # Butterfly 1:2:1 after ordering by strike is checked by match_structure.
    g = 0
    for s in sizes:
        g = gcd(g, s)
    return g >= 1 and max(ratios) <= 4


def _window_ok(legs: list[Print], window_ms: int) -> bool:
    ts = [p.ts_ns for p in legs]
    return (max(ts) - min(ts)) <= int(window_ms) * 1_000_000


@dataclass
class ComboCandidate:
    cand_id: str
    print_ids: tuple[str, ...]
    structure: str
    score: int
    n_multileg: int
    span_ns: int


def score_candidate(legs: list[Print], structure: str, window_ms: int) -> int:
    n = len(legs)
    n_multi = sum(1 for p in legs if is_multileg(p))
    sizes = [int(p.size) for p in legs]
    span = max(p.ts_ns for p in legs) - min(p.ts_ns for p in legs)
    window_ns = max(int(window_ms) * 1_000_000, 1)
    time_pts = int(50 * max(0.0, 1.0 - (span / window_ns)))
    size_pts = 80 if len(set(sizes)) == 1 else 30
    exch = {p.exchange for p in legs if p.exchange}
    exch_pts = 10 if len(exch) <= 1 else 0
    named_bonus = 500 if n >= 3 and structure in NAMED_STRUCTURES else 0
    quality = STRUCTURE_QUALITY.get(structure, 40)
    # Covering prints dominates; OPRA multi-leg/spread codes are weighted strongly.
    return (
        1000 * n
        + quality
        + 200 * n_multi
        + size_pts
        + time_pts
        + exch_pts
        + named_bonus
    )


def enumerate_candidates(cluster: list[Print], window_ms: int) -> list[ComboCandidate]:
    found: dict[tuple[str, ...], ComboCandidate] = {}
    n = len(cluster)
    for k in (2, 3, 4):
        if n < k:
            continue
        for subset in combinations(cluster, k):
            legs = list(subset)
            if not _window_ok(legs, window_ms):
                continue
            if not all(_compatible(legs[0], p) for p in legs[1:]):
                continue
            if not _sizes_ok(legs):
                continue
            match = match_structure(legs)
            st = match.structure_type
            if st not in NAMED_STRUCTURES:
                continue
            if not match.complete and st not in {
                "STRADDLE_OR_SYNTHETIC",
                "STRANGLE_OR_RISK_REVERSAL",
                "RISK_REVERSAL",
            }:
                continue
            ids = tuple(sorted(p.print_id for p in legs))
            score = score_candidate(legs, st, window_ms)
            prev = found.get(ids)
            if prev is None or score > prev.score:
                found[ids] = ComboCandidate(
                    cand_id="+".join(ids),
                    print_ids=ids,
                    structure=st,
                    score=score,
                    n_multileg=sum(1 for p in legs if is_multileg(p)),
                    span_ns=max(p.ts_ns for p in legs) - min(p.ts_ns for p in legs),
                )
    return list(found.values())


def _solve_partition(
    print_ids: list[str],
    candidates: list[ComboCandidate],
    *,
    timeout_ms: int,
    forbid: list[int] | None = None,
) -> tuple[str, list[int], int]:
    """Return (status, selected candidate indexes, objective)."""
    require_ortools()
    model = cp_model.CpModel()
    xs = [model.NewBoolVar(f"c{i}") for i in range(len(candidates))]
    by_print: dict[str, list[int]] = defaultdict(list)
    for i, cand in enumerate(candidates):
        for pid in cand.print_ids:
            by_print[pid].append(i)
    for pid in print_ids:
        vars_i = [xs[i] for i in by_print.get(pid, [])]
        if vars_i:
            model.Add(sum(vars_i) <= 1)
    if forbid:
        model.Add(sum(xs[i] for i in forbid) <= len(forbid) - 1)
    model.Maximize(sum(candidates[i].score * xs[i] for i in range(len(candidates))))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(int(timeout_ms), 1) / 1000.0
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 1
    status = solver.Solve(model)
    name = solver.StatusName(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return name, [], 0
    chosen = [i for i, x in enumerate(xs) if solver.Value(x) == 1]
    obj = int(solver.ObjectiveValue())
    return name, chosen, obj


def leg_aggressor(p: Print, *, max_age_ms: float = QUOTE_AGE_MS) -> str | None:
    """BUY / SELL from causal quote vs mid. Mid or missing stays None."""
    gated = gate_quote(p.ts_ns, p.bid, p.ask, p.quote_ts_ns, max_age_ms=max_age_ms, trade_price=p.price)
    if not gated.ok or gated.bid is None or gated.ask is None:
        return None
    mid = (float(gated.bid) + float(gated.ask)) / 2.0
    if p.price > mid:
        return "BUY"
    if p.price < mid:
        return "SELL"
    return None


def _badge(direction: str) -> str:
    return direction if direction in {"BULL", "BEAR", "NEUT"} else "?"


def classify_combo_direction(legs: list[Print], structure: str) -> tuple[str, str, str]:
    """David-approved combo direction. Unresolvable stays UNKNOWN / '?'.

    Vertical: BULL/BEAR by which strike is bought (lower bought = BULL).
    Buy Call + Sell Put = BULL; Sell Call + Buy Put = BEAR.
    Box, Iron Butterfly, Iron Condor, Straddle = NEUT.
    """
    sides = {p.print_id: leg_aggressor(p) for p in legs}
    if structure in {"BOX", "IRON_BUTTERFLY", "IRON_CONDOR"}:
        return "NEUT", structure, "STRUCTURE_NEUTRAL"
    if structure in {"BUTTERFLY", "BROKEN_WING_BUTTERFLY", "STRADDLE_CALENDAR"}:
        return "NEUT", structure, "STRUCTURE_NEUTRAL"

    if structure in {"VERTICAL", "RATIO"}:
        if structure == "RATIO":
            return "UNKNOWN", structure, "RATIO_UNRESOLVED"
        if any(sides[p.print_id] is None for p in legs) or len(legs) != 2:
            return "UNKNOWN", structure, "SIDE_UNRESOLVED"
        bought = [p for p in legs if sides[p.print_id] == "BUY"]
        sold = [p for p in legs if sides[p.print_id] == "SELL"]
        if len(bought) != 1 or len(sold) != 1:
            return "UNKNOWN", structure, "SIDE_UNRESOLVED"
        if bought[0].strike < sold[0].strike:
            return "BULL", "VERTICAL", "LOWER_STRIKE_BOUGHT"
        if bought[0].strike > sold[0].strike:
            return "BEAR", "VERTICAL", "HIGHER_STRIKE_BOUGHT"
        return "UNKNOWN", structure, "SIDE_UNRESOLVED"

    if structure in {
        "STRADDLE_OR_SYNTHETIC",
        "STRANGLE_OR_RISK_REVERSAL",
        "RISK_REVERSAL",
        "SYNTHETIC",
    }:
        if len(legs) != 2 or any(sides[p.print_id] is None for p in legs):
            return "UNKNOWN", structure, "SIDE_UNRESOLVED"
        call = next((p for p in legs if p.right == "C"), None)
        put = next((p for p in legs if p.right == "P"), None)
        if call is None or put is None:
            return "UNKNOWN", structure, "SIDE_UNRESOLVED"
        cs, ps = sides[call.print_id], sides[put.print_id]
        same_strike = call.strike == put.strike
        if cs == "BUY" and ps == "SELL":
            name = "SYNTHETIC" if same_strike else "RISK_REVERSAL"
            return "BULL", name, "BUY_CALL_SELL_PUT"
        if cs == "SELL" and ps == "BUY":
            name = "SYNTHETIC" if same_strike else "RISK_REVERSAL"
            return "BEAR", name, "SELL_CALL_BUY_PUT"
        if cs == ps == "BUY":
            name = "LONG_STRADDLE" if same_strike else "LONG_STRANGLE"
            return "NEUT", name, "STRUCTURE_NEUTRAL"
        if cs == ps == "SELL":
            name = "SHORT_STRADDLE" if same_strike else "SHORT_STRANGLE"
            return "NEUT", name, "STRUCTURE_NEUTRAL"
        return "UNKNOWN", structure, "SIDE_UNRESOLVED"

    if structure == "CALENDAR":
        return "UNKNOWN", structure, "CALENDAR_UNRESOLVED"
    if structure == "DIAGONAL":
        return "UNKNOWN", structure, "DIAGONAL_UNRESOLVED"
    return "UNKNOWN", structure or "UNKNOWN", "DIRECTION_UNRESOLVED"


@dataclass
class ShadowGroup:
    group_id: str
    prints: list[Print]
    kind: str
    structure: str
    direction: str
    reason: str
    score: int = 0
    solver_status: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def compact(self) -> dict[str, Any]:
        keys = []
        for p in self.prints:
            ek = None
            if isinstance(p.extra, dict):
                ek = p.extra.get("event_key")
            keys.append(ek or p.print_id)
        return {
            "v": SHADOW_SCHEMA,
            "gid": self.group_id,
            "und": self.prints[0].underlying if self.prints else "",
            "ids": [p.print_id for p in self.prints],
            "k": keys,
            "n": len(self.prints),
            "kind": self.kind,
            "st": self.structure,
            "dir": self.direction,
            "badge": _badge(self.direction),
            "why": self.reason,
            "sc": self.score,
            "ts": min((p.ts_ns for p in self.prints), default=0),
            "sol": self.solver_status,
            "w": PRODUCTION_WEIGHT,
        }


def _single_group(p: Print, gid: int, reason: str, solver_status: str = "") -> ShadowGroup:
    multi = is_multileg(p)
    return ShadowGroup(
        group_id=f"S{gid:04d}",
        prints=[p],
        kind="COMBO_LEG" if multi else "STANDALONE",
        structure="COMBO_LEG" if multi else "STANDALONE",
        direction="UNKNOWN",
        reason=reason,
        solver_status=solver_status,
    )


def pair_cluster(
    cluster: list[Print],
    *,
    window_ms: int = DEFAULT_WINDOW_MS,
    timeout_ms: int = DEFAULT_SOLVER_MS,
    max_cluster: int = DEFAULT_MAX_CLUSTER,
    gid_start: int = 1,
) -> tuple[list[ShadowGroup], int]:
    gid = gid_start
    groups: list[ShadowGroup] = []
    if not cluster:
        return groups, gid
    if len(cluster) == 1:
        groups.append(_single_group(cluster[0], gid, "TRUE_STANDALONE"))
        return groups, gid + 1
    if len(cluster) > max_cluster:
        for p in cluster:
            groups.append(_single_group(p, gid, "CLUSTER_TOO_LARGE"))
            gid += 1
        return groups, gid
    if not HAS_ORTOOLS:
        for p in cluster:
            groups.append(_single_group(p, gid, "ORTOOLS_UNAVAILABLE"))
            gid += 1
        return groups, gid

    candidates = enumerate_candidates(cluster, window_ms)
    ids = [p.print_id for p in cluster]
    by_id = {p.print_id: p for p in cluster}
    if not candidates:
        for p in cluster:
            groups.append(_single_group(p, gid, "NO_COMBO_CANDIDATE"))
            gid += 1
        return groups, gid

    t0 = time.perf_counter()
    status, chosen, obj = _solve_partition(ids, candidates, timeout_ms=timeout_ms)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    remain = max(1, int(timeout_ms - elapsed_ms))
    ambiguous = False
    if status == "OPTIMAL" and chosen:
        status2, chosen2, obj2 = _solve_partition(
            ids, candidates, timeout_ms=remain, forbid=chosen
        )
        if status2 in {"OPTIMAL", "FEASIBLE"} and obj2 == obj and set(chosen2) != set(chosen):
            ambiguous = True
    elif status == "FEASIBLE":
        # Timeout without proven optimum: do not guess a partition.
        for p in cluster:
            groups.append(_single_group(p, gid, "SOLVER_TIMEOUT", status))
            gid += 1
        return groups, gid
    elif status not in {"OPTIMAL"}:
        for p in cluster:
            groups.append(_single_group(p, gid, "SOLVER_" + status, status))
            gid += 1
        return groups, gid

    used: set[str] = set()
    if ambiguous:
        involved = set()
        for i in chosen:
            involved.update(candidates[i].print_ids)
        for pid in involved:
            groups.append(_single_group(by_id[pid], gid, "COMPETING_CANDIDATES", status))
            gid += 1
            used.add(pid)
    else:
        for i in chosen:
            cand = candidates[i]
            legs = [by_id[pid] for pid in cand.print_ids]
            direction, structure, reason = classify_combo_direction(legs, cand.structure)
            groups.append(
                ShadowGroup(
                    group_id=f"S{gid:04d}",
                    prints=legs,
                    kind="COMBO",
                    structure=structure,
                    direction=direction,
                    reason=reason,
                    score=cand.score,
                    solver_status=status,
                )
            )
            gid += 1
            used.update(cand.print_ids)
    for p in cluster:
        if p.print_id not in used:
            groups.append(_single_group(p, gid, "UNMATCHED_SINGLE", status))
            gid += 1
    return groups, gid


def pair_prints_ortools(
    prints: list[Print],
    *,
    window_ms: int = DEFAULT_WINDOW_MS,
    timeout_ms: int = DEFAULT_SOLVER_MS,
    max_cluster: int = DEFAULT_MAX_CLUSTER,
) -> list[ShadowGroup]:
    groups: list[ShadowGroup] = []
    gid = 1
    for cluster in cluster_prints(prints, window_ms):
        part, gid = pair_cluster(
            cluster,
            window_ms=window_ms,
            timeout_ms=timeout_ms,
            max_cluster=max_cluster,
            gid_start=gid,
        )
        groups.extend(part)
    return groups


def existing_pair_groups(prints: list[Print], *, window_ms: int = PAIR_WINDOW_MS) -> list[dict]:
    """Current main OCIM V3 pairing, reused as the parity baseline."""
    out = []
    for g in pair_prints(prints, window_ms=window_ms):
        out.append({
            "gid": g.group_id,
            "ids": [p.print_id for p in g.prints],
            "kind": g.kind,
            "why": g.reason,
            "n": len(g.prints),
        })
    return out


def load_day_prints(
    day: str,
    *,
    ocim01: str | Path | None = None,
    parquet_root: str | Path | None = None,
    root: str | Path | None = None,
) -> list[Print]:
    rows: list[dict] = []
    if ocim01:
        rows.extend(load_jsonl(Path(ocim01)))
    else:
        directory = default_ocim01_dir(root)
        try:
            from quant_lab.live_record_io import load_day_records

            rows.extend(load_day_records(directory, day))
        except Exception:
            path = ocim01_sidecar_path(day, root)
            rows.extend(load_jsonl(path))
    if parquet_root:
        from quant_lab.ocim_v3.archive import read_day_table

        rows.extend(read_day_table(Path(parquet_root) / "option_ocim_trades", day))
    return prints_from_rows(rows)


def write_shadow(path: Path, groups: list[ShadowGroup]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for g in groups:
            fh.write(json.dumps(g.compact(), ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(tmp, path)


def append_shadow(path: Path, groups: list[ShadowGroup]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for g in groups:
            fh.write(json.dumps(g.compact(), ensure_ascii=False, separators=(",", ":")) + "\n")


def read_shadow(path: Path) -> list[dict]:
    return load_jsonl(Path(path))


def run_replay(
    prints: list[Print],
    *,
    window_ms: int = DEFAULT_WINDOW_MS,
    timeout_ms: int = DEFAULT_SOLVER_MS,
    max_cluster: int = DEFAULT_MAX_CLUSTER,
) -> list[ShadowGroup]:
    require_ortools()
    return pair_prints_ortools(
        prints, window_ms=window_ms, timeout_ms=timeout_ms, max_cluster=max_cluster
    )


def _combo_sets(groups: list[dict], *, id_key: str = "ids") -> set[frozenset[str]]:
    out = set()
    for g in groups:
        ids = g.get(id_key) or g.get("print_ids") or []
        if len(ids) >= 2:
            out.add(frozenset(str(x) for x in ids))
    return out


def compare_pairings(shadow_rows: list[dict], baseline_rows: list[dict]) -> dict:
    """Compare combo partitions. Coverage is not accuracy."""
    shadow_sets = _combo_sets(shadow_rows)
    base_sets = _combo_sets(baseline_rows)
    shadow_prints = {pid for s in shadow_sets for pid in s}
    base_prints = {pid for s in base_sets for pid in s}
    both = shadow_prints | base_prints
    exact = shadow_sets & base_sets
    only_shadow = shadow_sets - base_sets
    only_base = base_sets - shadow_sets
    union = shadow_sets | base_sets
    agreement = (len(exact) / len(union)) if union else 1.0
    dir_counts: dict[str, int] = defaultdict(int)
    for row in shadow_rows:
        dir_counts[str(row.get("badge") or row.get("dir") or "?")] += 1
    return {
        "shadow_combos": len(shadow_sets),
        "baseline_combos": len(base_sets),
        "exact_combo_matches": len(exact),
        "only_shadow": [sorted(s) for s in sorted(only_shadow, key=lambda x: sorted(x))],
        "only_baseline": [sorted(s) for s in sorted(only_base, key=lambda x: sorted(x))],
        "shadow_paired_prints": len(shadow_prints),
        "baseline_paired_prints": len(base_prints),
        "union_paired_prints": len(both),
        "partition_agreement": agreement,
        "shadow_direction_counts": dict(dir_counts),
        "note": "Coverage is not accuracy. No authorized combo ground truth; true-label accuracy N/A.",
        "production_weight": PRODUCTION_WEIGHT,
    }
