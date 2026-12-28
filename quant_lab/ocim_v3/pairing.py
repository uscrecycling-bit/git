"""M01 full-tape pairing and split reconstruction. Pair first, filter later."""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from math import gcd

from quant_lab.ocim_v3.constants import MULTI_LEG_CODES, PAIR_WINDOW_MS, STOCK_TIED_CODES
from quant_lab.ocim_v3.templates import match_structure, reduced_ratios
from quant_lab.ocim_v3.types import Allocation, Candidate, PairGroup, Print

# Bounded search: large same-timestamp clusters degrade to UNKNOWN instead of
# enumerating an exponential exact-cover tree.
MAX_CLUSTER_LEGS = 12
MAX_CANDIDATE_GROUPS = 256
MAX_EXACT_COVERS = 16
MAX_SEARCH_NODES = 8_000

# Same size is candidate evidence only. Pairing still requires a plausible
# reduced ratio so unrelated prints are not glued together by size alone.
_ALLOWED_TWO_LEG_RATIOS = frozenset({
    (1, 1), (1, 2), (2, 1), (1, 3), (3, 1), (2, 3), (3, 2),
})
_EQUAL_SIZE_STRUCTURES = frozenset({
    "VERTICAL",
    "CALENDAR",
    "DIAGONAL",
    "STRADDLE_OR_SYNTHETIC",
    "STRANGLE_OR_RISK_REVERSAL",
    "RISK_REVERSAL",
    "BOX",
    "IRON_BUTTERFLY",
    "IRON_CONDOR",
    "STRADDLE_CALENDAR",
})
_BUTTERFLY_STRUCTURES = frozenset({"BUTTERFLY", "BROKEN_WING_BUTTERFLY"})


def _codes(p: Print) -> set[str]:
    raw = p.codes or ""
    if "," in raw or " " in raw:
        return {c.strip() for c in raw.replace(" ", ",").split(",") if c.strip()}
    return {c for c in raw if c.strip()}


def is_multileg_print(p: Print) -> bool:
    if p.multi or p.stock_leg:
        return True
    codes = _codes(p)
    return bool(codes & (MULTI_LEG_CODES | STOCK_TIED_CODES))


def _compatible(a: Print, b: Print, *, ignore_exchange: bool = False) -> bool:
    if a.underlying != b.underlying:
        return False
    if round(a.multiplier, 6) != round(b.multiplier, 6):
        return False
    if a.settlement != b.settlement:
        return False
    if not ignore_exchange and a.exchange and b.exchange and a.exchange != b.exchange:
        return False
    return True


def _native_key(p: Print) -> str | None:
    if p.native_combo_id and p.native_combo_id_verified:
        return p.native_combo_id
    return None


def _window_ok(prints: list[Print], window_ms: int) -> bool:
    ts = [p.ts_ns for p in prints]
    return (max(ts) - min(ts)) <= window_ms * 1_000_000


def _conservation_ok(prints: list[Print], allocations: list[Allocation], sizes: dict[str, int] | None = None) -> bool:
    used: dict[str, int] = defaultdict(int)
    sizes = sizes if sizes is not None else {p.print_id: int(p.size) for p in prints}
    for a in allocations:
        if a.quantity < 0:
            return False
        used[a.print_id] += int(a.quantity)
    return all(used[pid] <= sizes.get(pid, 0) for pid in used)


def _cluster_multileg(prints: list[Print], window_ms: int) -> list[list[Print]]:
    """Window clusters that cannot stretch past max_ts - min_ts <= window.

    Adjacent prints may sit inside the pairwise window and still be refused if
    joining them would make the whole component span exceed the window.
    """
    window_ns = window_ms * 1_000_000
    by_und: dict[str, list[Print]] = defaultdict(list)
    for p in prints:
        by_und[p.underlying].append(p)
    clusters: list[list[Print]] = []
    for group in by_und.values():
        ordered = sorted(group, key=lambda p: (p.ts_ns, p.print_id))
        n = len(ordered)
        parent = list(range(n))
        min_ts = [p.ts_ns for p in ordered]
        max_ts = [p.ts_ns for p in ordered]

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(i: int, j: int) -> None:
            ri, rj = find(i), find(j)
            if ri == rj:
                return
            new_min = min(min_ts[ri], min_ts[rj])
            new_max = max(max_ts[ri], max_ts[rj])
            if new_max - new_min > window_ns:
                return
            parent[rj] = ri
            min_ts[ri] = new_min
            max_ts[ri] = new_max

        left = 0
        for i, p in enumerate(ordered):
            while left < i and p.ts_ns - ordered[left].ts_ns > window_ns:
                left += 1
            for j in range(left, i):
                q = ordered[j]
                if _compatible(p, q) and abs(p.ts_ns - q.ts_ns) <= window_ns:
                    union(i, j)
        buckets: dict[int, list[Print]] = defaultdict(list)
        for i, p in enumerate(ordered):
            buckets[find(i)].append(p)
        for members in buckets.values():
            clusters.append(sorted(members, key=lambda p: (p.expiry, p.strike, p.right, p.print_id)))
    return clusters


def _ratio_plausible(legs: list[Print], structure_type: str) -> bool:
    sizes = [int(p.size) for p in legs]
    if any(s <= 0 for s in sizes):
        return False
    ratios = reduced_ratios(sizes)
    if any(r <= 0 for r in ratios) or gcd(*ratios) != 1:
        return False
    if structure_type in _EQUAL_SIZE_STRUCTURES:
        return len(set(sizes)) == 1
    if structure_type == "RATIO":
        ordered = tuple(sorted(ratios))
        return tuple(ratios) in _ALLOWED_TWO_LEG_RATIOS or ordered in {(1, 2), (1, 3), (2, 3)}
    if structure_type in _BUTTERFLY_STRUCTURES:
        return sorted(ratios) == [1, 1, 2]
    if structure_type == "STOCK_TIED":
        return True
    return max(ratios) <= 3


def _candidate_from_legs(
    legs: list[Print],
    reason: str,
    native: bool = False,
    *,
    require_standard_ratio: bool = True,
) -> Candidate | None:
    match = match_structure(legs)
    if match.structure_type in {"UNKNOWN", "COMBO_LEG"} or not match.complete:
        if match.structure_type != "STOCK_TIED":
            return None
    if require_standard_ratio and not _ratio_plausible(legs, match.structure_type):
        return None
    ratios = reduced_ratios([p.size for p in legs])
    alloc = tuple(Allocation(p.print_id, int(p.size)) for p in legs)
    cid = "+".join(p.print_id for p in legs)
    return Candidate(cid, tuple(p.print_id for p in legs), alloc, ratios, reason, native)


def _enumerate_candidates(cluster: list[Print], *, native: bool = False) -> tuple[list[Candidate], bool]:
    """Enumerate valid template groups, including competing 2-leg / 4-leg covers.

    Returns (candidates, bound_hit). bound_hit means the cluster was too branchy
    to treat any unique cover as proven.
    """
    found: list[Candidate] = []
    bound_hit = False
    n = len(cluster)
    reason_whole = "native_template" if native else "cluster_template"
    # A dedicated 2-leg cluster may keep a nonstandard ratio (legacy template).
    # Subsets inside a mixed cluster still need a plausible listed ratio.
    whole = _candidate_from_legs(
        cluster,
        reason_whole,
        native=native,
        require_standard_ratio=n != 2,
    )
    if whole:
        found.append(whole)
    if n > MAX_CLUSTER_LEGS:
        return found, True
    max_width = min(4, n)
    for width in range(2, max_width + 1):
        if width == n and whole:
            continue
        for combo in combinations(range(n), width):
            legs = [cluster[i] for i in combo]
            cand = _candidate_from_legs(legs, "subset_template", native=native)
            if cand:
                found.append(cand)
            if len(found) >= MAX_CANDIDATE_GROUPS:
                bound_hit = True
                break
        if bound_hit:
            break
    uniq: dict[tuple[str, ...], Candidate] = {}
    for c in found:
        uniq[tuple(sorted(c.print_ids))] = c
    return list(uniq.values()), bound_hit


def _conflict(candidates: list[Candidate]) -> bool:
    owners: dict[str, int] = defaultdict(int)
    for c in candidates:
        for pid in c.print_ids:
            owners[pid] += 1
    return any(v > 1 for v in owners.values())


def _cover_key(groups: tuple[frozenset[str], ...], residual: frozenset[str]) -> tuple:
    return (tuple(sorted(tuple(sorted(g)) for g in groups)), tuple(sorted(residual)))


def _search_exact_covers(
    print_ids: list[str],
    candidates: list[Candidate],
    *,
    allow_residual: bool,
) -> tuple[list[tuple[tuple[frozenset[str], ...], frozenset[str]]], bool]:
    """Return unique exact covers and whether the search hit a bound."""
    remaining0 = frozenset(print_ids)
    groups = [frozenset(c.print_ids) for c in candidates if 2 <= len(c.print_ids) <= len(print_ids)]
    by_id: dict[str, list[frozenset[str]]] = defaultdict(list)
    for g in groups:
        for pid in g:
            by_id[pid].append(g)

    covers: dict[tuple, tuple[tuple[frozenset[str], ...], frozenset[str]]] = {}
    nodes = 0
    aborted = False

    def rec(remaining: frozenset[str], chosen: tuple[frozenset[str], ...], residual: frozenset[str]) -> None:
        nonlocal nodes, aborted
        nodes += 1
        if nodes > MAX_SEARCH_NODES or len(covers) >= MAX_EXACT_COVERS:
            aborted = True
            return
        if not remaining:
            key = _cover_key(chosen, residual)
            covers[key] = (chosen, residual)
            return
        pid = min(
            remaining,
            key=lambda item: (
                sum(1 for g in by_id[item] if g <= remaining),
                item,
            ),
        )
        opts = [g for g in by_id[pid] if g <= remaining]
        if not opts:
            if allow_residual:
                rec(remaining - {pid}, chosen, residual | {pid})
            return
        for g in opts:
            rec(remaining - g, chosen + (g,), residual)
            if aborted:
                return

    rec(remaining0, (), frozenset())
    return list(covers.values()), aborted


def _legs_for(ids: frozenset[str] | tuple[str, ...], by_id: dict[str, Print]) -> list[Print]:
    return [by_id[i] for i in ids]


def pair_prints(prints: list[Print], *, window_ms: int = PAIR_WINDOW_MS) -> list[PairGroup]:
    """Pair ALL prints. Do not drop small notionals before reconstruction."""
    unused = {p.print_id: p for p in prints}
    sizes = {p.print_id: int(p.size) for p in prints}
    groups: list[PairGroup] = []
    gid = 0

    native_buckets: dict[tuple[str, str], list[Print]] = defaultdict(list)
    rest: list[Print] = []
    for p in prints:
        key = _native_key(p)
        if key:
            native_buckets[(p.underlying, key)].append(p)
        else:
            rest.append(p)

    def emit(kind: str, legs: list[Print], reason: str, candidates: list[Candidate] | None = None) -> None:
        nonlocal gid
        gid += 1
        alloc = [Allocation(p.print_id, int(p.size)) for p in legs]
        if not _conservation_ok(prints, alloc, sizes):
            kind, reason = "UNKNOWN", "CONSERVATION_FAIL"
        groups.append(
            PairGroup(
                group_id=f"G{gid:04d}",
                prints=legs,
                allocations=alloc,
                kind=kind,
                reason=reason,
                candidates=candidates or [],
            )
        )
        for p in legs:
            unused.pop(p.print_id, None)

    def emit_unknown(cluster: list[Print], reason: str, cands: list[Candidate] | None = None) -> None:
        emit("UNKNOWN", cluster, reason, cands)

    for (_und, _nid), legs in native_buckets.items():
        # Verified native IDs may span venues; inferred pairing may not.
        if not all(_compatible(legs[0], p, ignore_exchange=True) for p in legs):
            emit("UNKNOWN", legs, "NATIVE_ID_INCOMPATIBLE")
            continue
        if len(legs) > MAX_CLUSTER_LEGS:
            emit_unknown(legs, "CLUSTER_TOO_LARGE")
            continue
        cands, _bound = _enumerate_candidates(legs, native=True)
        if len(legs) == 1:
            emit("COMBO_LEG", legs, "NATIVE_COMBO_LEG_OTHERS_NOT_SEEN")
            continue
        match = match_structure(legs)
        # A verified native combo ID is grouping truth. Competing inferred
        # splits stay recorded as candidates but do not override the native ID.
        if match.complete or match.structure_type == "STOCK_TIED":
            if match.structure_type != "STOCK_TIED" and not _ratio_plausible(legs, match.structure_type):
                emit_unknown(legs, "INVALID_RATIO", cands)
            else:
                emit("COMBO", legs, "NATIVE_COMBO_ID", cands)
            continue
        emit("UNKNOWN", legs, "NATIVE_UNMATCHED", cands)

    multi = [p for p in rest if is_multileg_print(p) and p.print_id in unused]
    singles = [p for p in rest if not is_multileg_print(p) and p.print_id in unused]

    for cluster in _cluster_multileg(multi, window_ms):
        cluster = [p for p in cluster if p.print_id in unused]
        if not cluster:
            continue
        if not _window_ok(cluster, window_ms) and len(cluster) > 1:
            emit("UNKNOWN", cluster, "WINDOW_EXCEEDED")
            continue
        if len(cluster) == 1:
            emit("COMBO_LEG", cluster, "COMBO_LEG_OTHERS_NOT_SEEN")
            continue
        if len(cluster) > MAX_CLUSTER_LEGS:
            emit_unknown(cluster, "CLUSTER_TOO_LARGE")
            continue

        cands, cand_bound = _enumerate_candidates(cluster)
        if cand_bound:
            emit_unknown(cluster, "CANDIDATE_BOUND_EXCEEDED", cands)
            continue

        by_id = {p.print_id: p for p in cluster}
        print_ids = [p.print_id for p in cluster]
        full_covers, aborted = _search_exact_covers(print_ids, cands, allow_residual=False)
        if aborted:
            emit_unknown(
                cluster,
                "COMPETING_CANDIDATES" if len(full_covers) > 1 else "SEARCH_BOUND_EXCEEDED",
                cands,
            )
            continue
        if len(full_covers) > 1:
            emit_unknown(cluster, "COMPETING_CANDIDATES", cands)
            continue
        if len(full_covers) == 1:
            chosen, residual = full_covers[0]
            if residual:
                emit_unknown(cluster, "COMPETING_OR_RESIDUAL", cands)
                continue
            if len(chosen) == 1 and chosen[0] == frozenset(print_ids):
                match = match_structure(cluster)
                ratios = reduced_ratios([p.size for p in cluster])
                if match.structure_type != "STOCK_TIED" and (
                    any(r <= 0 for r in ratios) or gcd(*ratios) != 1
                ):
                    emit_unknown(cluster, "INVALID_RATIO", cands)
                else:
                    emit("COMBO", cluster, "UNIQUE_TEMPLATE", cands)
                continue
            for part in chosen:
                emit("COMBO", _legs_for(part, by_id), "PARTITION_UNIQUE", cands)
            continue

        residual_covers, aborted = _search_exact_covers(print_ids, cands, allow_residual=True)
        if aborted:
            useful_partial = [cov for cov in residual_covers if cov[0]]
            emit_unknown(
                cluster,
                "COMPETING_CANDIDATES" if len(useful_partial) > 1 else "SEARCH_BOUND_EXCEEDED",
                cands,
            )
            continue
        # Ignore the all-residual cover; it is not a reconstruction.
        useful = [cov for cov in residual_covers if cov[0]]
        if len(useful) > 1:
            emit_unknown(cluster, "COMPETING_CANDIDATES", cands)
            continue
        if len(useful) == 1:
            chosen, residual = useful[0]
            for part in chosen:
                emit("COMBO", _legs_for(part, by_id), "PARTITION_UNIQUE", cands)
            for pid in residual:
                emit("COMBO_LEG", [by_id[pid]], "COMBO_LEG_OTHERS_NOT_SEEN", cands)
            continue

        match = match_structure(cluster)
        if match.structure_type == "STOCK_TIED":
            emit("COMBO", cluster, "UNIQUE_TEMPLATE", cands)
        else:
            emit_unknown(cluster, "UNMATCHED_MULTILEG", cands)

    for p in singles:
        if p.print_id in unused:
            emit("STANDALONE", [p], "TRUE_STANDALONE")

    for p in list(unused.values()):
        emit("COMBO_LEG" if is_multileg_print(p) else "STANDALONE", [p], "RESIDUAL")

    return groups


def filter_tickets_after_pairing(groups: list[PairGroup], min_notional: float) -> list[PairGroup]:
    """Ticket notional filter AFTER pairing so small combo legs stay attached."""
    kept = []
    for g in groups:
        total = sum(p.notional for p in g.prints)
        if total >= min_notional:
            kept.append(g)
    return kept


def conservation_report(prints: list[Print], groups: list[PairGroup]) -> dict[str, int]:
    used: dict[str, int] = defaultdict(int)
    for g in groups:
        for a in g.allocations:
            used[a.print_id] += a.quantity
    sizes = {p.print_id: p.size for p in prints}
    return {pid: sizes[pid] - used.get(pid, 0) for pid in sizes}
