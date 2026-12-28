"""M01 full-tape pairing and split reconstruction. Pair first, filter later."""
from __future__ import annotations

from collections import defaultdict
from math import gcd

from quant_lab.ocim_v3.constants import MULTI_LEG_CODES, PAIR_WINDOW_MS, STOCK_TIED_CODES
from quant_lab.ocim_v3.templates import match_structure, reduced_ratios
from quant_lab.ocim_v3.types import Allocation, Candidate, PairGroup, Print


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
    """Transitive  time-window clusters. Sweep by underlying so /data stays cheap."""
    window_ns = window_ms * 1_000_000
    by_und: dict[str, list[Print]] = defaultdict(list)
    for p in prints:
        by_und[p.underlying].append(p)
    clusters: list[list[Print]] = []
    for group in by_und.values():
        ordered = sorted(group, key=lambda p: (p.ts_ns, p.print_id))
        n = len(ordered)
        parent = list(range(n))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(i: int, j: int) -> None:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[rj] = ri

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


def _candidate_from_legs(legs: list[Print], reason: str, native: bool = False) -> Candidate | None:
    match = match_structure(legs)
    if match.structure_type in {"UNKNOWN", "COMBO_LEG"} or not match.complete:
        if match.structure_type != "STOCK_TIED":
            return None
    ratios = reduced_ratios([p.size for p in legs])
    alloc = tuple(Allocation(p.print_id, int(p.size)) for p in legs)
    cid = "+".join(p.print_id for p in legs)
    return Candidate(cid, tuple(p.print_id for p in legs), alloc, ratios, reason, native)


def _enumerate_candidates(cluster: list[Print]) -> list[Candidate]:
    found: list[Candidate] = []
    whole = _candidate_from_legs(cluster, "cluster_template")
    if whole:
        found.append(whole)
    n = len(cluster)
    if n >= 4:
        # Competing partitions: two disjoint 2-leg templates vs one 4-leg template.
        for i in range(n):
            for j in range(i + 1, n):
                pair = [cluster[i], cluster[j]]
                rest = [cluster[k] for k in range(n) if k not in (i, j)]
                c1 = _candidate_from_legs(pair, "pair_partition")
                c2 = _candidate_from_legs(rest, "pair_partition") if len(rest) >= 2 else None
                if c1 and c2:
                    found.append(c1)
                    found.append(c2)
    # unique by print-id set
    uniq: dict[tuple[str, ...], Candidate] = {}
    for c in found:
        uniq[tuple(sorted(c.print_ids))] = c
    return list(uniq.values())


def _conflict(candidates: list[Candidate]) -> bool:
    owners: dict[str, int] = defaultdict(int)
    for c in candidates:
        for pid in c.print_ids:
            owners[pid] += 1
    return any(v > 1 for v in owners.values())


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

    for (_und, _nid), legs in native_buckets.items():
        if not all(_compatible(legs[0], p) for p in legs):
            emit("UNKNOWN", legs, "NATIVE_ID_INCOMPATIBLE")
            continue
        cands = _enumerate_candidates(legs)
        if len(legs) == 1:
            emit("COMBO_LEG", legs, "NATIVE_COMBO_LEG_OTHERS_NOT_SEEN")
        elif _conflict(cands) and len({tuple(sorted(c.print_ids)) for c in cands}) > 1:
            emit("UNKNOWN", legs, "COMPETING_CANDIDATES", cands)
        elif match_structure(legs).complete or match_structure(legs).structure_type == "STOCK_TIED":
            emit("COMBO", legs, "NATIVE_COMBO_ID", cands)
        else:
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
        cands = _enumerate_candidates(cluster)
        match = match_structure(cluster)
        partitions = [c for c in cands if set(c.print_ids) != {p.print_id for p in cluster}]
        whole = [c for c in cands if set(c.print_ids) == {p.print_id for p in cluster}]
        # A complete named 3/4-leg template is the unique reconstruction.
        # Two verticals that reprint an iron condor are the same package, not a silent merge of unrelated trades.
        named_complete = match.complete and match.structure_type in {
            "BOX", "IRON_BUTTERFLY", "IRON_CONDOR", "BUTTERFLY", "BROKEN_WING_BUTTERFLY",
        }
        if partitions and whole:
            if named_complete:
                emit("COMBO", cluster, "UNIQUE_TEMPLATE", whole)
                continue
            emit("UNKNOWN", cluster, "COMPETING_CANDIDATES", cands)
            continue
        if partitions and _conflict(partitions):
            emit("UNKNOWN", cluster, "COMPETING_CANDIDATES", cands)
            continue
        if partitions and not whole:
            used_ids = set()
            ok = True
            parts: list[list[Print]] = []
            by_id = {p.print_id: p for p in cluster}
            for c in partitions:
                ids = set(c.print_ids)
                if ids & used_ids:
                    ok = False
                    break
                used_ids |= ids
                parts.append([by_id[i] for i in c.print_ids])
            leftover = [p for p in cluster if p.print_id not in used_ids]
            if ok and not leftover:
                for part in parts:
                    emit("COMBO", part, "PARTITION_UNIQUE", partitions)
                continue
            emit("UNKNOWN", cluster, "COMPETING_OR_RESIDUAL", cands)
            continue
        if match.complete or match.structure_type == "STOCK_TIED":
            # Ratio check: reduced sizes must be positive integers.
            ratios = reduced_ratios([p.size for p in cluster])
            if any(r <= 0 for r in ratios) or gcd(*ratios) != 1:
                emit("UNKNOWN", cluster, "INVALID_RATIO")
            else:
                emit("COMBO", cluster, "UNIQUE_TEMPLATE", whole)
        else:
            emit("UNKNOWN", cluster, "UNMATCHED_MULTILEG", cands)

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
