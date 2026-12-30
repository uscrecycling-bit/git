"""把交易所没标“多腿”、其实一起成交的单腿大单合成一张推断组合（用户 2026-12-30）。

场内（FLOOR）、对敲（CROSS）、竞价（AUCTION）的组合单，各条腿在同一时刻成交，但 OPRA 常不给多腿代码。
一条腿一条腿判方向一定会错，所以先合起来：
1. 只看单腿行：同一标的、同一种成交方式（FLOOR / CROSS / AUCTION）、相邻间隔 <= SLICE_GAP_NS，至少两个不同合约。
2. 同样几个合约、同样价格，MERGE_GAP_NS 内又成交一次，算同一张单分批成交，并在一起。
3. 没有特殊代码的电子单更容易碰巧同时成交，只有时间戳几乎相同、张数成简单比例的两到四条腿才合。
4. 同一合约的几笔合成一条腿：张数和金额相加，价格取加权平均；报价只留最早一笔成交当时的那条。
这里只负责合并，不判多空；方向仍由有效报价决定。Observation only. PRODUCTION_WEIGHT stays 0.0.
"""
from __future__ import annotations

from collections import defaultdict
from math import gcd

PRODUCTION_WEIGHT = 0.0
SPECIAL = ("FLOOR", "CROSS", "AUCTION")
SLICE_GAP_NS = 5_000_000
MERGE_GAP_NS = 150_000_000
ELECTRONIC_GAP_NS = 1_000_000
MAX_RATIO = 4
MAX_LEGS = 8
TAG = "PACKAGE"


def special_of(row: dict) -> str:
    how = str(row.get("how") or "")
    if "STOCK-TIED" in how or "COMPRESSION" in how:
        return ""
    return next((k for k in SPECIAL if k in how), "")


def _chains(rows: list[dict], gap: int) -> list[list[dict]]:
    out: list[list[dict]] = []
    for r in sorted(rows, key=lambda r: (int(r["ns"]), r["id"])):
        if out and int(r["ns"]) - int(out[-1][-1]["ns"]) <= gap:
            out[-1].append(r)
        else:
            out.append([r])
    return out


def _sizes(rows: list[dict]) -> dict[str, int]:
    got: dict[str, int] = defaultdict(int)
    for r in rows:
        got[r["symbol"]] += int(r["size"])
    return dict(got)


def _prices(rows: list[dict]) -> dict[str, set]:
    got: dict[str, set] = defaultdict(set)
    for r in rows:
        got[r["symbol"]].add(round(float(r["price"]), 4))
    return got


def _same_deal(a: list[dict], b: list[dict]) -> bool:
    """后一批是不是前一批的延续：合约有重叠，而且重叠合约的价格都一样。"""
    pa, pb = _prices(a), _prices(b)
    both = set(pa) & set(pb)
    return bool(both) and all(pa[s] == pb[s] for s in both)


def _simple_ratio(rows: list[dict]) -> bool:
    sizes = list(_sizes(rows).values())
    unit = gcd(*sizes)
    return unit > 0 and max(sizes) // unit <= MAX_RATIO


def infer_packages(rows: list[dict]) -> list[list[dict]]:
    """返回每张推断组合包含的原始行；没进组合的行不返回。"""
    special, plain = defaultdict(list), defaultdict(list)
    for r in rows:
        if r.get("multi") or r.get("_companion") or not r.get("symbol") or not int(r.get("size") or 0):
            continue
        kind = special_of(r)
        if kind:
            special[(r["ticker"], kind)].append(r)
        elif not str(r.get("how") or ""):
            plain[r["ticker"]].append(r)
    out: list[list[dict]] = []
    for group in special.values():
        merged: list[list[dict]] = []
        for part in _chains(group, SLICE_GAP_NS):
            if merged and int(part[0]["ns"]) - int(merged[-1][-1]["ns"]) <= MERGE_GAP_NS and _same_deal(merged[-1], part):
                merged[-1].extend(part)
            else:
                merged.append(part)
        out.extend(m for m in merged if 2 <= len(_sizes(m)) <= MAX_LEGS)
    for group in plain.values():
        out.extend(m for m in _chains(group, ELECTRONIC_GAP_NS) if 2 <= len(_sizes(m)) <= 4 and _simple_ratio(m))
    return out


def package_legs(rows: list[dict]) -> list[dict]:
    """一张推断组合 → 每个合约一条腿，带 multi 标记，交给原来的组合判断。原始行不改。"""
    by_symbol: dict[str, list[dict]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: (int(r["ns"]), r["id"])):
        by_symbol[r["symbol"]].append(r)
    legs = []
    for group in by_symbol.values():
        size = sum(int(r["size"]) for r in group)
        leg = dict(group[0])
        how = str(leg.get("how") or "")
        leg |= {
            "size": size, "money": sum(float(r["money"]) for r in group),
            "price": round(sum(float(r["price"]) * int(r["size"]) for r in group) / size, 4),
            "id": min(r["id"] for r in group), "multi": True, "side": "unk",
            "how": f"{how} | {TAG}" if how else TAG,
            "deep": all(r.get("deep") for r in group), "ultra": any(r.get("ultra") for r in group),
        }
        legs.append(leg)
    return legs
