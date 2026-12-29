"""O02 期权方向与组合识别统一标准 V1。观察用，权重 0.0。

看盘、机器人、Discord 和录制共用的同一套规则。只有纯计算：不连网、不读钥匙、不写文件。
说明见 shared/设计/SQRC-O02-期权分辨统一标准-V1.md。

四种方向：BULL / BEAR / NEUT / ?
- 只用成交前的有效买卖价（quote_ok 由调用方判断）；缺任何一条腿的报价就是 ?
- 组合只看整单净价，不逐腿判断；结构和方向分开给
- 覆盖率不是准确率：没有交易所真实买卖标签
"""
from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, replace
from decimal import Decimal
from functools import reduce

VERSION = "sqrc-option-standard-v1"
PRODUCTION_WEIGHT = 0.0
BUY_AT, SELL_AT = Decimal("0.60"), Decimal("0.40")
OUTSIDE = Decimal("1")  # 成交价超出买卖价一个价差以上：报价和成交对不上，不判
MS, SECOND = 1_000_000, 1_000_000_000
MAX_RATIO = 5
MIN_DELTA = 0.05
ROOTS = {"SPXW": "SPX", "NDXP": "NDX", "RUTW": "RUT", "VIXW": "VIX"}

NAMES = {
    "SINGLE": "单腿", "ORPHAN": "缺腿", "STOCK_TIED": "带股票", "VERTICAL": "垂直价差", "CALENDAR": "日历价差",
    "DIAGONAL": "对角价差", "RATIO": "比例价差", "STRADDLE": "跨式", "SYNTHETIC": "合成", "STRADDLE_OR_SYNTHETIC": "跨式/合成",
    "STRANGLE": "宽跨", "RISK_REVERSAL": "风险逆转", "STRANGLE_OR_RR": "宽跨/风险逆转", "CROSS_EXPIRY_CP": "跨期 Call+Put",
    "BUTTERFLY": "蝶式", "CONDOR": "鹰式", "IRON": "铁鹰/铁蝶", "BOX": "箱式", "BOX_ROLL": "箱式移仓", "VERTICAL_ROLL": "价差移仓",
    "JELLY_ROLL": "果冻卷", "TWO_EXPIRY": "两到期组合", "UNKNOWN": "结构不明",
}
UNNAMED = frozenset({"ORPHAN", "UNKNOWN"})
# 不赌涨跌：借贷、波动、时间
NON_DIRECTIONAL = {
    "BOX": "FINANCING", "BOX_ROLL": "FINANCING", "JELLY_ROLL": "FINANCING", "STRADDLE": "VOLATILITY", "STRANGLE": "VOLATILITY",
    "BUTTERFLY": "VOLATILITY", "CONDOR": "VOLATILITY", "IRON": "VOLATILITY", "CALENDAR": "TIME",
}


@dataclass(frozen=True)
class Leg:
    id: str
    underlying: str
    expiry: str  # YYYY-MM-DD
    strike: float
    right: str  # C / P
    size: float
    price: float
    ns: int
    exchange: str = ""
    multi: bool = False
    stock_tied: bool = False
    bid: float | None = None
    ask: float | None = None
    quote_ok: bool = False  # 成交前、没过期的报价才为 True
    delta: float | None = None

    @property
    def root(self) -> str:
        return ROOTS.get(self.underlying.upper(), self.underlying.upper())

    @property
    def quoted(self) -> bool:
        return bool(self.quote_ok and self.bid is not None and self.ask is not None
                    and math.isfinite(self.bid) and math.isfinite(self.ask) and 0 < self.bid < self.ask)


@dataclass(frozen=True)
class Read:
    structure: str
    name: str
    direction: str  # BULL / BEAR / NEUT / ?
    strength: str  # 强 / 弱 / ""
    side: str  # BUY / SELL / MID / ?
    reason: str
    position: float | None
    legs: tuple[Leg, ...]
    group_id: str
    inferred: bool

    @property
    def text(self) -> str:
        return f"{self.legs[0].root} {self.name} · {self.direction}{self.strength}"


def _dec(v) -> Decimal:
    return Decimal(str(v))


def group_id(legs: Iterable[Leg]) -> str:
    """推断的编号，不是交易所原生组合编号。"""
    return "INF-" + hashlib.sha256("|".join(sorted(x.id for x in legs)).encode()).hexdigest()[:16]


def side_of(position: Decimal | None) -> tuple[str, str]:
    """0 = 买价，1 = 卖价 → (BUY / SELL / MID / ?, 强弱)。"""
    if position is None or position > 1 + OUTSIDE or position < -OUTSIDE:
        return "?", ""
    if position >= BUY_AT:
        return "BUY", "强" if position >= 1 else "弱"
    if position <= SELL_AT:
        return "SELL", "强" if position <= 0 else "弱"
    return "MID", ""


def _contracts(legs: Iterable[Leg]) -> list[tuple[Leg, Decimal, Decimal]]:
    """同一合约的几笔合起来：(代表腿, 总张数, 加权成交价)。"""
    by: dict[tuple, list[Leg]] = defaultdict(list)
    for x in legs:
        by[(x.expiry, _dec(x.strike), x.right)].append(x)
    out = []
    for key in sorted(by):
        rows = by[key]
        size = sum((_dec(x.size) for x in rows), Decimal(0))
        price = sum((_dec(x.size) * _dec(x.price) for x in rows), Decimal(0)) / size
        # 任何一笔没有有效报价，这条腿就算没有
        head = next((x for x in rows if not x.quoted), rows[0])
        out.append((head, size, price))
    return out


def _ratio(sizes: list[Decimal]) -> list[int]:
    if any(s <= 0 or s != s.to_integral_value() for s in sizes):
        return []
    whole = [int(s) for s in sizes]
    g = reduce(math.gcd, whole)
    return [w // g for w in whole]


def _is_box(rows) -> bool:
    k = [(x.expiry, x.strike, x.right) for x, _, _ in rows]
    return len(k) == 4 and len({a for a, _, _ in k}) == 1 and len({b for _, b, _ in k}) == 2 and len({(b, c) for _, b, c in k}) == 4


def structure_of(legs: Iterable[Leg]) -> tuple[str, list[int] | None]:
    """→ (结构, 每个合约的带符号比例)。比例按合约排序，正 = 买；结构定不了买卖腿时为 None。"""
    legs = list(legs)
    if any(x.stock_tied for x in legs):
        return "STOCK_TIED", None
    rows = _contracts(legs)
    n, w = len(rows), _ratio([s for _, s, _ in rows])
    if n == 1:
        return ("ORPHAN", None) if any(x.multi for x in legs) else ("SINGLE", [1])
    if not w:
        return "UNKNOWN", None
    x = [r[0] for r in rows]
    equal = len(set(w)) == 1
    exps, strikes, rights = {a.expiry for a in x}, {a.strike for a in x}, {a.right for a in x}
    if n == 2:
        a, b = x  # 已按到期、行权价、类型排序
        if not equal:
            return ("RATIO" if len(rights) == 1 and max(w) <= MAX_RATIO else "UNKNOWN"), None
        if len(rights) == 1:
            if len(exps) == 1:  # 买 = 付钱的那一边：Call 买低卖高，Put 买高卖低
                return "VERTICAL", [1, -1] if a.right == "C" else [-1, 1]
            return ("CALENDAR" if len(strikes) == 1 else "DIAGONAL"), [-1, 1]  # 买远卖近
        if len(exps) == 1:
            return ("STRADDLE_OR_SYNTHETIC" if len(strikes) == 1 else "STRANGLE_OR_RR"), None
        return "CROSS_EXPIRY_CP", None
    if n == 3 and len(rights) == 1 and len(exps) == 1:
        if w[1] == w[0] + w[2]:
            return "BUTTERFLY", [w[0], -w[1], w[2]]
        return ("RATIO" if max(w) <= MAX_RATIO else "UNKNOWN"), None
    if n == 4 and equal:
        if _is_box(rows):  # 同到期排序：低 C、低 P、高 C、高 P
            return "BOX", [1, -1, -1, 1]
        if len(exps) == 1:
            if len(rights) == 1:
                return "CONDOR", [1, -1, -1, 1]
            calls = [i for i, a in enumerate(x) if a.right == "C"]
            puts = [i for i, a in enumerate(x) if a.right == "P"]
            if len(calls) == 2:
                if x[puts[1]].strike <= x[calls[0]].strike:  # 买里面、卖外面
                    s = [0] * 4
                    s[puts[0]], s[puts[1]], s[calls[0]], s[calls[1]] = -1, 1, 1, -1
                    return "IRON", s
                return "TWO_SPREADS", None
            return "UNKNOWN", None
        if len(exps) == 2 and all(sum(a.expiry == e for a in x) == 2 for e in exps):
            if len(rights) == 1:
                return "VERTICAL_ROLL", None
            if len(strikes) == 1:
                return "JELLY_ROLL", None
            return "TWO_EXPIRY", None
        return "UNKNOWN", None
    if n == 8 and equal and len(exps) == 2 and all(_is_box([r for r in rows if r[0].expiry == e]) for e in exps):
        return "BOX_ROLL", None
    return "UNKNOWN", None


NAMES["TWO_SPREADS"] = "两个价差"


def _position(rows, signs) -> Decimal | None:
    """整单成交价在净买价和净卖价之间的位置。"""
    price = bid = ask = Decimal(0)
    for (x, _, p), s in zip(rows, signs, strict=True):
        b, a = _dec(x.bid), _dec(x.ask)
        price += s * p
        bid += s * (b if s > 0 else a)
        ask += s * (a if s > 0 else b)
    return (price - bid) / (ask - bid) if ask > bid else None


def read(legs: Iterable[Leg]) -> Read:
    """一组腿 → 结构和方向。"""
    legs = tuple(sorted(legs, key=lambda x: (x.ns, x.id)))
    if not legs:
        raise ValueError("没有腿")
    code, signs = structure_of(legs)
    rows = _contracts(legs)
    combo = code != "SINGLE"

    def out(direction, reason, side="?", strength="", position=None, structure=code):
        return Read(structure, NAMES[structure], direction, strength if direction in ("BULL", "BEAR") else "", side, reason,
                    None if position is None else float(position), legs, group_id(legs), combo)

    if code in ("ORPHAN", "UNKNOWN"):
        return out("?", "MISSING_LEG" if code == "ORPHAN" else "UNKNOWN_STRUCTURE")
    if code == "STOCK_TIED":
        return out("?", "STOCK_TIED")
    # 借贷类只看结构就知道不赌涨跌，不需要报价
    if NON_DIRECTIONAL.get(code) == "FINANCING":
        return out("NEUT", "FINANCING")
    if not all(x.quoted for x in legs):
        return out("?", "QUOTE_MISSING")

    if code in ("STRADDLE_OR_SYNTHETIC", "STRANGLE_OR_RR"):
        # 只有两腿各自明确、才分得出同买同卖还是一买一卖
        got = {r[0].right: side_of(_position([r], [1])) for r in rows}
        (c, cs), (p, ps) = got["C"], got["P"]
        if "?" in (c, p):
            return out("?", "PRICE_OUTSIDE_QUOTE")
        if "MID" in (c, p):
            return out("NEUT", "MID")
        if c == p:
            return out("NEUT", "VOLATILITY", c, structure="STRADDLE" if code == "STRADDLE_OR_SYNTHETIC" else "STRANGLE")
        strong = "强" if cs == ps == "强" else "弱"
        return out("BULL" if c == "BUY" else "BEAR", "CALL_VS_PUT", c, strong,
                   structure="SYNTHETIC" if code == "STRADDLE_OR_SYNTHETIC" else "RISK_REVERSAL")
    if signs is None:
        return out("?", "LEG_SIDES_AMBIGUOUS")

    position = _position(rows, signs)
    side, strength = side_of(position)
    if side == "?":
        return out("?", "PRICE_OUTSIDE_QUOTE", position=position)
    if code in NON_DIRECTIONAL:
        return out("NEUT", NON_DIRECTIONAL[code], side, position=position)
    if side == "MID":
        return out("NEUT", "MID", side, position=position)
    if code in ("SINGLE", "VERTICAL"):
        up = legs[0].right == "C"
    else:  # DIAGONAL：买远卖近时，看整单 Delta
        if any(x.delta is None or not math.isfinite(x.delta) for x, _, _ in rows):
            return out("?", "DELTA_MISSING", side, position=position)
        net = sum(s * x.delta for (x, _, _), s in zip(rows, signs, strict=True))
        if abs(net) < MIN_DELTA:
            return out("NEUT", "DELTA_NEAR_ZERO", side, position=position)
        up = net > 0
    return out("BULL" if up == (side == "BUY") else "BEAR", "NET_PRICE", side, strength, position)


def group(prints: Iterable[Leg]) -> list[list[Leg]]:
    """拼腿：带组合标记、同标的、同交易所、同一毫秒。没有组合标记的各自单独一组。"""
    by: dict[tuple, list[Leg]] = defaultdict(list)
    for x in prints:
        by[(x.root, x.exchange, x.ns // MS) if (x.multi or x.stock_tied) else ("single", x.id)].append(x)
    return sorted((sorted(v, key=lambda x: (x.ns, x.id)) for v in by.values()), key=lambda v: (v[0].ns, v[0].id))


def _join_box_rolls(groups: list[list[Leg]]) -> list[list[Leg]]:
    """1 秒内、同标的、同张数的两单，合起来正好是两个箱式 → 箱式移仓。"""
    waiting: dict[tuple, list[int]] = defaultdict(list)
    used: set[int] = set()
    out: list[list[Leg]] = []
    for i, legs in enumerate(groups):
        if len(legs) != 4 or structure_of(legs)[0] not in ("TWO_EXPIRY", "BOX"):
            continue
        key = (legs[0].root, legs[0].size)
        for j in reversed(waiting[key]):
            if j in used or legs[0].ns - groups[j][0].ns > SECOND:
                continue
            both = groups[j] + legs
            if structure_of(both)[0] == "BOX_ROLL":
                used |= {i, j}
                out.append(both)
                break
        else:
            waiting[key].append(i)
    out += [g for i, g in enumerate(groups) if i not in used]
    return sorted(out, key=lambda v: (v[0].ns, v[0].id))


def read_all(prints: Iterable[Leg]) -> list[Read]:
    return [read(g) for g in _join_box_rolls(group(prints))]


def oi_note(trade_day: str, size: float, before: tuple[str, float] | None, after: tuple[str, float] | None) -> str:
    """次日持仓核对，只作附注，不改方向。before / after = (持仓数据本身的日期, 持仓量)，不是保存日期。"""
    if before is None or after is None or size <= 0:
        return "等更新"
    if not (before[0] < trade_day <= after[0]):
        return "等更新"
    share = (after[1] - before[1]) / size
    return "多半新开仓" if share >= 0.5 else "多半平仓" if share <= -0.3 else "看不出"


def roll_note(notes_by_expiry: dict[str, str]) -> str:
    """两个到期日：一边平、一边开 → 移仓。"""
    if len(notes_by_expiry) != 2 or "等更新" in notes_by_expiry.values():
        return ""
    return "多半移仓" if set(notes_by_expiry.values()) == {"多半新开仓", "多半平仓"} else ""


def coverage(reads: list[Read]) -> dict:
    """统计。认出率和分出率都不是准确率。"""
    combos = [r for r in reads if r.structure != "SINGLE"]
    whole = [r for r in combos if r.structure != "ORPHAN"]
    share = lambda hit, n: hit / n if n else None  # noqa: E731
    return {
        "orders": len(reads), "combos": len(combos), "orphans": len(combos) - len(whole),
        "named": share(sum(r.structure not in UNNAMED for r in whole), len(whole)),
        "direction": {d: sum(r.direction == d for r in reads) for d in ("BULL", "BEAR", "NEUT", "?")},
        "accuracy": "N/A", "production_weight": PRODUCTION_WEIGHT,
    }


def with_quote(leg: Leg, bid: float | None, ask: float | None, quote_ns: int | None, max_age_ms: float = 1500.0) -> Leg:
    """填报价并判断是否有效：报价时间不晚于成交，且不超过 1.5 秒。前一天收盘的旧报价不算。"""
    ok = quote_ns is not None and 0 <= leg.ns - int(quote_ns) <= max_age_ms * MS
    return replace(leg, bid=bid, ask=ask, quote_ok=ok)
