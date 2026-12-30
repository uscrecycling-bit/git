"""Dynamic OPRA quote-slot allocator for SQRC看盘.

Algo Trader Plus allows at most 1,000 option quote websocket subscriptions.
Star (`*`) is rejected for option quotes (Alpaca error 413). Trades may use `*`.
This allocator keeps a configurable budget (default 980) with a safety margin,
scores contracts, rotates on a timer, and applies hysteresis so slots do not churn.

Observation only. PRODUCTION_WEIGHT stays 0.0.
"""
from __future__ import annotations

import math
import os
import threading
import time
from dataclasses import dataclass, field

from quant_lab.live_nbbo import (
    PRIORITY_TICKERS,
    QUOTE_WS_BUDGET,
    contract_dte,
    contract_strike_distance,
    parse_occ_contract,
    ticker_of_contract,
)
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0

DEFAULT_SLOT_BUDGET = 980
DEFAULT_ROTATE_S = 180.0
DEFAULT_HYSTERESIS = 0.12
DEFAULT_PROMOTE_HOLD_S = 90.0
# 今天出过大单的合约当天一直留着名额：大单反复出在同一批合约上（2026-12-30 开盘一小时 475 笔只用了 319 个合约），
# 换掉之后下一笔又没有报价。最多占 600 个，按累计大单金额排，剩下的名额照旧轮换。
STICKY_MAX = 600
STICKY_SCORE = 1.10  # 高于普通合约的最高分，低于刚出的大单
WATCHLIST = (
    "QQQ", "SPY", "IWM", "TSLA", "SPCX", "SPX", "MU", "GOOGL", "NVDA", "AVGO", "VST", "SMH",
)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return float(default)
    try:
        return float(raw)
    except ValueError:
        return float(default)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return int(default)
    try:
        return int(raw)
    except ValueError:
        return int(default)


def slot_budget() -> int:
    budget = _env_int("OPTION_QUOTE_SLOT_BUDGET", DEFAULT_SLOT_BUDGET)
    return max(1, min(int(budget), int(QUOTE_WS_BUDGET)))


def rotate_interval_s() -> float:
    return max(15.0, _env_float("OPTION_QUOTE_ROTATE_S", DEFAULT_ROTATE_S))


def hysteresis() -> float:
    return max(0.0, _env_float("OPTION_QUOTE_HYSTERESIS", DEFAULT_HYSTERESIS))


def _expiry_score(dte: int | None) -> float:
    if dte is None:
        return 0.10
    if dte <= 0:
        return 1.00
    if dte <= 7:
        return 0.88
    if dte <= 21:
        return 0.62
    if dte <= 60:
        return 0.38
    return 0.16


def _money_score(dist: float | None) -> float:
    if dist is None:
        return 0.20
    return math.exp(-max(0.0, float(dist)) / 0.08)


def _activity_score(premium: float, last_trade_ns: int | None, now_ns: int) -> float:
    prem = max(0.0, float(premium or 0.0))
    prem_part = min(1.0, math.log1p(prem) / math.log1p(5_000_000.0))
    recency = 0.0
    if last_trade_ns:
        age_s = max(0.0, (int(now_ns) - int(last_trade_ns)) / 1_000_000_000.0)
        recency = math.exp(-age_s / 180.0)
    return 0.55 * prem_part + 0.45 * recency


def score_contract(
    symbol: str,
    *,
    day: str | None,
    spot: float | None,
    premium: float = 0.0,
    last_trade_ns: int | None = None,
    now_ns: int | None = None,
    big_trade: bool = False,
    root_of: dict[str, str] | None = None,
    watchlist: tuple[str, ...] = WATCHLIST,
) -> float:
    """Higher is better. Near-the-money, near-expiry, recently active contracts win."""
    parsed = parse_occ_contract(symbol)
    if not parsed:
        return -1.0
    now_ns = int(now_ns if now_ns is not None else time.time_ns())
    ticker = ticker_of_contract(symbol, root_of)
    dte = contract_dte(symbol, day)
    dist = contract_strike_distance(symbol, spot)
    score = (
        0.40 * _money_score(dist)
        + 0.30 * _expiry_score(dte)
        + 0.25 * _activity_score(premium, last_trade_ns, now_ns)
    )
    if ticker in watchlist or ticker in PRIORITY_TICKERS:
        score += 0.08
    if big_trade:
        score += 1.50
    return float(score)


@dataclass
class ContractState:
    symbol: str
    premium: float = 0.0
    last_trade_ns: int = 0
    last_score: float = 0.0
    promoted_until_ns: int = 0
    big_trade: bool = False
    big_money: float = 0.0  # 当天累计大单金额


@dataclass
class Allocation:
    symbols: list[str]
    added: list[str]
    dropped: list[str]
    rotated: int
    slots_used: int
    budget: int
    scores: dict[str, float] = field(default_factory=dict)


class QuoteSlotAllocator:
    """Cap-respecting quote slots with timed rotation and churn hysteresis."""

    def __init__(
        self,
        *,
        budget: int | None = None,
        rotate_s: float | None = None,
        hysteresis_gap: float | None = None,
        watchlist: tuple[str, ...] = WATCHLIST,
        max_tracked: int = 8000,
    ):
        self.budget = int(budget if budget is not None else slot_budget())
        self.budget = max(1, min(self.budget, int(QUOTE_WS_BUDGET)))
        self.rotate_s = float(rotate_s if rotate_s is not None else rotate_interval_s())
        self.hysteresis_gap = float(hysteresis_gap if hysteresis_gap is not None else hysteresis())
        self.watchlist = tuple(watchlist)
        self.max_tracked = max(self.budget * 2, int(max_tracked))
        self._lock = threading.RLock()
        self._contracts: dict[str, ContractState] = {}
        self._slots: list[str] = []
        self._slot_set: set[str] = set()
        self._last_rotate = 0.0
        self._rotated_total = 0
        self._spots: dict[str, float] = {}
        self._day: str | None = None
        self._root_of: dict[str, str] = {}
        self._pending_promote: set[str] = set()
        self._sticky: set[str] = set()

    def set_context(
        self,
        *,
        day: str | None = None,
        spots: dict[str, float] | None = None,
        root_of: dict[str, str] | None = None,
    ) -> None:
        with self._lock:
            if day:
                if self._day and str(day)[:10] != self._day:  # 换交易日：昨天的大单不再占名额
                    self._sticky = set()
                    for state in self._contracts.values():
                        state.big_money = 0.0
                self._day = str(day)[:10]
            if spots:
                self._spots.update({str(k): float(v) for k, v in spots.items() if v is not None})
            if root_of:
                self._root_of.update(root_of)

    def note_trade(
        self,
        symbol: str,
        *,
        premium: float = 0.0,
        trade_ns: int | None = None,
        big: bool = False,
    ) -> bool:
        """Record activity. Big trades request immediate promotion. Returns True if promoted now."""
        if not symbol or parse_occ_contract(symbol) is None:
            return False
        now_ns = int(trade_ns if trade_ns is not None else time.time_ns())
        with self._lock:
            state = self._contracts.get(symbol)
            if state is None:
                if len(self._contracts) >= self.max_tracked:
                    self._evict_tracked_unlocked()
                state = ContractState(symbol=symbol)
                self._contracts[symbol] = state
            state.premium = float(state.premium) + float(premium or 0.0)
            if now_ns >= state.last_trade_ns:
                state.last_trade_ns = now_ns
            if big:
                state.big_trade = True
                state.big_money += float(premium or 0.0)
                if len(self._sticky) < STICKY_MAX:
                    self._sticky.add(symbol)
                state.promoted_until_ns = now_ns + int(DEFAULT_PROMOTE_HOLD_S * 1_000_000_000)
                self._pending_promote.add(symbol)
                return self._promote_unlocked(symbol, now_ns)
            return symbol in self._slot_set

    def seed(self, symbols, *, premium: float = 0.0) -> None:
        for symbol in symbols or ():
            if not symbol:
                continue
            with self._lock:
                if symbol not in self._contracts:
                    if len(self._contracts) >= self.max_tracked:
                        self._evict_tracked_unlocked()
                    self._contracts[str(symbol)] = ContractState(symbol=str(symbol), premium=float(premium or 0.0))

    def restore_big(self, money_by_symbol: dict[str, float]) -> None:
        """重启后按已经读回来的当天大单恢复名额，不用等它们再出一次。"""
        with self._lock:
            for symbol, money in (money_by_symbol or {}).items():
                if not symbol or parse_occ_contract(symbol) is None:
                    continue
                state = self._contracts.get(symbol)
                if state is None:
                    if len(self._contracts) >= self.max_tracked:
                        self._evict_tracked_unlocked()
                    state = self._contracts[symbol] = ContractState(symbol=symbol)
                state.big_money = max(state.big_money, float(money or 0.0))
            self._refresh_sticky_unlocked()

    def _refresh_sticky_unlocked(self) -> None:
        big = [(-c.big_money, s) for s, c in self._contracts.items() if c.big_money > 0]
        big.sort()
        self._sticky = {s for _m, s in big[:STICKY_MAX]}

    def current(self) -> list[str]:
        with self._lock:
            return list(self._slots)

    def stats(self) -> dict:
        with self._lock:
            return {
                "slots_used": len(self._slots),
                "quote_slots_used": len(self._slots),
                "budget": self.budget,
                "quote_slots_budget": self.budget,
                "contracts_rotated": int(self._rotated_total),
                "tracked": len(self._contracts),
                "pending_promote": len(self._pending_promote),
                "sticky_slots": len(self._sticky & self._slot_set),
            }

    def maybe_rotate(self, *, now: float | None = None, force: bool = False) -> Allocation:
        now = time.time() if now is None else float(now)
        with self._lock:
            due = force or (now - self._last_rotate) >= self.rotate_s or bool(self._pending_promote)
            if not due and self._slots:
                return Allocation(
                    symbols=list(self._slots),
                    added=[],
                    dropped=[],
                    rotated=0,
                    slots_used=len(self._slots),
                    budget=self.budget,
                )
            return self._rotate_unlocked(now)

    def diff_against(self, subscribed: set[str] | list[str]) -> tuple[list[str], list[str]]:
        wanted = set(self.current())
        have = set(subscribed or ())
        add = sorted(wanted - have)
        drop = sorted(have - wanted)
        if len(wanted) > self.budget:
            wanted = set(self.current()[: self.budget])
            add = sorted(wanted - have)
            drop = sorted(have - wanted)
        return add, drop

    def _score_unlocked(self, symbol: str, now_ns: int) -> float:
        state = self._contracts.get(symbol) or ContractState(symbol=symbol)
        ticker = ticker_of_contract(symbol, self._root_of)
        spot = self._spots.get(ticker)
        big = bool(state.big_trade and now_ns <= state.promoted_until_ns)
        score = score_contract(
            symbol,
            day=self._day,
            spot=spot,
            premium=state.premium,
            last_trade_ns=state.last_trade_ns or None,
            now_ns=now_ns,
            big_trade=big,
            root_of=self._root_of,
            watchlist=self.watchlist,
        )
        if symbol in self._sticky and not big:
            score += STICKY_SCORE
        state.last_score = score
        return score

    def _promote_unlocked(self, symbol: str, now_ns: int) -> bool:
        if symbol in self._slot_set:
            self._pending_promote.discard(symbol)
            return True
        if len(self._slots) < self.budget:
            self._slots.append(symbol)
            self._slot_set.add(symbol)
            self._pending_promote.discard(symbol)
            self._rotated_total += 1
            return True
        victim = self._weakest_unlocked(now_ns, protect=symbol)
        if victim is None:
            return False
        new_score = self._score_unlocked(symbol, now_ns)
        old_score = self._score_unlocked(victim, now_ns)
        # Big prints jump the queue even when the hysteresis gap is not yet cleared.
        if new_score + 1e-12 < old_score and not (self._contracts.get(symbol) and self._contracts[symbol].big_trade):
            return False
        self._replace_unlocked(victim, symbol)
        self._pending_promote.discard(symbol)
        self._rotated_total += 1
        return True

    def _rotate_unlocked(self, now: float) -> Allocation:
        now_ns = int(now * 1_000_000_000)
        self._refresh_sticky_unlocked()
        ranked = []
        for symbol in list(self._contracts):
            ranked.append((self._score_unlocked(symbol, now_ns), symbol))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        desired: list[str] = []
        desired_set: set[str] = set()
        for _score, symbol in ranked:
            if len(desired) >= self.budget:
                break
            desired.append(symbol)
            desired_set.add(symbol)

        # Hysteresis: keep an incumbent unless a challenger beats it by the gap,
        # or the incumbent was not rescored into the candidate pool.
        kept = []
        kept_set = set()
        for symbol in self._slots:
            if symbol in desired_set:
                kept.append(symbol)
                kept_set.add(symbol)
                continue
            challenger = next((s for s in desired if s not in self._slot_set and s not in kept_set), None)
            if challenger is None:
                if len(kept) < self.budget:
                    kept.append(symbol)
                    kept_set.add(symbol)
                continue
            inc = self._score_unlocked(symbol, now_ns)
            chal = self._score_unlocked(challenger, now_ns)
            state = self._contracts.get(symbol)
            protected = bool(state and now_ns <= state.promoted_until_ns)
            if protected or chal < inc + self.hysteresis_gap:
                kept.append(symbol)
                kept_set.add(symbol)
        for symbol in desired:
            if len(kept) >= self.budget:
                break
            if symbol not in kept_set:
                kept.append(symbol)
                kept_set.add(symbol)
        kept = kept[: self.budget]
        added = [s for s in kept if s not in self._slot_set]
        dropped = [s for s in self._slots if s not in set(kept)]
        rotated = len(added) + len(dropped)
        self._slots = kept
        self._slot_set = set(kept)
        self._last_rotate = now
        self._rotated_total += rotated
        self._pending_promote.clear()
        scores = {s: (self._contracts[s].last_score if s in self._contracts else 0.0) for s in kept}
        return Allocation(
            symbols=list(kept),
            added=added,
            dropped=dropped,
            rotated=rotated,
            slots_used=len(kept),
            budget=self.budget,
            scores=scores,
        )

    def _weakest_unlocked(self, now_ns: int, *, protect: str) -> str | None:
        weakest = None
        weakest_score = None
        for symbol in self._slots:
            if symbol == protect:
                continue
            state = self._contracts.get(symbol)
            if state and now_ns <= state.promoted_until_ns:
                continue
            score = self._score_unlocked(symbol, now_ns)
            if weakest is None or score < weakest_score or (score == weakest_score and symbol > weakest):
                weakest = symbol
                weakest_score = score
        if weakest is None and self._slots:
            # All incumbents are in the promote-hold window; still free a slot for a big print.
            weakest = min(self._slots, key=lambda s: (self._score_unlocked(s, now_ns), s))
        return weakest

    def _replace_unlocked(self, victim: str, symbol: str) -> None:
        self._slots = [symbol if s == victim else s for s in self._slots]
        self._slot_set.discard(victim)
        self._slot_set.add(symbol)

    def _evict_tracked_unlocked(self) -> None:
        idle = [
            (state.last_trade_ns, symbol)
            for symbol, state in self._contracts.items()
            if symbol not in self._slot_set and symbol not in self._sticky
        ]
        idle.sort()
        drop_n = max(1, len(idle) // 10)
        for _ts, symbol in idle[:drop_n]:
            self._contracts.pop(symbol, None)
