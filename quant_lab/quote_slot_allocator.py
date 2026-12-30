"""Dynamic OPRA quote-slot allocator for SQRC看盘.

Algo Trader Plus allows at most 1,000 option quote websocket subscriptions.
Star (`*`) is rejected for option quotes (Alpaca error 413). Trades may use `*`.
This allocator keeps a configurable budget (default 980) with a safety margin,
scores contracts, keeps a stable core plus a smaller rotating tail, and applies
hysteresis so slots do not churn.

Slot priority (high to low):
- owner's watchlist, 0–45 DTE, strikes within ~5–8% of spot
- contracts / underlyings that recently printed large orders
  (index/ETF ≥ $1M, single stock ≥ $250K) and every leg of those combos
- high recent trade notional
Scores decay with time. REST poll covers contracts just outside the slot set.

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
DEFAULT_CORE_FRACTION = 0.82
DEFAULT_MAX_CHURN = 48
DEFAULT_TAIL_HYSTERESIS = 0.08
DECAY_HALF_LIFE_S = 600.0
NEAR_DTE_MAX = 45
NEAR_STRIKE_BAND = 0.08
TIGHT_STRIKE_BAND = 0.05
WATCHLIST = (
    "QQQ", "SPY", "IWM", "TSLA", "SPCX", "SPX", "MU", "GOOGL", "NVDA", "AVGO", "VST", "SMH",
)
INDEX_ETF = frozenset({
    "SPX", "SPXW", "SPY", "QQQ", "IWM", "SMH", "SPCX", "DIA", "NDX", "NDXP",
    "RUT", "RUTW", "VIX", "VIXW", "XSP", "TLT", "GLD", "SLV", "HYG",
    "XLF", "XLE", "XLK", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC",
    "ARKK",
})
LARGE_INDEX_ETF = 1_000_000.0
LARGE_STOCK = 250_000.0
COMBO_HOLD_S = 180.0
UNDERLYING_BOOST_S = 300.0
CATEGORIES = ("watchlist_core", "large_order", "combo_leg", "activity", "tail")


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


def large_order_floor(symbol: str, ticker: str | None = None) -> float:
    """Index / ETF ≥ $1M; single stock ≥ $250K. Matches the live large-order gate."""
    name = str(ticker or ticker_of_contract(symbol) or "").upper()
    if name in INDEX_ETF or name in {"SPX", "NDX"}:
        return float(LARGE_INDEX_ETF)
    return float(LARGE_STOCK)


def is_large_order(symbol: str, premium: float, ticker: str | None = None) -> bool:
    try:
        money = float(premium or 0.0)
    except (TypeError, ValueError):
        return False
    return money >= large_order_floor(symbol, ticker)


def _decay(age_s: float, half_life_s: float = DECAY_HALF_LIFE_S) -> float:
    if age_s <= 0:
        return 1.0
    half = max(1.0, float(half_life_s))
    return math.exp(-math.log(2.0) * float(age_s) / half)


def _expiry_score(dte: int | None) -> float:
    if dte is None:
        return 0.10
    if dte < 0:
        return 0.04
    if dte <= 0:
        return 1.00
    if dte <= 7:
        return 0.90
    if dte <= 21:
        return 0.72
    if dte <= NEAR_DTE_MAX:
        return 0.50
    if dte <= 60:
        return 0.22
    return 0.08


def _money_score(dist: float | None) -> float:
    if dist is None:
        return 0.20
    gap = max(0.0, float(dist))
    if gap <= TIGHT_STRIKE_BAND:
        return 1.00
    if gap <= NEAR_STRIKE_BAND:
        return 0.78
    return math.exp(-gap / 0.08)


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
    combo_leg: bool = False,
    underlying_hot: bool = False,
    root_of: dict[str, str] | None = None,
    watchlist: tuple[str, ...] = WATCHLIST,
) -> float:
    """Higher is better. Watchlist, near expiry, near spot, and recent large prints win."""
    parsed = parse_occ_contract(symbol)
    if not parsed:
        return -1.0
    now_ns = int(now_ns if now_ns is not None else time.time_ns())
    ticker = ticker_of_contract(symbol, root_of)
    dte = contract_dte(symbol, day)
    dist = contract_strike_distance(symbol, spot)
    decayed = float(premium or 0.0)
    if last_trade_ns:
        age_s = max(0.0, (int(now_ns) - int(last_trade_ns)) / 1_000_000_000.0)
        decayed *= _decay(age_s)
    score = (
        0.38 * _money_score(dist)
        + 0.28 * _expiry_score(dte)
        + 0.22 * _activity_score(decayed, last_trade_ns, now_ns)
    )
    on_watch = ticker in watchlist or ticker in PRIORITY_TICKERS
    if on_watch:
        score += 0.28
    if on_watch and dte is not None and 0 <= int(dte) <= NEAR_DTE_MAX:
        score += 0.18
        if dist is not None and float(dist) <= NEAR_STRIKE_BAND:
            score += 0.22
            if float(dist) <= TIGHT_STRIKE_BAND:
                score += 0.08
    if underlying_hot:
        score += 0.35
    if combo_leg:
        score += 1.20
    if big_trade:
        score += 1.50
    return float(score)


def contract_category(
    symbol: str,
    *,
    day: str | None,
    spot: float | None,
    big_trade: bool = False,
    combo_leg: bool = False,
    premium: float = 0.0,
    root_of: dict[str, str] | None = None,
    watchlist: tuple[str, ...] = WATCHLIST,
) -> str:
    ticker = ticker_of_contract(symbol, root_of)
    dte = contract_dte(symbol, day)
    dist = contract_strike_distance(symbol, spot)
    if combo_leg:
        return "combo_leg"
    if big_trade:
        return "large_order"
    on_watch = ticker in watchlist or ticker in PRIORITY_TICKERS
    if (
        on_watch
        and dte is not None
        and 0 <= int(dte) <= NEAR_DTE_MAX
        and dist is not None
        and float(dist) <= NEAR_STRIKE_BAND
    ):
        return "watchlist_core"
    if float(premium or 0.0) > 0:
        return "activity"
    return "tail"


@dataclass
class ContractState:
    symbol: str
    premium: float = 0.0
    last_trade_ns: int = 0
    last_score: float = 0.0
    promoted_until_ns: int = 0
    combo_until_ns: int = 0
    big_trade: bool = False
    big_money: float = 0.0  # 当天累计大单金额
    combo_leg: bool = False
    category: str = "tail"


@dataclass
class Allocation:
    symbols: list[str]
    added: list[str]
    dropped: list[str]
    rotated: int
    slots_used: int
    budget: int
    scores: dict[str, float] = field(default_factory=dict)
    categories: dict[str, int] = field(default_factory=dict)


class QuoteSlotAllocator:
    """Cap-respecting quote slots with a stable core, rotating tail, and churn hysteresis."""

    def __init__(
        self,
        *,
        budget: int | None = None,
        rotate_s: float | None = None,
        hysteresis_gap: float | None = None,
        watchlist: tuple[str, ...] = WATCHLIST,
        max_tracked: int = 8000,
        core_fraction: float | None = None,
        max_churn: int | None = None,
    ):
        self.budget = int(budget if budget is not None else slot_budget())
        self.budget = max(1, min(self.budget, int(QUOTE_WS_BUDGET)))
        self.rotate_s = float(rotate_s if rotate_s is not None else rotate_interval_s())
        self.hysteresis_gap = float(hysteresis_gap if hysteresis_gap is not None else hysteresis())
        self.watchlist = tuple(watchlist)
        self.max_tracked = max(self.budget * 2, int(max_tracked))
        frac = DEFAULT_CORE_FRACTION if core_fraction is None else float(core_fraction)
        self.core_fraction = min(0.95, max(0.50, frac))
        self.max_churn = int(max_churn if max_churn is not None else DEFAULT_MAX_CHURN)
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
        self._hot_underlyings: dict[str, int] = {}
        self._overflow_boost: dict[str, int] = {}
        self._categories: dict[str, int] = {name: 0 for name in CATEGORIES}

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
        combo: bool = False,
        ticker: str | None = None,
    ) -> bool:
        """Record activity. Large trades and combo legs request immediate promotion."""
        if not symbol or parse_occ_contract(symbol) is None:
            return False
        now_ns = int(trade_ns if trade_ns is not None else time.time_ns())
        money = float(premium or 0.0)
        name = ticker or ticker_of_contract(symbol, self._root_of)
        is_big = bool(big) or is_large_order(symbol, money, name)
        with self._lock:
            state = self._touch_unlocked(symbol)
            if state.last_trade_ns:
                age_s = max(0.0, (now_ns - int(state.last_trade_ns)) / 1_000_000_000.0)
                state.premium = float(state.premium) * _decay(age_s)
            state.premium = float(state.premium) + money
            if now_ns >= state.last_trade_ns:
                state.last_trade_ns = now_ns
            if combo:
                state.combo_leg = True
                state.combo_until_ns = now_ns + int(COMBO_HOLD_S * 1_000_000_000)
            if is_big or combo:
                state.big_trade = True if is_big else state.big_trade
                if is_big:
                    state.big_money += float(premium or 0.0)
                    if len(self._sticky) < STICKY_MAX:
                        self._sticky.add(symbol)
                hold = DEFAULT_PROMOTE_HOLD_S if is_big else COMBO_HOLD_S
                state.promoted_until_ns = max(
                    state.promoted_until_ns,
                    now_ns + int(hold * 1_000_000_000),
                )
                self._pending_promote.add(symbol)
                self._hot_underlyings[str(name)] = now_ns + int(UNDERLYING_BOOST_S * 1_000_000_000)
                promoted = self._promote_unlocked(symbol, now_ns)
                if not promoted:
                    self._overflow_boost[symbol] = now_ns
                return promoted
            if symbol not in self._slot_set:
                self._overflow_boost[symbol] = now_ns
            return symbol in self._slot_set

    def note_combo_legs(
        self,
        symbols,
        *,
        trade_ns: int | None = None,
        premium: float = 0.0,
        ticker: str | None = None,
    ) -> None:
        """Keep every leg of a recent combo eligible for a quote slot."""
        now_ns = int(trade_ns if trade_ns is not None else time.time_ns())
        seen = []
        for symbol in symbols or ():
            if not symbol or parse_occ_contract(str(symbol)) is None:
                continue
            seen.append(str(symbol))
        if not seen:
            return
        share = float(premium or 0.0) / max(1, len(seen))
        for symbol in seen:
            self.note_trade(
                symbol,
                premium=share,
                trade_ns=now_ns,
                big=is_large_order(symbol, float(premium or 0.0), ticker),
                combo=True,
                ticker=ticker,
            )

    def seed(self, symbols, *, premium: float = 0.0) -> None:
        for symbol in symbols or ():
            if not symbol:
                continue
            with self._lock:
                if symbol not in self._contracts:
                    if len(self._contracts) >= self.max_tracked:
                        self._evict_tracked_unlocked()
                    self._contracts[str(symbol)] = ContractState(
                        symbol=str(symbol), premium=float(premium or 0.0)
                    )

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

    def overflow_candidates(self, limit: int = 400, *, now_ns: int | None = None) -> list[str]:
        """Contracts just outside the slot set that recently traded large or sit next in rank."""
        cap = max(0, int(limit))
        if cap <= 0:
            return []
        now_ns = int(now_ns if now_ns is not None else time.time_ns())
        with self._lock:
            ranked = []
            for symbol, state in self._contracts.items():
                if symbol in self._slot_set:
                    continue
                score = self._score_unlocked(symbol, now_ns)
                boost = 2.0 if symbol in self._overflow_boost else 0.0
                if state.big_trade or state.combo_leg:
                    boost += 1.5
                ranked.append((-(score + boost), symbol))
            ranked.sort()
            out = [symbol for _score, symbol in ranked[:cap]]
            # Drop stale overflow boosts so the map stays bounded.
            cutoff = now_ns - int(UNDERLYING_BOOST_S * 1_000_000_000)
            stale = [sym for sym, ts in self._overflow_boost.items() if int(ts) < cutoff]
            for sym in stale:
                self._overflow_boost.pop(sym, None)
            return out

    def stats(self) -> dict:
        with self._lock:
            cats = dict(self._categories)
            return {
                "slots_used": len(self._slots),
                "quote_slots_used": len(self._slots),
                "budget": self.budget,
                "quote_slots_budget": self.budget,
                "contracts_rotated": int(self._rotated_total),
                "tracked": len(self._contracts),
                "pending_promote": len(self._pending_promote),
                "sticky_slots": len(self._sticky & self._slot_set),
                "slots_by_category": cats,
                "overflow_candidates": len(self._overflow_boost),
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
                    categories=dict(self._categories),
                )
            return self._rotate_unlocked(now, force=force)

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

    def _touch_unlocked(self, symbol: str) -> ContractState:
        state = self._contracts.get(symbol)
        if state is None:
            if len(self._contracts) >= self.max_tracked:
                self._evict_tracked_unlocked()
            state = ContractState(symbol=symbol)
            self._contracts[symbol] = state
        return state

    def _flags_unlocked(self, state: ContractState, now_ns: int) -> tuple[bool, bool, bool]:
        big = bool(state.big_trade and now_ns <= state.promoted_until_ns)
        combo = bool(state.combo_leg and now_ns <= state.combo_until_ns)
        ticker = ticker_of_contract(state.symbol, self._root_of)
        hot_until = int(self._hot_underlyings.get(ticker) or 0)
        underlying_hot = bool(hot_until and now_ns <= hot_until)
        return big, combo, underlying_hot

    def _score_unlocked(self, symbol: str, now_ns: int) -> float:
        state = self._contracts.get(symbol) or ContractState(symbol=symbol)
        ticker = ticker_of_contract(symbol, self._root_of)
        spot = self._spots.get(ticker)
        big, combo, underlying_hot = self._flags_unlocked(state, now_ns)
        score = score_contract(
            symbol,
            day=self._day,
            spot=spot,
            premium=state.premium,
            last_trade_ns=state.last_trade_ns or None,
            now_ns=now_ns,
            big_trade=big,
            combo_leg=combo,
            underlying_hot=underlying_hot,
            root_of=self._root_of,
            watchlist=self.watchlist,
        )
        if symbol in self._sticky and not big:
            score += STICKY_SCORE
        state.last_score = score
        state.category = contract_category(
            symbol,
            day=self._day,
            spot=spot,
            big_trade=big or symbol in self._sticky,
            combo_leg=combo,
            premium=state.premium,
            root_of=self._root_of,
            watchlist=self.watchlist,
        )
        return score

    def _promote_unlocked(self, symbol: str, now_ns: int) -> bool:
        if symbol in self._slot_set:
            self._pending_promote.discard(symbol)
            self._overflow_boost.pop(symbol, None)
            return True
        if len(self._slots) < self.budget:
            self._slots.append(symbol)
            self._slot_set.add(symbol)
            self._pending_promote.discard(symbol)
            self._overflow_boost.pop(symbol, None)
            self._rotated_total += 1
            self._recount_categories_unlocked(now_ns)
            return True
        victim = self._weakest_unlocked(now_ns, protect=symbol)
        if victim is None:
            return False
        new_score = self._score_unlocked(symbol, now_ns)
        old_score = self._score_unlocked(victim, now_ns)
        state = self._contracts.get(symbol)
        jumper = bool(state and (state.big_trade or state.combo_leg))
        # Large prints and combo legs jump the queue even when the hysteresis gap is not yet cleared.
        if new_score + 1e-12 < old_score and not jumper:
            return False
        self._replace_unlocked(victim, symbol)
        self._pending_promote.discard(symbol)
        self._overflow_boost.pop(symbol, None)
        self._rotated_total += 1
        self._recount_categories_unlocked(now_ns)
        return True

    def _core_tail_sizes(self) -> tuple[int, int]:
        if self.budget < 8:
            return self.budget, 0
        tail = max(1, int(round(self.budget * (1.0 - self.core_fraction))))
        tail = min(tail, max(1, self.budget // 4))
        core = max(1, self.budget - tail)
        return core, tail

    def _ticker_cap(self, ticker: str, core_n: int) -> int:
        if ticker in {"SPX", "SPXW"}:
            return min(core_n, max(40, int(round(self.budget * 0.18))))
        if ticker in self.watchlist or ticker in PRIORITY_TICKERS:
            return min(core_n, max(24, int(round(self.budget * 0.08))))
        return min(core_n, max(8, int(round(self.budget * 0.04))))

    def _rotate_unlocked(self, now: float, *, force: bool = False) -> Allocation:
        now_ns = int(now * 1_000_000_000)
        self._refresh_sticky_unlocked()
        ranked = []
        for symbol in list(self._contracts):
            ranked.append((self._score_unlocked(symbol, now_ns), symbol))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        core_n, tail_n = self._core_tail_sizes()
        desired: list[str] = []
        desired_set: set[str] = set()
        per_ticker: dict[str, int] = {}

        def _take(symbol: str, *, cap_ticker: bool) -> bool:
            if symbol in desired_set or len(desired) >= self.budget:
                return False
            ticker = ticker_of_contract(symbol, self._root_of)
            if cap_ticker:
                cap = self._ticker_cap(ticker, core_n)
                if per_ticker.get(ticker, 0) >= cap:
                    return False
            desired.append(symbol)
            desired_set.add(symbol)
            per_ticker[ticker] = per_ticker.get(ticker, 0) + 1
            return True

        # 今天出过大单的合约先占名额，当天不换掉。
        sticky_ranked = sorted(
            (s for s in self._sticky if s in self._contracts),
            key=lambda s: (-float(self._contracts[s].big_money), s),
        )
        for symbol in sticky_ranked:
            if len(desired) >= self.budget:
                break
            _take(symbol, cap_ticker=False)

        # Core: combo legs and recent large orders first, then watchlist near-term ATM.
        priority_cats = ("combo_leg", "large_order", "watchlist_core")
        for cat in priority_cats:
            for _score, symbol in ranked:
                if len(desired) >= core_n:
                    break
                state = self._contracts.get(symbol)
                if state is None or state.category != cat:
                    continue
                _take(symbol, cap_ticker=(cat == "watchlist_core"))
            if len(desired) >= core_n:
                break
        for _score, symbol in ranked:
            if len(desired) >= core_n:
                break
            _take(symbol, cap_ticker=True)

        # Tail: next-best names, including off-watchlist activity.
        for _score, symbol in ranked:
            if len(desired) >= self.budget:
                break
            _take(symbol, cap_ticker=False)

        kept = []
        kept_set = set()
        core_set = set(desired[:core_n])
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
            protected = bool(state and now_ns <= state.promoted_until_ns) or symbol in self._sticky
            in_core = symbol in core_set or symbol in self._sticky or (state is not None and state.category in {"watchlist_core", "large_order", "combo_leg"})
            gap = self.hysteresis_gap if in_core else min(self.hysteresis_gap, DEFAULT_TAIL_HYSTERESIS)
            if in_core:
                gap = max(gap, self.hysteresis_gap)
            if protected or chal < inc + gap:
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
        if not force and self._slots and self.max_churn > 0:
            # Rate-limit resubscribe: only swap the weakest incumbents this cycle.
            swaps = min(len(added), len(dropped), int(self.max_churn))
            if len(added) > swaps or len(dropped) > swaps:
                drop_rank = sorted(
                    dropped,
                    key=lambda s: (self._score_unlocked(s, now_ns), s),
                )
                add_rank = sorted(
                    added,
                    key=lambda s: (-self._score_unlocked(s, now_ns), s),
                )
                keep_drop = set(drop_rank[swaps:])
                allow_add = set(add_rank[:swaps])
                rebuilt = [s for s in self._slots if s not in set(drop_rank[:swaps])]
                for symbol in add_rank:
                    if len(rebuilt) >= self.budget:
                        break
                    if symbol in allow_add and symbol not in rebuilt:
                        rebuilt.append(symbol)
                for symbol in self._slots:
                    if len(rebuilt) >= self.budget:
                        break
                    if symbol in keep_drop and symbol not in rebuilt:
                        rebuilt.append(symbol)
                kept = rebuilt[: self.budget]
                added = [s for s in kept if s not in self._slot_set]
                dropped = [s for s in self._slots if s not in set(kept)]

        rotated = len(added) + len(dropped)
        self._slots = kept
        self._slot_set = set(kept)
        self._last_rotate = now
        self._rotated_total += rotated
        self._pending_promote.clear()
        self._recount_categories_unlocked(now_ns)
        scores = {s: (self._contracts[s].last_score if s in self._contracts else 0.0) for s in kept}
        return Allocation(
            symbols=list(kept),
            added=added,
            dropped=dropped,
            rotated=rotated,
            slots_used=len(kept),
            budget=self.budget,
            scores=scores,
            categories=dict(self._categories),
        )

    def _recount_categories_unlocked(self, now_ns: int) -> None:
        cats = {name: 0 for name in CATEGORIES}
        for symbol in self._slots:
            self._score_unlocked(symbol, now_ns)
            state = self._contracts.get(symbol)
            cat = state.category if state is not None else "tail"
            if cat not in cats:
                cat = "tail"
            cats[cat] += 1
        self._categories = cats

    def _weakest_unlocked(self, now_ns: int, *, protect: str) -> str | None:
        weakest = None
        weakest_score = None
        # Prefer evicting tail / activity before watchlist core.
        rank = {"tail": 0, "activity": 1, "watchlist_core": 2, "large_order": 3, "combo_leg": 4}
        weakest_rank = None
        for symbol in self._slots:
            if symbol == protect or symbol in self._sticky:
                continue
            state = self._contracts.get(symbol)
            if state and now_ns <= state.promoted_until_ns:
                continue
            score = self._score_unlocked(symbol, now_ns)
            cat_rank = rank.get(state.category if state else "tail", 0)
            if (
                weakest is None
                or cat_rank < weakest_rank
                or (cat_rank == weakest_rank and (score < weakest_score or (score == weakest_score and symbol > weakest)))
            ):
                weakest = symbol
                weakest_score = score
                weakest_rank = cat_rank
        if weakest is None and self._slots:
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
            self._overflow_boost.pop(symbol, None)
