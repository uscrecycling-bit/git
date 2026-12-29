"""Deterministic synthetic OPRA trade + quote stream generator for KP2 stress testing.

Key guarantees (Issue #408 + PR #410 review):
- 100% synthetic data (zero real trades, zero network, zero secrets).
- Always feeds BOTH quotes AND trades together (configurable quote:trade ratio).
- Realistic mixed traffic by default: ~5% large orders (>= $250k stock / >= $1M index & ETF)
  and ~95% small orders (1-20 contracts), configurable via `large_order_rate`.
- Intentionally includes unquoted contracts (`no_quote_every`) so tests verify missing quotes
  produce `side = "?"` and still persist to disk without fabrication.
- Emits PR #411 KP1 stdin JSONL schema (`kind = "quote" / "trade"`, `source = "kp2_synth"`).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterator
from zoneinfo import ZoneInfo

from quant_lab.kp2_stress import SPEC_DEFAULT_LARGE_ORDER_RATE

NY = ZoneInfo("America/New_York")


def current_et_session_anchor() -> tuple[str, int]:
    """Return `(YYYY-MM-DD, start_of_current_ET_hour_ns)` so synthetic events stay in the live ET hour."""
    now = datetime.now(NY)
    anchor = now.replace(minute=0, second=0, microsecond=0)
    day = anchor.date().isoformat()
    base_ns = int(anchor.astimezone(timezone.utc).timestamp()) * 1_000_000_000
    return day, base_ns


SYNTHETIC_DAY, SYNTHETIC_OPEN_NS = current_et_session_anchor()

SYNTHETIC_UNDERLYINGS = (
    ("NVDA", 140),
    ("TSLA", 400),
    ("SPY", 600),
    ("QQQ", 520),
    ("IWM", 225),
    ("MU", 105),
    ("META", 610),
    ("AAPL", 250),
)


@dataclass(frozen=True)
class SyntheticQuote:
    symbol: str
    underlying: str
    bid: float
    ask: float
    bid_size: int
    ask_size: int
    quote_ts: int
    received_at: int

    def as_nbbo_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "bid": self.bid,
            "ask": self.ask,
            "bid_size": self.bid_size,
            "ask_size": self.ask_size,
            "ts_ns": self.quote_ts,
            "quote_ts": self.quote_ts,
            "received_at": self.received_at,
        }

    def as_kp1_event(self) -> dict:
        """PR #411 `scripts/kp1_recorder.py --feed stdin` quote event schema."""
        return {
            "kind": "quote",
            "symbol": self.symbol,
            "bid": self.bid,
            "ask": self.ask,
            "bid_size": self.bid_size,
            "ask_size": self.ask_size,
            "quote_ts": self.quote_ts,
            "received_at": self.received_at,
            "quote_source": "ws",
        }


@dataclass(frozen=True)
class SyntheticTrade:
    seq: int
    event_key: str
    trade_id: str
    symbol: str
    underlying: str
    price: float
    size: int
    premium: float
    execution_ts: int
    received_at: int
    condition: str
    exchange: str
    multi: bool
    is_large: bool
    expect_missing_quote: bool

    def as_raw_trade(self) -> dict:
        return {
            "event_key": self.event_key,
            "trade_id": self.trade_id,
            "symbol": self.symbol,
            "underlying": self.underlying,
            "price": self.price,
            "size": self.size,
            "premium": self.premium,
            "time": self.execution_ts,
            "execution_ts": self.execution_ts,
            "received_at": self.received_at,
            "codes": self.condition,
            "condition": self.condition,
            "exchange": self.exchange,
            "multi": self.multi,
            "is_large": self.is_large,
            "expect_missing_quote": self.expect_missing_quote,
        }

    def as_kp1_event(self) -> dict:
        """PR #411 `scripts/kp1_recorder.py --feed stdin` trade event schema."""
        return {
            "kind": "trade",
            "source": "kp2_synth",
            "symbol": self.symbol,
            "underlying": self.underlying,
            "price": self.price,
            "size": self.size,
            "execution_ts": self.execution_ts,
            "received_at": self.received_at,
            "condition": self.condition,
            "exchange": self.exchange,
            "trade_id": self.trade_id,
        }


def build_synthetic_universe(contracts_per_ticker: int = 25) -> list[tuple[str, str, float]]:
    """Build deterministic OCC-formatted synthetic option contracts `(symbol, underlying, base_px)`."""
    out: list[tuple[str, str, float]] = []
    expiries = ("270115", "270219", "270319")
    for und, atm in SYNTHETIC_UNDERLYINGS:
        for k in range(contracts_per_ticker):
            exp = expiries[k % len(expiries)]
            right = "C" if (k % 2 == 0) else "P"
            offset = ((k // 2) - (contracts_per_ticker // 4)) * 5
            strike = max(5, atm + offset)
            sym = f"{und}{exp}{right}{strike * 1000:08d}"
            base_px = round(2.5 + (k % 9) * 1.25, 2)
            out.append((sym, und, base_px))
    return out


class SyntheticStreamGenerator:
    """Produces paired synthetic quotes and mixed large/small trades for KP2 stress benchmarks."""

    def __init__(
        self,
        *,
        day: str | None = None,
        base_ns: int | None = None,
        contracts_per_ticker: int = 25,
        quotes_per_trade: int = 2,
        no_quote_every: int = 10,
        large_order_rate: float = SPEC_DEFAULT_LARGE_ORDER_RATE,
        stream_prefix: str = "kp2",
    ) -> None:
        anchor_day, anchor_ns = current_et_session_anchor()
        self.day = str(day)[:10] if day else anchor_day
        self.base_ns = int(base_ns) if base_ns is not None else anchor_ns
        self.universe = build_synthetic_universe(contracts_per_ticker)
        self.quotes_per_trade = max(1, int(quotes_per_trade))
        self.no_quote_every = max(0, int(no_quote_every))
        self.large_order_rate = min(1.0, max(0.0, float(large_order_rate)))
        self.stream_prefix = str(stream_prefix)
        self._seq = 0
        self._large_every = (
            1 if self.large_order_rate >= 1.0
            else (0 if self.large_order_rate <= 0.0 else max(1, int(round(1.0 / self.large_order_rate))))
        )
        # Dedicated symbols that NEVER receive quotes so missing-quote `?` path is reliably exercised
        self._unquoted_symbols = {
            self.universe[i][0]
            for i in range(0, len(self.universe), max(1, self.no_quote_every))
        } if self.no_quote_every > 0 else set()

    def next_pair(self, *, ts_ns: int | None = None, step_ns: int = 100_000) -> tuple[list[SyntheticQuote], SyntheticTrade]:
        """Generate `(quotes, trade)` for the next synthetic event."""
        seq = self._seq
        self._seq += 1
        sym, und, base_px = self.universe[seq % len(self.universe)]
        # Keep execution_ts safely inside the anchor ET hour (wrap modulo 3500s = 3.5e12 ns)
        offset_ns = (seq * int(step_ns)) % 3_500_000_000_000
        exec_ns = int(ts_ns) if ts_ns is not None else (self.base_ns + offset_ns + 60_000_000_000)
        recv_ns = exec_ns + 500_000  # +0.5ms realistic receipt

        expect_no_q = sym in self._unquoted_symbols
        px_jitter = ((seq % 5) - 2) * 0.05
        mid = max(0.50, round(base_px + px_jitter, 2))
        bid = round(mid - 0.10, 2)
        ask = round(mid + 0.10, 2)

        quotes: list[SyntheticQuote] = []
        if not expect_no_q:
            for qk in range(self.quotes_per_trade):
                q_ts = exec_ns - (self.quotes_per_trade - qk) * 15_000_000
                q_rx = q_ts + 200_000
                quotes.append(
                    SyntheticQuote(
                        symbol=sym,
                        underlying=und,
                        bid=bid,
                        ask=ask,
                        bid_size=80 + (seq % 40),
                        ask_size=90 + (seq % 35),
                        quote_ts=q_ts,
                        received_at=q_rx,
                    )
                )
        else:
            # Emit unrelated background quotes on an active contract so quote load stays realistic
            bg_sym, bg_und, bg_px = self.universe[(seq + 1) % len(self.universe)]
            if bg_sym in self._unquoted_symbols:
                bg_sym, bg_und, bg_px = self.universe[(seq + 2) % len(self.universe)]
            q_ts = exec_ns - 20_000_000
            quotes.append(
                SyntheticQuote(
                    symbol=bg_sym,
                    underlying=bg_und,
                    bid=round(bg_px - 0.10, 2),
                    ask=round(bg_px + 0.10, 2),
                    bid_size=50,
                    ask_size=50,
                    quote_ts=q_ts,
                    received_at=q_ts + 200_000,
                )
            )

        side_slot = seq % 3
        trade_px = ask if side_slot == 0 else (bid if side_slot == 1 else mid)
        is_large = (self._large_every > 0) and (seq % self._large_every == 0)
        if is_large:
            min_prem = 1_050_000.0 if und in {"SPY", "QQQ", "IWM"} else 260_000.0
            size = max(100, int(min_prem / (trade_px * 100.0)) + 1)
        else:
            # Small retail / companion order: 1..20 contracts (~$300 - $15,000)
            size = 1 + (seq % 20)
        premium = round(trade_px * size * 100.0, 2)
        multi = (seq % 4 == 0)
        cond = "f" if multi else "I"
        trade_id = f"{self.stream_prefix}-{seq:09d}"
        ek = f"id|kp2_synth|{sym}|{trade_id}"

        trade = SyntheticTrade(
            seq=seq,
            event_key=ek,
            trade_id=trade_id,
            symbol=sym,
            underlying=und,
            price=trade_px,
            size=size,
            premium=premium,
            execution_ts=exec_ns,
            received_at=recv_ns,
            condition=cond,
            exchange="C",
            multi=multi,
            is_large=is_large,
            expect_missing_quote=expect_no_q,
        )
        return quotes, trade

    def iter_pairs(self, count: int, *, step_ns: int = 100_000) -> Iterator[tuple[list[SyntheticQuote], SyntheticTrade]]:
        for _ in range(int(count)):
            yield self.next_pair(step_ns=step_ns)
