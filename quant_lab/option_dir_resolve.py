"""Single-leg option direction: causal NBBO first, then tagged fallbacks. Never fabricates.

Observation only. PRODUCTION_WEIGHT stays 0.0. Multi-leg combo logic is out of scope.

UW / Lee-Ready mapping:
- buy at/above ask (or above mid) = aggressor buy → Call BULL / Put BEAR
- sell at/below bid (or below mid) = aggressor sell → Call BEAR / Put BULL
- stay '?' only when no tagged evidence applies

Fallback order after a usable causal quote fails:
1. SNAPSHOT_NEAR — REST snapshot whose quote_ts is within a small window of execution
2. TICK — same-contract Lee-Ready vs prior different trade price
3. SWEEP — ISO / sweep fills across exchanges at progressively worse prices
4. CLOSE_REF — contract's own prior-day close

Floor / cross / auction / stock-tied / compression prints do not take tick, sweep, or close fallbacks.
A quote timestamped after execution is never treated as causal NBBO; SNAPSHOT_NEAR is tagged separately.
"""
from __future__ import annotations

from collections import defaultdict

PRODUCTION_WEIGHT = 0.0

PRIOR_QUOTE_MAX_MS = 1500.0
SNAPSHOT_NEAR_MAX_MS = 5000.0
SWEEP_WINDOW_NS = 50_000_000  # 50 ms
BUY_LABELS = frozenset({"Ask", "Near Ask", "Tick+", "Sweep+", "Close+"})
SELL_LABELS = frozenset({"Bid", "Near Bid", "Tick-", "Sweep-", "Close-"})
UNK_REASONS = ("no_quote", "stale_quote", "at_mid", "other")

# Alpaca OPRA letters plus a few OPRA names. Unknown letters stay unflagged.
SWEEP_CODES = frozenset({"S", "K", "ISO", "ISOI", "SWEEP"})
AUTO_CODES = frozenset({"I", "AUTO"})
FLOOR_CODES = frozenset({"F", "P", "FLOOR"})
CROSS_CODES = frozenset({"X", "N", "O", "CROSS"})
AUCTION_CODES = frozenset({"A", "B", "L", "M", "AUCTION"})
STOCK_TIED_CODES = frozenset({"k", "n", "o", "p", "q", "r", "s"})
MULTI_LEG_CODES = frozenset({"f", "g", "h", "i", "j", "l", "m"})
NEGOTIATED_HOWS = frozenset({"FLOOR", "CROSS", "AUCTION", "COMPRESSION", "STOCK-TIED"})

CONFIDENCE = {
    "NBBO": "HIGH",
    "SNAPSHOT_NEAR": "LOW",
    "TICK": "MEDIUM",
    "TICK_AT_MID": "MEDIUM",
    "SWEEP": "MEDIUM",
    "CLOSE_REF": "LOW",
}


def _fnum(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out and out not in (float("inf"), float("-inf")) else None


def _quote_tuple(q) -> tuple[float | None, float | None, int | None]:
    if not q:
        return None, None, None
    if isinstance(q, dict):
        bid = _fnum(q.get("bp", q.get("bid")))
        ask = _fnum(q.get("ap", q.get("ask")))
        raw = q.get("t", q.get("quote_ts", q.get("quote_ts_ns", q.get("q_ns"))))
        try:
            q_ns = None if raw is None or raw == "" else int(raw)
        except (TypeError, ValueError):
            q_ns = None
        return bid, ask, q_ns
    bid = _fnum(q[0]) if len(q) > 0 else None
    ask = _fnum(q[1]) if len(q) > 1 else None
    try:
        q_ns = None if len(q) < 3 or q[2] is None else int(q[2])
    except (TypeError, ValueError):
        q_ns = None
    return bid, ask, q_ns


def split_codes(raw) -> set[str]:
    if raw is None or raw == "":
        return set()
    if isinstance(raw, (list, tuple, set)):
        return {str(c).strip() for c in raw if str(c).strip()}
    text = str(raw).strip()
    if "," in text or " " in text:
        return {p.strip() for p in text.replace(" ", ",").split(",") if p.strip()}
    if len(text) == 1:
        return {text}
    # Alpaca concatenates single-letter codes ("SI"); named codes stay whole ("ISOI").
    if text.isalpha() and (text != text.upper() or len(text) <= 4):
        if text.upper() in SWEEP_CODES | AUTO_CODES | FLOOR_CODES | CROSS_CODES | AUCTION_CODES:
            return {text, text.upper()}
        return set(text)
    return {text, text.upper()}


def how_tokens(row: dict | None) -> set[str]:
    row = row or {}
    text = " | ".join(str(row.get(k) or "") for k in ("how", "tag", "cond_tags"))
    return {tok.strip().upper() for tok in text.replace(",", "|").split("|") if tok.strip()}


def is_stock_tied(row: dict | None) -> bool:
    row = row or {}
    codes = split_codes(row.get("codes") or row.get("condition"))
    hows = how_tokens(row)
    return bool(codes & STOCK_TIED_CODES) or "STOCK-TIED" in hows or "STOCK_TIED" in hows


def is_negotiated(row: dict | None) -> bool:
    row = row or {}
    codes = split_codes(row.get("codes") or row.get("condition"))
    hows = how_tokens(row)
    if codes & (FLOOR_CODES | CROSS_CODES | AUCTION_CODES | STOCK_TIED_CODES | MULTI_LEG_CODES):
        return True
    return bool(hows & NEGOTIATED_HOWS)


def is_sweep_print(row: dict | None) -> bool:
    row = row or {}
    codes = split_codes(row.get("codes") or row.get("condition"))
    hows = how_tokens(row)
    return bool(codes & SWEEP_CODES) or "SWEEP" in hows


def quote_age_ms(trade_ns, quote_ns) -> float | None:
    if trade_ns is None or quote_ns is None:
        return None
    try:
        return (int(trade_ns) - int(quote_ns)) / 1_000_000.0
    except (TypeError, ValueError):
        return None


def causal_nbbo_ok(bid, ask, quote_ns, trade_ns, max_age_ms: float = PRIOR_QUOTE_MAX_MS) -> bool:
    if bid is None or ask is None or quote_ns is None or trade_ns is None:
        return False
    if not (bid > 0 and ask > 0 and ask >= bid):
        return False
    if int(quote_ns) > int(trade_ns):
        return False
    age = quote_age_ms(trade_ns, quote_ns)
    return age is not None and age <= float(max_age_ms)


def snapshot_near_ok(row: dict | None, max_window_ms: float = SNAPSHOT_NEAR_MAX_MS) -> bool:
    """REST snapshot may be used only when its quote_ts is within a small window of execution."""
    row = row or {}
    source = str(row.get("quote_source") or row.get("dir_source") or "")
    if source not in {"rest_snapshot_fallback", "SNAPSHOT_NEAR"} and row.get("dir_source") != "SNAPSHOT_NEAR":
        if source != "SNAPSHOT_NEAR" and row.get("quote_source") != "rest_snapshot_fallback":
            return False
    bid, ask, q_ns = _quote_tuple(row.get("q") or [row.get("bid"), row.get("ask"), row.get("quote_ts")])
    trade_ns = row.get("ns", row.get("execution_ts"))
    if bid is None or ask is None or q_ns is None or trade_ns is None:
        return False
    if not (bid > 0 and ask > 0 and ask >= bid):
        return False
    age = quote_age_ms(trade_ns, q_ns)
    if age is None:
        return False
    return abs(age) <= float(max_window_ms)


def unknown_reason(row: dict | None, *, max_age_ms: float = PRIOR_QUOTE_MAX_MS) -> str:
    """Why a single-leg print is still '?': no_quote / stale_quote / at_mid / other."""
    row = row or {}
    bid, ask, q_ns = _quote_tuple(row.get("q") or [row.get("bid"), row.get("ask"), row.get("quote_ts")])
    trade_ns = row.get("ns", row.get("execution_ts"))
    price = _fnum(row.get("price"))
    if bid is None or ask is None or bid <= 0 or ask <= 0:
        return "no_quote"
    if q_ns is None or trade_ns is None:
        if price is not None and ask > bid:
            mid = (bid + ask) / 2.0
            if abs(price - mid) <= 1e-9:
                return "at_mid"
        return "other"
    if int(q_ns) > int(trade_ns):
        return "other"
    age = quote_age_ms(trade_ns, q_ns)
    if age is not None and age > float(max_age_ms):
        return "stale_quote"
    if price is not None and ask > bid:
        mid = (bid + ask) / 2.0
        if abs(price - mid) <= 1e-9:
            return "at_mid"
        pos = (price - bid) / (ask - bid)
        if pos < -0.5 or pos > 1.5:
            return "other"
    if ask < bid:
        return "other"
    return "other"


def _side_from_aggressor(right: str, aggressor: str | None) -> str:
    right = str(right or "").upper()
    if aggressor == "buy":
        return "bull" if right == "C" else "bear"
    if aggressor == "sell":
        return "bear" if right == "C" else "bull"
    return "unk"


def _label_from_close(price, prev_close) -> tuple[str | None, str]:
    px, ref = _fnum(price), _fnum(prev_close)
    if px is None or ref is None or ref <= 0 or abs(px - ref) <= 1e-9:
        return None, ""
    return ("buy", "Close+") if px > ref else ("sell", "Close-")


def sweep_aggressor(row: dict, siblings: list[dict] | None) -> tuple[str | None, str]:
    """ISO / sweep cluster: prices walking worse across exchanges imply the aggressor."""
    if not siblings:
        return None, ""
    trade_ns = row.get("ns", row.get("execution_ts"))
    symbol = row.get("symbol")
    price = _fnum(row.get("price"))
    if trade_ns is None or not symbol or price is None:
        return None, ""
    cluster = []
    for sib in siblings:
        if str(sib.get("symbol") or "") != str(symbol):
            continue
        ns = sib.get("ns", sib.get("execution_ts"))
        px = _fnum(sib.get("price"))
        if ns is None or px is None:
            continue
        if abs(int(ns) - int(trade_ns)) > SWEEP_WINDOW_NS:
            continue
        if not (is_sweep_print(sib) or is_sweep_print(row)):
            continue
        cluster.append(sib)
    if len(cluster) < 2:
        return None, ""
    exchanges = {str(s.get("exchange") or s.get("x") or "") for s in cluster}
    exchanges.discard("")
    if len(exchanges) < 2:
        return None, ""
    ordered = sorted(cluster, key=lambda s: (int(s.get("ns", s.get("execution_ts")) or 0), float(s.get("price") or 0)))
    prices = [_fnum(s.get("price")) for s in ordered]
    if any(p is None for p in prices):
        return None, ""
    ups = all(prices[i] <= prices[i + 1] + 1e-12 for i in range(len(prices) - 1)) and prices[-1] > prices[0] + 1e-12
    downs = all(prices[i] >= prices[i + 1] - 1e-12 for i in range(len(prices) - 1)) and prices[-1] < prices[0] - 1e-12
    if ups:
        return "buy", "Sweep+"
    if downs:
        return "sell", "Sweep-"
    return None, ""


def _option_aggressor(payload: dict) -> dict:
    from quant_lab.live_flow_view import option_aggressor

    return option_aggressor(payload)


def resolve_single_leg(
    row: dict,
    *,
    siblings: list[dict] | None = None,
    mode: str = "improved",
    max_age_ms: float = PRIOR_QUOTE_MAX_MS,
) -> dict:
    """Classify one single-leg print. mode='baseline' is causal NBBO + tick only."""
    row = row or {}
    right = str(row.get("right") or "").upper()
    price = _fnum(row.get("price"))
    bid, ask, q_ns = _quote_tuple(row.get("q") or [row.get("bid"), row.get("ask"), row.get("quote_ts")])
    trade_ns = row.get("ns", row.get("execution_ts"))
    prev = row.get("prev", row.get("prev_price"))
    prev_close = row.get("prev_close", row.get("prior_close"))
    source = str(row.get("quote_source") or "")
    if is_stock_tied(row):
        return {
            "side": "unk",
            "raw_side": "unk",
            "aggressor": None,
            "label": "",
            "nbbo_pos": None,
            "spread_pct": None,
            "dir_source": "",
            "dir_confidence": "",
            "unk_reason": "other",
        }

    # Display / unit-test rows may carry bid/ask without timestamps. Keep Lee-Ready
    # on those legacy rows; timestamped live prints still obey the causal gate.
    one_sided = bid is not None and ask is not None and ask > 0 and bid <= 0
    legacy_quote = q_ns is None and bid is not None and ask is not None and ask > 0 and (bid > 0 or one_sided)
    causal = legacy_quote or causal_nbbo_ok(bid, ask, q_ns, trade_ns, max_age_ms=max_age_ms)
    if (not causal) and one_sided and (q_ns is None or (trade_ns is not None and int(q_ns) <= int(trade_ns))):
        causal = True
    near = (not causal) and snapshot_near_ok(row)
    use_bid, use_ask = (bid, ask) if (causal or near) else (None, None)

    got = _option_aggressor({
        "price": price,
        "bid": use_bid,
        "ask": use_ask,
        "prev": prev if mode != "nbbo_only" else None,
    })
    aggressor = got.get("aggressor")
    label = got.get("label") or ""

    dir_source = ""
    confidence = ""
    quote_labels = (BUY_LABELS | SELL_LABELS) - {"Tick+", "Tick-"}
    if aggressor and causal and label in quote_labels:
        dir_source, confidence = "NBBO", CONFIDENCE["NBBO"]
    elif aggressor and near and label not in {"Tick+", "Tick-"}:
        dir_source, confidence = "SNAPSHOT_NEAR", CONFIDENCE["SNAPSHOT_NEAR"]
    elif aggressor and label in {"Tick+", "Tick-"}:
        mid_tick = False
        if causal and price is not None and bid is not None and ask is not None and ask > bid:
            mid_tick = abs(price - (bid + ask) / 2.0) <= 1e-9
        dir_source = "TICK_AT_MID" if mid_tick else "TICK"
        confidence = CONFIDENCE[dir_source]
    elif aggressor and causal:
        dir_source, confidence = "NBBO", CONFIDENCE["NBBO"]
    elif aggressor and near:
        dir_source, confidence = "SNAPSHOT_NEAR", CONFIDENCE["SNAPSHOT_NEAR"]

    if mode == "baseline":
        side = _side_from_aggressor(right, aggressor)
        if side == "unk" and label == "Mid":
            side = "mid"
        reason = "" if side in ("bull", "bear") else unknown_reason(row, max_age_ms=max_age_ms)
        return {
            "side": side if side != "mid" else "unk",
            "raw_side": side,
            "aggressor": aggressor,
            "label": label,
            "nbbo_pos": got.get("nbbo_pos"),
            "spread_pct": got.get("spread_pct"),
            "dir_source": dir_source,
            "dir_confidence": confidence if side in ("bull", "bear") else "",
            "unk_reason": reason,
        }

    negotiated = is_negotiated(row)
    if aggressor is None and not negotiated:
        sweep_agg, sweep_label = sweep_aggressor(row, siblings)
        if sweep_agg:
            aggressor, label = sweep_agg, sweep_label
            dir_source, confidence = "SWEEP", CONFIDENCE["SWEEP"]
    if aggressor is None and not negotiated:
        close_agg, close_label = _label_from_close(price, prev_close)
        if close_agg:
            aggressor, label = close_agg, close_label
            dir_source, confidence = "CLOSE_REF", CONFIDENCE["CLOSE_REF"]

    side = _side_from_aggressor(right, aggressor)
    raw_side = "mid" if side == "unk" and label == "Mid" else side
    reason = "" if side in ("bull", "bear") else unknown_reason(row, max_age_ms=max_age_ms)
    if side not in ("bull", "bear"):
        dir_source, confidence = "", ""
    return {
        "side": side,
        "raw_side": raw_side,
        "aggressor": aggressor,
        "label": label,
        "nbbo_pos": got.get("nbbo_pos"),
        "spread_pct": got.get("spread_pct"),
        "dir_source": dir_source,
        "dir_confidence": confidence,
        "unk_reason": reason,
        "quote_source": source,
    }


def apply_resolution(row: dict, resolved: dict) -> dict:
    """Write additive direction fields onto a print / order row."""
    row["side"] = resolved.get("raw_side") or resolved.get("side") or row.get("side") or "unk"
    if resolved.get("side") in ("bull", "bear"):
        row["side"] = resolved["side"]
    elif resolved.get("raw_side") == "mid":
        row["side"] = "mid"
    row["dir_source"] = resolved.get("dir_source") or ""
    row["dir_confidence"] = resolved.get("dir_confidence") or ""
    row["unk_reason"] = resolved.get("unk_reason") or ""
    if resolved.get("dir_source") == "SNAPSHOT_NEAR":
        row["quote_source"] = row.get("quote_source") or "rest_snapshot_fallback"
    return row


def summarize_rows(rows: list[dict]) -> dict:
    """Aggregate single-leg direction counts by tier, reason, ticker, and Call/Put."""
    tiers = {"BULL": 0, "BEAR": 0, "NEUT": 0, "?": 0}
    reasons = {k: 0 for k in UNK_REASONS}
    sources: dict[str, int] = defaultdict(int)
    by_ticker: dict[str, dict] = {}
    by_right = {"C": {"n": 0, "?": 0, "BULL": 0, "BEAR": 0}, "P": {"n": 0, "?": 0, "BULL": 0, "BEAR": 0}}
    n_quote = 0
    for row in rows:
        side = str(row.get("side") or "unk")
        badge = {"bull": "BULL", "bear": "BEAR", "neut": "NEUT", "mid": "?", "unk": "?"}.get(side, "?")
        tiers[badge] = tiers.get(badge, 0) + 1
        ticker = str(row.get("ticker") or row.get("underlying") or "")
        slot = by_ticker.setdefault(ticker, {"n": 0, "BULL": 0, "BEAR": 0, "NEUT": 0, "?": 0, "reasons": {k: 0 for k in UNK_REASONS}})
        slot["n"] += 1
        slot[badge] += 1
        right = str(row.get("right") or "").upper()
        if right in by_right:
            by_right[right]["n"] += 1
            if badge in ("BULL", "BEAR"):
                by_right[right][badge] += 1
            elif badge == "?":
                by_right[right]["?"] += 1
        if badge == "?":
            reason = row.get("unk_reason") or unknown_reason(row)
            if reason not in reasons:
                reason = "other"
            reasons[reason] += 1
            slot["reasons"][reason] += 1
        src = row.get("dir_source") or ""
        if src:
            sources[src] += 1
        bid, ask, q_ns = _quote_tuple(row.get("q") or [row.get("bid"), row.get("ask"), row.get("quote_ts")])
        if causal_nbbo_ok(bid, ask, q_ns, row.get("ns", row.get("execution_ts"))):
            n_quote += 1
    return {
        "n": len(rows),
        "tiers": tiers,
        "unk_reasons": reasons,
        "dir_source": dict(sources),
        "causal_nbbo": n_quote,
        "by_ticker": by_ticker,
        "by_right": by_right,
        "production_weight": PRODUCTION_WEIGHT,
    }
