"""DPIM V2.0 暗池逐笔方向：按需 / 盘后影子分类。观察用，0 票，PRODUCTION_WEIGHT = 0.0。

不改实时录制、不改看板、不改正式权重。报价必须严格早于成交，年龄 ≤ 1500 ms；
缺时戳、等时、未来、陈旧、锁盘、交叉、特殊条件、盘后一律不认证方向。
缺历史数据标未知，不强行给买卖。不构成投资建议。
"""
from __future__ import annotations

import os
import threading
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np
import pandas as pd

from quant_lab import alpaca_data as ad

PRODUCTION_WEIGHT = 0.0
SHADOW_FLAG = "SQRC_DPIM_SHADOW"
SIP_LAG_S = 15 * 60
SHADOW_MAX_AGE_MS = 1500.0  # #401：成交前 1.5 秒内的报价


QUOTE_FETCH_LOOKBACK_S = 2.5  # 大于 1.5 秒认证窗，过期报价才能判 stale 而不是缺报价


def shadow_enabled() -> bool:
    return os.environ.get(SHADOW_FLAG, "").strip() in ("1", "true", "TRUE", "yes", "on")


def dark_budget_kind():
    """Mark subsequent Alpaca pages as dark_backfill. Never consume the live share."""
    try:
        from quant_lab.alpaca_rate_budget import KIND_DARK_BACKFILL, using_kind
        return using_kind(KIND_DARK_BACKFILL)
    except ImportError:
        from contextlib import nullcontext
        return nullcontext()


def acquire_dark_budget() -> None:
    """Pace one page. With #459, `_get` already acquires under using_kind(dark_backfill)."""
    try:
        import quant_lab.alpaca_rate_budget  # noqa: F401
        return
    except ImportError:
        pass
    time.sleep(0.65)


def sip_history_ready(trade_ns: int | None, now_ns: int | None = None) -> bool:
    if trade_ns is None:
        return False
    now_ns = int(time.time_ns() if now_ns is None else now_ns)
    return int(trade_ns) <= now_ns - SIP_LAG_S * 1_000_000_000
TICK_LOOKBACK_S = 300.0
CACHE_VERSION = "dpim-v2-causal-1"
REGULAR_OPEN = (9, 30)
REGULAR_CLOSE = (16, 0)
CONSERVATIVE_CONDITIONS = frozenset({"", "@"})
# 仓库已核对过的条件码含义；未列入的特殊码只标 SPECIAL，不猜 VWAP/PRP/BLOCK。
DELAYED_CODES = frozenset({"Z", "L", "U"})  # live_tape.DARK_LATE_CODES 中的迟报 / 乱序
PRP_CODES = frozenset({"P"})  # Prior Reference Price
VWAP_CODES = frozenset({"W"})  # 均价成交
BLOCK_CODES = frozenset({"7", "V"})  # 组合 / contingent
VOID_UPDATES = frozenset({"canceled", "cancelled", "incorrect", "corrected"})
# DPVWAP 价格准入：均价、衍生定价、事先定价不进成本；组合 7/V 价格仍可进成本。
DPVWAP_EXCLUDE = frozenset({"W", "4", "P"})
NY = ad.NY

POSITION_ZH = {
    "ASK": "卖一价",
    "BID": "买一价",
    "NEAR_ASK": "靠近卖一",
    "NEAR_BID": "靠近买一",
    "MID": "中间价",
    "ABOVE_ASK": "超价差",
    "BELOW_BID": "超价差",
    "INVALID": "报价无效",
    "NO_QUOTE_OR_INVALID": "无报价",
}
FRONT_ZH = {"BUY": "主买倾向", "SELL": "主卖倾向", "MID": "中间价成交", "?": "方向未知"}

REASON_ZH = {
    "missing_quote": "无报价",
    "missing_quote_ts": "无报价时间",
    "missing_trade_ts": "无成交时间",
    "equal_time": "报价与成交同时",
    "future_quote": "未来报价",
    "stale_quote": "报价过旧",
    "locked": "锁盘",
    "crossed": "交叉盘",
    "invalid_quote": "报价无效",
    "outside_spread": "超出买卖价",
    "mid": "中间价",
    "no_prior": "无前序成交",
    "zero_tick": "同价无方向",
    "after_hours": "盘后",
    "premarket": "盘前",
    "special_condition": "特殊成交",
    "cancel_correct": "作废或更正",
    "cross_session": "跨时段",
    "incomplete_sequence": "前序序列不完整",
    "invalid_price": "价格无效",
    "report_time_only": "只有报告时刻",
}


def D(x) -> Decimal | None:
    if x is None or x == "":
        return None
    try:
        v = Decimal(str(x))
    except (InvalidOperation, ValueError, TypeError):
        return None
    if not v.is_finite():
        return None
    return v


def to_ns(value) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int,)):
        return int(value)
    if isinstance(value, float):
        if value != value:
            return None
        return int(value)
    try:
        ts = pd.Timestamp(value)
    except Exception:  # noqa: BLE001
        return None
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return int(ts.tz_convert("UTC").value)


def price_key(price) -> str:
    v = D(price)
    return "" if v is None else format(v, "f")


def cache_key(kind: str, symbol: str, exact_trade_ns: int, lookback, price, time_basis: str) -> str:
    return "|".join([
        CACHE_VERSION, str(kind), str(symbol).upper(), str(int(exact_trade_ns)),
        str(lookback), price_key(price), str(time_basis or "unknown"),
    ])


class DpimCache:
    """Per exact trade. Never reuse across different ns or target prices."""

    def __init__(self):
        self._lock = threading.Lock()
        self._data: dict[str, dict] = {}
        self.hits = 0
        self.misses = 0

    def get(self, kind, symbol, exact_trade_ns, lookback, price, time_basis):
        k = cache_key(kind, symbol, exact_trade_ns, lookback, price, time_basis)
        with self._lock:
            got = self._data.get(k)
            if got is None:
                self.misses += 1
                return None
            self.hits += 1
            return dict(got)

    def put(self, kind, symbol, exact_trade_ns, lookback, price, time_basis, value: dict) -> None:
        k = cache_key(kind, symbol, exact_trade_ns, lookback, price, time_basis)
        with self._lock:
            self._data[k] = dict(value)


def condition_codes(raw) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        text = raw.replace(",", " ").replace("|", " ")
        parts = [p.strip() for p in text.split() if p.strip()]
        if not parts and raw.strip() == "":
            return []
        if len(parts) == 1 and len(parts[0]) > 1 and parts[0] != "@":
            # archive stores concatenated codes like "@7"
            token = parts[0]
            out = []
            i = 0
            while i < len(token):
                if token[i] == "@":
                    out.append("@")
                    i += 1
                else:
                    out.append(token[i])
                    i += 1
            return out
        return parts
    try:
        return [str(c).strip() for c in raw if str(c).strip() != ""]
    except TypeError:
        return []


def conservative_condition(codes: list[str]) -> bool:
    cleaned = [c for c in codes if c]
    if not cleaned:
        return True
    return all(c in CONSERVATIVE_CONDITIONS for c in cleaned)


def delayed_only_condition(codes: list[str]) -> bool:
    extra = [c for c in codes if c and c not in CONSERVATIVE_CONDITIONS]
    return bool(extra) and all(c in DELAYED_CODES for c in extra)


def trade_attributes(*, codes, position, status, session, delayed=False, bid=None, ask=None) -> list[str]:
    attrs = []
    extra = [c for c in codes if c and c not in CONSERVATIVE_CONDITIONS]
    if delayed or any(c in DELAYED_CODES for c in extra) or delayed_only_condition(codes):
        attrs.append("DELAYED")
    if any(c in VWAP_CODES for c in extra):
        attrs.append("VWAP")
    if any(c in PRP_CODES for c in extra):
        attrs.append("PRP")
    if any(c in BLOCK_CODES for c in extra):
        attrs.append("BLOCK")
    known = DELAYED_CODES | VWAP_CODES | PRP_CODES | BLOCK_CODES
    if any(c not in known for c in extra):
        attrs.append("SPECIAL")
    elif extra and not delayed_only_condition(codes) and not any(a in attrs for a in ("VWAP", "PRP", "BLOCK")):
        attrs.append("SPECIAL")
    if position in ("ABOVE_ASK", "BELOW_BID"):
        attrs.append("OUTSIDE")
    if bid is None or ask is None or position == "NO_QUOTE_OR_INVALID":
        attrs.append("NO QUOTE")
    reasons = set((status or {}).get("reasons") or [])
    if "stale_quote" in reasons:
        attrs.append("STALE")
    if session in ("after_hours", "overnight", "premarket"):
        attrs.append("AFTER HOURS")
    # unique, stable order
    order = ["SPECIAL", "DELAYED", "VWAP", "PRP", "OUTSIDE", "NO QUOTE", "STALE", "AFTER HOURS", "BLOCK"]
    return [name for name in order if name in attrs]


def price_admitted_for_dpvwap(codes, price) -> bool:
    px = D(price)
    if px is None or px <= 0:
        return False
    extra = {c for c in codes if c and c not in CONSERVATIVE_CONDITIONS}
    return not bool(extra & DPVWAP_EXCLUDE)


def session_of(trade_ns: int | None, when: str | None = None) -> str:
    """Session from the print timestamp in America/New_York. A stored when-tag is fallback only."""
    if trade_ns is not None:
        try:
            from quant_lab.dark_quote_label import session_from_ns
            got = session_from_ns(int(trade_ns))
            if got != "unknown":
                return got
        except Exception:  # noqa: BLE001
            ts = pd.Timestamp(int(trade_ns), tz="UTC").tz_convert(NY)
            hm = (ts.hour, ts.minute)
            if hm < (4, 0):
                return "overnight"
            if hm < REGULAR_OPEN:
                return "premarket"
            if hm < REGULAR_CLOSE:
                return "regular"
            if hm < (20, 0):
                return "after_hours"
            return "overnight"
    label = str(when or "").strip()
    if label == "盘后":
        return "after_hours"
    if label == "夜盘":
        return "overnight"
    if label == "盘前":
        return "premarket"
    if label in ("盘中", ""):
        return "regular" if label == "盘中" else "unknown"
    return "unknown"


def quote_position(price, bid, ask) -> str:
    p, b, a = D(price), D(bid), D(ask)
    if p is None or p <= 0:
        return "NO_QUOTE_OR_INVALID"
    if b is None or a is None:
        return "NO_QUOTE_OR_INVALID"
    if b <= 0 or a <= b:
        return "INVALID"
    if p > a:
        return "ABOVE_ASK"
    if p < b:
        return "BELOW_BID"
    if p == a:
        return "ASK"
    if p == b:
        return "BID"
    if (p * 2) == (a + b):
        return "MID"
    return "NEAR_ASK" if (p * 2) > (a + b) else "NEAR_BID"


def _quote_fields(q: dict | None) -> tuple:
    if not q:
        return None, None, None, None, None
    bid = q.get("bp", q.get("bid"))
    ask = q.get("ap", q.get("ask"))
    ts = q.get("t", q.get("quote_ts"))
    bs = q.get("bs", q.get("bid_size"))
    az = q.get("as", q.get("ask_size"))
    return bid, ask, ts, bs, az


def latest_prior_quote_linear(quotes: list[dict], trade_ns: int) -> dict | None:
    """Reference scan. Same tie rule as QuoteIndex: equal timestamps keep the earliest list item."""
    best = None
    best_ns = None
    for q in quotes or []:
        qn = to_ns(q.get("t", q.get("quote_ts")))
        if qn is None or qn >= trade_ns:
            continue
        if best_ns is None or qn > best_ns:
            best, best_ns = q, qn
    return best


class QuoteIndex:
    """Parse each quote timestamp once. Lookup is searchsorted, not a per-print scan."""

    def __init__(self, quotes: list[dict] | None):
        self.quotes = list(quotes or [])
        parsed = []
        keep = []
        for i, q in enumerate(self.quotes):
            ns = to_ns(q.get("t", q.get("quote_ts")))
            if ns is None:
                continue
            parsed.append(int(ns))
            keep.append(i)
        ns_arr = np.asarray(parsed, dtype=np.int64)
        idx_arr = np.asarray(keep, dtype=np.int64)
        if len(ns_arr) and np.any(ns_arr[1:] < ns_arr[:-1]):
            order = np.argsort(ns_arr, kind="stable")
            ns_arr = ns_arr[order]
            idx_arr = idx_arr[order]
        self.ns = ns_arr
        self.idx = idx_arr

    def latest_before(self, trade_ns: int) -> dict | None:
        if trade_ns is None or len(self.ns) == 0:
            return None
        pos = int(np.searchsorted(self.ns, int(trade_ns), side="left")) - 1
        if pos < 0:
            return None
        best_ns = int(self.ns[pos])
        best_i = int(self.idx[pos])
        j = pos - 1
        while j >= 0 and int(self.ns[j]) == best_ns:
            if int(self.idx[j]) < best_i:
                best_i = int(self.idx[j])
            j -= 1
        return self.quotes[best_i]


def latest_prior_quote(quotes, trade_ns: int) -> dict | None:
    """Latest quote with quote_ts < trade_ns. Does not skip locked/crossed to favour a side."""
    if isinstance(quotes, QuoteIndex):
        return quotes.latest_before(trade_ns)
    return QuoteIndex(quotes).latest_before(trade_ns)


def causal_quote_status(trade_ns, quote_ts, bid, ask, max_age_ms: float = SHADOW_MAX_AGE_MS) -> dict:
    reasons = []
    qn = to_ns(quote_ts)
    if trade_ns is None:
        reasons.append("missing_trade_ts")
    if bid is None or ask is None:
        reasons.append("missing_quote")
    if qn is None:
        reasons.append("missing_quote_ts")
    b, a = D(bid), D(ask)
    if b is not None and a is not None:
        if b <= 0 or a <= 0:
            reasons.append("invalid_quote")
        elif a == b:
            reasons.append("locked")
        elif a < b:
            reasons.append("crossed")
    age_ms = None
    if trade_ns is not None and qn is not None:
        if qn > trade_ns:
            reasons.append("future_quote")
        elif qn == trade_ns:
            reasons.append("equal_time")
        else:
            age_ms = (int(trade_ns) - int(qn)) / 1_000_000.0
            if age_ms > float(max_age_ms):
                reasons.append("stale_quote")
    ok = not reasons and age_ms is not None and 0 < age_ms <= float(max_age_ms)
    return {"ok": ok, "age_ms": age_ms, "quote_ns": qn, "reasons": reasons}


def _eligible_prior_trade(tr: dict) -> bool:
    update = str(tr.get("u") or tr.get("update") or "").strip().lower()
    if update in VOID_UPDATES:
        return False
    codes = condition_codes(tr.get("c") or tr.get("conditions") or [])
    if not conservative_condition(codes):
        return False
    px = D(tr.get("p", tr.get("price")))
    return px is not None and px > 0


def nearest_distinct_prior_trade(trades: list[dict], trade_ns: int, price, lookback_s: float = TICK_LOOKBACK_S,
                                 session: str = "regular") -> dict:
    """Same symbol, regular session, trusted order, ordinary prints, within lookback. Zero-tick walks back."""
    target = D(price)
    if trade_ns is None or target is None:
        return {"prev": None, "prev_ns": None, "reason": "missing_trade_ts", "complete": False}
    start_ns = int(trade_ns) - int(float(lookback_s) * 1_000_000_000)
    ordered = []
    saw_any = False
    for tr in trades or []:
        ns = to_ns(tr.get("t", tr.get("ns", tr.get("trade_ts"))))
        if ns is None:
            continue
        if ns >= trade_ns:
            continue
        saw_any = True
        if ns < start_ns:
            continue
        if session_of(ns) != "regular" or session != "regular":
            continue
        if not _eligible_prior_trade(tr):
            continue
        ordered.append((ns, D(tr.get("p", tr.get("price")))))
    ordered.sort(key=lambda x: x[0])
    prev = None
    prev_ns = None
    for ns, px in ordered:
        if px != target:
            prev, prev_ns = px, ns
    if prev is None:
        reason = "no_prior" if not ordered else "zero_tick"
        return {"prev": None, "prev_ns": None, "reason": reason, "complete": bool(ordered) or not saw_any}
    return {"prev": prev, "prev_ns": prev_ns, "reason": "", "complete": True}


def classify_print(*, price, bid=None, ask=None, trade_ns=None, quote_ts=None, conditions=None,
                   when=None, void=False, update=None, prev_trades=None, prev_price=None, prev_ns=None,
                   sequence_complete: bool | None = None, max_age_ms: float = SHADOW_MAX_AGE_MS,
                   delayed=False, report_only=False) -> dict:
    """V2.0 A/B/C/U/X. Position is independent of quality. C keeps side=0."""
    reasons: list[str] = []
    position = quote_position(price, bid, ask)
    codes = condition_codes(conditions)
    sess = session_of(trade_ns, when)
    status = causal_quote_status(trade_ns, quote_ts, bid, ask, max_age_ms=max_age_ms)
    reasons.extend(status["reasons"])

    update_s = str(update or "").strip().lower()
    excluded = bool(void or update_s in VOID_UPDATES)
    if excluded:
        reasons.append("cancel_correct")
    delayed_flag = bool(delayed or any(c in DELAYED_CODES for c in codes))
    special = (not conservative_condition(codes)) and (not delayed_only_condition(codes))
    if special:
        reasons.append("special_condition")
    if report_only:
        reasons.append("report_time_only")
    if sess == "after_hours":
        reasons.append("after_hours")
    elif sess == "premarket":
        reasons.append("premarket")
    elif sess == "overnight":
        reasons.append("after_hours")
    elif sess == "unknown" or trade_ns is None:
        reasons.append("missing_trade_ts")

    grade, side, tick_side = "U", 0, 0
    tick_ref = 0
    tick_mark = "—"
    gate = False
    if excluded:
        grade = "U"
    elif position in ("ABOVE_ASK", "BELOW_BID"):
        grade = "X"
        reasons.append("outside_spread")
    else:
        causal_ok = bool(status["ok"])
        valid_trade = D(price) is not None and D(price) > 0
        regular = sess == "regular"
        # 迟报但已有因果报价时，可保留方向候选并另附 DELAYED；只知道报告时刻则拒判。
        cond_ok = conservative_condition(codes) or delayed_only_condition(codes)
        gate = causal_ok and valid_trade and regular and cond_ok and not report_only and trade_ns is not None
        if position in ("ASK", "BID") and gate:
            grade, side = "A", (1 if position == "ASK" else -1)
        elif position in ("NEAR_ASK", "NEAR_BID") and gate:
            grade, side = "B", (1 if position == "NEAR_ASK" else -1)
        elif position == "MID":
            reasons.append("mid")
            if gate:
                prev_info = None
                if prev_trades is not None:
                    prev_info = nearest_distinct_prior_trade(prev_trades, int(trade_ns), price)
                elif prev_price is not None and prev_ns is not None and sequence_complete:
                    gap = (int(trade_ns) - int(prev_ns)) / 1e9
                    if 0 < gap <= TICK_LOOKBACK_S and session_of(int(prev_ns)) == "regular":
                        if D(prev_price) != D(price):
                            prev_info = {"prev": D(prev_price), "prev_ns": int(prev_ns), "reason": "", "complete": True}
                        else:
                            prev_info = {"prev": None, "prev_ns": None, "reason": "zero_tick", "complete": True}
                    else:
                        prev_info = {"prev": None, "prev_ns": None, "reason": "no_prior", "complete": False}
                else:
                    prev_info = {"prev": None, "prev_ns": None, "reason": "incomplete_sequence", "complete": False}
                if prev_info and prev_info.get("prev") is not None:
                    tick_side = 1 if D(price) > prev_info["prev"] else -1
                    tick_ref = tick_side
                    tick_mark = "↑" if tick_side == 1 else "↓"
                    grade = "C"
                else:
                    grade = "U"
                    reasons.append((prev_info or {}).get("reason") or "no_prior")
            else:
                grade = "U"
        elif position in ("NO_QUOTE_OR_INVALID", "INVALID"):
            if "missing_quote" not in reasons and position == "INVALID":
                if "locked" not in reasons and "crossed" not in reasons:
                    reasons.append("invalid_quote")

    seen = set()
    uniq = []
    for r in reasons:
        if r and r not in seen:
            seen.add(r)
            uniq.append(r)
    certified = grade in ("A", "B") and not excluded
    side_i = int(side if certified else 0)
    reliable_mid = position == "MID" and gate and not excluded
    if excluded:
        front = ""
    elif certified and side_i == 1:
        front = "BUY"
    elif certified and side_i == -1:
        front = "SELL"
    elif reliable_mid:
        front = "MID"
    else:
        front = "?"
    mark = POSITION_ZH.get(position, "")
    if "outside_spread" in uniq:
        mark = "超价差"
    attrs = trade_attributes(codes=codes, position=position, status=status, session=sess,
                             delayed=delayed_flag, bid=bid, ask=ask)
    return {
        "grade": grade,
        "side": side_i,
        "tick_side": int(tick_side),
        "tick_ref": int(tick_ref),
        "tick_mark": tick_mark if front == "MID" else "",
        "position": position,
        "position_zh": mark,
        "front": front,
        "front_zh": FRONT_ZH.get(front, ""),
        "reason": ",".join(uniq),
        "reason_zh": " / ".join(REASON_ZH.get(r, r) for r in uniq) if uniq else "",
        "quote_age_ms": status["age_ms"],
        "causal_ok": bool(status["ok"]),
        "session": sess,
        "certified": certified,
        "strict": grade == "A" and certified,
        "excluded": excluded,
        "attributes": attrs,
        "weight": PRODUCTION_WEIGHT,
    }


def classify_row(row: dict, *, quotes=None, trades=None) -> dict:
    bid, ask = row.get("bid"), row.get("ask")
    q = row.get("q")
    if (bid is None or ask is None) and isinstance(q, (list, tuple)) and len(q) >= 2:
        bid, ask = q[0], q[1]
    trade_ns = row.get("ns")
    if trade_ns is None:
        trade_ns = to_ns(row.get("at") or row.get("provider_trade_ts") or row.get("t"))
    quote_ts = row.get("quote_ts")
    if quotes is not None and trade_ns is not None:
        picked = latest_prior_quote(quotes, int(trade_ns))
        if picked is not None:
            bid, ask, quote_ts, _, _ = _quote_fields(picked)
        elif quote_ts is None and (bid is None or ask is None):
            pass
    return classify_print(
        price=row.get("price"),
        bid=bid,
        ask=ask,
        trade_ns=None if trade_ns is None else int(trade_ns),
        quote_ts=quote_ts,
        conditions=row.get("conditions") or row.get("codes") or row.get("条件码"),
        when=row.get("when") or row.get("时段"),
        void=bool(row.get("void") or row.get("作废") in ("是", True, "true", "1")),
        update=row.get("u") or row.get("update"),
        prev_trades=trades,
        prev_price=row.get("prev") if row.get("prev") is not None else row.get("prev_price"),
        prev_ns=row.get("prev_ns"),
        sequence_complete=bool(row.get("sequence_complete")),
        delayed=bool(row.get("is_delayed") or row.get("delayed")),
        report_only=bool(row.get("report_only") or (row.get("trade_time_basis") == "report")),
    )


def attach_dpim(row: dict, **kw) -> dict:
    got = classify_row(row, **kw)
    row["dpim"] = {
        "grade": got["grade"],
        "side": got["side"],
        "position": got["position"],
        "reason": got["reason"],
        "reason_zh": got["reason_zh"],
        "tick_side": got["tick_side"],
        "tick_ref": got["tick_ref"],
        "quote_age_ms": got["quote_age_ms"],
        "certified": got["certified"],
        "front": got["front"],
        "front_zh": got["front_zh"],
        "position_zh": got["position_zh"],
        "session": got["session"],
        "strict": got["strict"],
        "excluded": got["excluded"],
        "attributes": got["attributes"],
        "tick_mark": got["tick_mark"],
    }
    return got


def _iso_ns(ns: int) -> str:
    t = pd.Timestamp(int(ns), tz="UTC")
    return t.strftime("%Y-%m-%dT%H:%M:%S.") + f"{t.microsecond * 1000 + t.nanosecond:09d}Z"


def fetch_quotes_window(symbol: str, start_ns: int, end_ns: int, session=None) -> list[dict]:
    params = {"start": _iso_ns(start_ns), "end": _iso_ns(end_ns), "limit": 10000, "feed": "sip"}
    out = []
    with dark_budget_kind():
        for page in ad._paged(f"{ad.BASE}/{symbol}/quotes", params, "quotes", session):
            acquire_dark_budget()
            for q in page or []:
                out.append(q)
    return out


def fetch_trades_window(symbol: str, start_ns: int, end_ns: int, session=None) -> list[dict]:
    params = {"start": _iso_ns(start_ns), "end": _iso_ns(end_ns), "limit": 10000, "feed": "sip"}
    out = []
    with dark_budget_kind():
        for page in ad._paged(f"{ad.BASE}/{symbol}/trades", params, "trades", session):
            acquire_dark_budget()
            for tr in page or []:
                out.append(tr)
    return out


def resolve_prints(prints: list[dict], *, session=None, allow_network: bool = False,
                   cache: DpimCache | None = None, quotes_by_symbol: dict | None = None,
                   trades_by_symbol: dict | None = None) -> list[dict]:
    """Classify each print. Network only when allow_network and keys exist. Never invents a side."""
    cache = cache or DpimCache()
    quotes_by_symbol = dict(quotes_by_symbol or {})
    trades_by_symbol = dict(trades_by_symbol or {})
    by_sym: dict[str, list[dict]] = {}
    for p in prints:
        by_sym.setdefault(str(p.get("ticker") or p.get("symbol") or p.get("代码") or "").upper(), []).append(p)

    if allow_network and ad.has_keys():
        for symbol, rows in by_sym.items():
            if not symbol:
                continue
            nss = [int(r["ns"]) for r in rows if r.get("ns") is not None]
            if not nss:
                continue
            q_start = min(nss) - int(QUOTE_FETCH_LOOKBACK_S * 1_000_000_000)
            t_start = min(nss) - int(TICK_LOOKBACK_S * 1_000_000_000)
            end = max(nss)
            if symbol not in quotes_by_symbol:
                quotes_by_symbol[symbol] = fetch_quotes_window(symbol, q_start, end, session)
            if symbol not in trades_by_symbol:
                trades_by_symbol[symbol] = fetch_trades_window(symbol, t_start, end + 1, session)

    out = []
    for p in prints:
        row = dict(p)
        symbol = str(row.get("ticker") or row.get("symbol") or row.get("代码") or "").upper()
        ns = row.get("ns")
        time_basis = row.get("trade_time_basis") or "unknown"
        quotes = quotes_by_symbol.get(symbol)
        trades = trades_by_symbol.get(symbol)
        cached = None
        if ns is not None:
            cached = cache.get("resolve", symbol, int(ns), SHADOW_MAX_AGE_MS, row.get("price"), time_basis)
        if cached is not None:
            row["dpim"] = cached
            out.append(row)
            continue
        got = classify_row(row, quotes=quotes, trades=trades)
        payload = {
            "grade": got["grade"], "side": got["side"], "position": got["position"],
            "reason": got["reason"], "reason_zh": got["reason_zh"],
            "tick_side": got["tick_side"], "tick_ref": got["tick_ref"],
            "quote_age_ms": got["quote_age_ms"], "certified": got["certified"],
            "front": got["front"], "front_zh": got["front_zh"],
            "position_zh": got["position_zh"], "session": got["session"],
            "strict": got["strict"], "excluded": got["excluded"],
            "attributes": got["attributes"], "tick_mark": got["tick_mark"],
        }
        row["dpim"] = payload
        if ns is not None:
            cache.put("resolve", symbol, int(ns), SHADOW_MAX_AGE_MS, row.get("price"), time_basis, payload)
        out.append(row)
    return out


def probe_historical_api(symbol: str = "SPY") -> str:
    """Report whether historical SIP trades/quotes are reachable. Never prints secrets or raw ticks."""
    lines = ["Alpaca SIP 历史接口探测（只报权限、时间字段和分页，不输出逐笔）"]
    if not ad.has_keys():
        lines.append("权限：本环境没有 APCA_API_KEY_ID / APCA_API_SECRET_KEY，未能实测。")
        lines.append("时间语义：未验证。供应商若只给事件时刻，trade_time_basis 记 unknown。")
        lines.append("分页：未验证。")
        return "\n".join(lines) + "\n"
    end = pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=20)
    start = end - pd.Timedelta(minutes=2)
    try:
        trades = fetch_trades_window(symbol, int(start.value), int(end.value))
        quotes = fetch_quotes_window(symbol, int(start.value), int(end.value))
    except Exception as exc:  # noqa: BLE001
        lines.append(f"权限：请求失败 {type(exc).__name__}")
        return "\n".join(lines) + "\n"
    t_keys = sorted({k for row in trades[:1] for k in row})
    q_keys = sorted({k for row in quotes[:1] for k in row})
    lines.append("权限：历史 trades / quotes 请求成功（feed=sip）。")
    lines.append("成交字段：" + (",".join(t_keys) if t_keys else "无样本"))
    lines.append("报价字段：" + (",".join(q_keys) if q_keys else "无样本"))
    lines.append("时间语义：使用返回的 t；未另证实际撮合时刻，trade_time_basis=unknown。")
    lines.append(f"分页：本窗口成交 {len(trades)} 条、报价 {len(quotes)} 条（已跟随 next_page_token）。")
    lines.append("原始逐笔不写入公开库。")
    return "\n".join(lines) + "\n"


def load_archive_csv(path: Path) -> list[dict]:
    import csv
    rows = []
    with Path(path).open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for raw in reader:
            day = str(raw.get("日期") or "")[:10]
            clock = str(raw.get("时间") or "")
            ns = None
            if day and clock:
                try:
                    ts = pd.Timestamp(f"{day} {clock}", tz=NY)
                    ns = int(ts.tz_convert("UTC").value)
                except Exception:  # noqa: BLE001
                    ns = None
            price = raw.get("价格")
            size = raw.get("股数")
            money = raw.get("成交额")
            try:
                money_f = float(money) if money not in (None, "") else (float(price) * float(size))
            except (TypeError, ValueError):
                money_f = 0.0
            rows.append({
                "日期": day,
                "时间": clock,
                "代码": raw.get("代码"),
                "ticker": raw.get("代码"),
                "时段": raw.get("时段"),
                "when": "" if raw.get("时段") == "盘中" else (raw.get("时段") or ""),
                "价格": price,
                "price": price,
                "size": size,
                "money": money_f,
                "条件码": raw.get("条件码"),
                "conditions": raw.get("条件码"),
                "作废": raw.get("作废"),
                "bid": raw.get("买价") or None,
                "ask": raw.get("卖价") or None,
                "推断方向": raw.get("推断方向"),
                "方向来源": raw.get("方向来源"),
                "ns": ns,
                "quote_ts": raw.get("quote_ts") or None,
                "provider_trade_ts": raw.get("provider_trade_ts") or None,
                "trade_time_basis": raw.get("trade_time_basis") or "unknown",
                "prev_price": raw.get("prev_price") or None,
                "prev_ns": to_ns(raw.get("prev_trade_ts")) if raw.get("prev_trade_ts") else None,
            })
    return rows
