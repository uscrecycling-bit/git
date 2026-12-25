
"""实时大单窗口：英文期权单格式、四档方向、Net Call / Net Put 潮汐、每日资金记录、Top 5。

只做展示层计算，不改任何研究模块。输入是 live_tape.slim_order 的结果（带逐腿 moneyness、spread、报价位置）。
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

WIDE = 0.15
FLIP_MAX_DEV = 0.25  # Gamma Flip 离现价超过 25% 视为不可信（例如 QQQ 350 vs 现价 681）
HISTORY_KEEP = 60
HISTORY_SHOW = 20
WRITE_EVERY = 30.0

INDEX_NOISE = frozenset({"SPX", "SPXW", "VIX", "VIXW", "NDX", "NDXP", "RUT", "RUTW", "XSP"})
NEUTRAL_WORDS = ("STRADDLE", "STRANGLE", "CONDOR", "BUTTERFLY", "CALENDAR", "IRON")
STRATEGY_EN = {
    "Vertical Call Spread": "Call Spread", "Vertical Put Spread": "Put Spread",
    "Straddle or Synthetic": "Straddle / Synthetic", "Strangle or Risk Reversal": "Strangle / Risk Reversal",
    "Synthetic": "Synthetic Stock", "Box (financing)": "Box Spread",
    "Roll / Straddle Calendar": "Straddle Roll", "Combo leg (others not seen)": "Combo Leg",
}


def _text(o: dict) -> str:
    return " ".join(str(o.get(k) or "") for k in ("name", "name_en", "ocim_structure")).upper()


def is_box(o: dict) -> bool:
    if o.get("is_box_spread"):
        return True
    t = _text(o)
    return "BOX" in t or "箱式" in t or "借贷" in t


def direction_tier(o: dict) -> str:
    """四档：bull / bear / neut（中性策略）/ unk（方向不明，页面打 ?）。"""
    if is_box(o):
        return "unk"
    side = o.get("side")
    if side == "bull":
        return "bull"
    if side == "bear":
        return "bear"
    lean = str(o.get("lean") or "")
    text = _text(o)
    if side == "pin" or lean in ("Neutral", "Long vol", "Short vol", "Pin at middle", "Away from middle"):
        return "neut"
    if o.get("multi") and any(w in text for w in NEUTRAL_WORDS) and side not in ("mid", "unk") and lean not in ("Unclear", ""):
        return "neut"
    return "unk"


TIER_BADGE = {"bull": "BULL", "bear": "BEAR", "neut": "NEUT", "unk": "?"}


def usd(v) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return ""
    a = abs(v)
    sign = "-" if v < 0 else ""
    if a >= 1e9:
        return sign + "$" + format(a / 1e9, ".2f") + "B"
    if a >= 1e6:
        return sign + "$" + format(a / 1e6, ".1f") + "M"
    if a >= 1e3:
        return sign + "$" + format(a / 1e3, ".0f") + "K"
    return sign + "$" + format(a, ".0f")


def _md(exp) -> str:
    exp = str(exp or "")
    return exp[5:7] + "/" + exp[8:10] if len(exp) >= 10 else exp


def _k(strike) -> str:
    try:
        return format(float(strike), "g")
    except (TypeError, ValueError):
        return str(strike)


def contract_en(o: dict) -> str:
    legs = o.get("legs") or []
    t = str(o.get("ticker") or "")
    if not legs:
        return t
    if not o.get("multi") or len(legs) == 1:
        l = legs[0]
        return t + " " + _md(l.get("exp")) + " " + _k(l.get("strike")) + str(l.get("right") or "")
    same = all(l.get("exp") == legs[0].get("exp") for l in legs)
    parts = [("" if same else _md(l.get("exp")) + " ") + _k(l.get("strike")) + str(l.get("right") or "") for l in legs[:4]]
    head = (t + " " + _md(legs[0].get("exp")) + " ") if same else (t + " ")
    return head + " / ".join(parts) + (" …" if len(legs) > 4 else "")


def strategy_en(o: dict) -> str:
    if not o.get("multi"):
        return ""
    raw = str(o.get("name_en") or o.get("name") or "")
    if raw in STRATEGY_EN:
        name = STRATEGY_EN[raw]
    elif raw and not re.search(r"[\u4e00-\u9fff]", raw) and raw not in ("Call", "Put"):
        name = raw.replace("_", " ").title() if raw.isupper() else raw
    else:
        name = ""
    lean = str(o.get("lean") or "")
    if name in ("Call Spread", "Put Spread") and lean in ("Bullish", "Bearish"):
        name = ("Bull " if lean == "Bullish" else "Bear ") + name
    return name


_EXEC = [("SWEEP", "SWEEP"), ("BLOCK", "BLOCK"), ("SPLIT", "SPLIT"), ("FLOOR", "FLOOR"), ("CROSS", "CROSS")]


def execution_tags(o: dict) -> list[str]:
    legs = o.get("legs") or []
    text = " ".join([str(o.get("tag") or ""), str(o.get("how") or ""), *[str(x) for x in o.get("cond_tags") or []],
                     *[str(l.get("how") or "") for l in legs], *[str(x) for l in legs for x in (l.get("cond_tags") or [])]]).upper()
    out = [lab for key, lab in _EXEC if key in text]
    if legs and not o.get("multi"):
        l = legs[0]
        qp, at = str(l.get("quote_pos") or ""), str(l.get("at") or "")
        pos = ""
        if qp == "靠近卖价":
            pos = "Ask" if at == "ASK" else "Near Ask"
        elif qp == "靠近买价":
            pos = "Bid" if at == "BID" else "Near Bid"
        elif qp == "高过卖价":
            pos = "Ask"
        elif qp == "低于买价":
            pos = "Bid"
        elif qp == "中间":
            pos = "Mid"
        elif at in ("ASK", "BID", "MID"):
            pos = {"ASK": "Ask", "BID": "Bid", "MID": "Mid"}[at]
        if pos:
            out.append(pos)
    return out


def moneyness_tag(o: dict) -> str:
    legs = o.get("legs") or []
    if not legs:
        return ""
    l = legs[0] if len(legs) == 1 else max(legs, key=lambda x: x.get("money") or 0)
    lab = str(l.get("moneyness_label") or "")
    if lab:
        return lab
    m = str(l.get("moneyness") or "")
    return m if m in ("ATM", "OTM", "ITM") else ""


def context_tags(o: dict) -> list[str]:
    tags = []
    m = moneyness_tag(o)
    if m:
        tags.append(m)
    if o.get("vol_gt_oi"):
        tags.append("Vol>OI")
    if o.get("confirmed_opening") or o.get("all_opening_legs"):
        tags.append("Opening")
    if o.get("multi"):
        s = strategy_en(o)
        tags.append("Multi-leg" + (" · " + s if s else ""))
    rc = int(o.get("repeat_count") or 0)
    if rc >= 2:
        arrow = {"up": " ↑", "down": " ↓"}.get(o.get("repeat_trend") or "", "")
        tags.append("Repeat x" + str(rc) + arrow)
    sp = o.get("spread_pct")
    if o.get("wide_spread") and sp is not None:
        tags.append("Wide Spread (" + format(float(sp) * 100, ".0f") + "%)")
    if o.get("quote_source") == "ewma_fallback" or "ewma_fallback" in (o.get("quote_sources") or []):
        tags.append("EWMA")
    if is_box(o) and not any("Box Spread" in t for t in tags):
        tags.append("Box Spread")
    return tags


def flow_view(o: dict) -> dict:
    tier = direction_tier(o)
    ex, tg = execution_tags(o), context_tags(o)
    parts = [contract_en(o), usd(o.get("money")), *ex, *tg]
    return {"tier": tier, "badge": TIER_BADGE[tier], "contract": contract_en(o), "amount": usd(o.get("money")),
            "line": " · ".join(p for p in parts if p), "exec": ex, "tags": tg, "strategy": strategy_en(o)}


def _minutes(t) -> int | None:
    try:
        h, m = str(t).split(":")[:2]
        return int(h) * 60 + int(m)
    except (TypeError, ValueError):
        return None


def is_otm(o: dict) -> bool:
    legs = o.get("legs") or []
    if not legs:
        return False
    l = legs[0] if len(legs) == 1 else max(legs, key=lambda x: x.get("money") or 0)
    return str(l.get("moneyness") or "") == "OTM" or str(l.get("moneyness_label") or "").startswith("OTM")


def flow_eligible(o: dict) -> bool:
    """剔除箱式借贷、宽价差（>15%）和方向不明 / 中性 / 未判定的单。"""
    if is_box(o):
        return False
    sp = o.get("spread_pct")
    if o.get("wide_spread") or (sp is not None and float(sp) > WIDE):
        return False
    return direction_tier(o) in ("bull", "bear")


def contribution(o: dict) -> tuple[float, float]:
    """(net_call, net_put)。看涨单记入 Net Call，看跌单记入 Net Put；净流 = Net Call − Net Put。"""
    tier = direction_tier(o)
    money = float(o.get("money") or 0)
    if tier == "bull":
        return money, 0.0
    if tier == "bear":
        return 0.0, money
    return 0.0, 0.0


def tide(orders: list[dict], ticker: str | None = None, otm_only: bool = False, step: int = 5) -> dict:
    rows = [o for o in orders if flow_eligible(o) and (not ticker or o.get("ticker") == ticker) and (not otm_only or is_otm(o))]
    start, end = 9 * 60 + 30, 16 * 60
    n = (end - start) // step
    nc, npu, cnt = [0.0] * n, [0.0] * n, [0] * n
    used = 0
    for o in rows:
        m = _minutes(o.get("time"))
        if m is None:
            continue
        i = min(max((m - start) // step, 0), n - 1)
        a, b = contribution(o)
        nc[i] += a
        npu[i] += b
        cnt[i] += 1
        used += 1
    pts, c1, c2 = [], 0.0, 0.0
    last = max((i for i in range(n) if cnt[i]), default=-1)
    for i in range(last + 1):
        c1 += nc[i]
        c2 += npu[i]
        mm = start + (i + 1) * step
        pts.append({"t": format(mm // 60, "02d") + ":" + format(mm % 60, "02d"), "net_call": round(c1, 2), "net_put": round(c2, 2)})
    return {"points": pts, "net_call": round(c1, 2), "net_put": round(c2, 2), "net_flow": round(c1 - c2, 2), "order_count": used}


def tide_bundle(orders: list[dict]) -> dict:
    tickers = sorted({str(o.get("ticker")) for o in orders if o.get("ticker")})
    market = [o for o in orders if str(o.get("ticker") or "").upper() not in INDEX_NOISE]  # 全市场默认不含指数期权噪音
    out = {"ALL": {"all": tide(market), "otm": tide(market, otm_only=True)}}
    for t in tickers:
        out[t] = {"all": tide(orders, t), "otm": tide(orders, t, otm_only=True)}
    return out


def daily_totals(orders: list[dict]) -> dict:
    orders = [o for o in orders if str(o.get("ticker") or "").upper() not in INDEX_NOISE]
    a = tide(orders)
    b = tide(orders, otm_only=True)
    return {"net_call": a["net_call"], "net_put": a["net_put"], "net_flow": a["net_flow"],
            "otm_net_call": b["net_call"], "otm_net_put": b["net_put"], "otm_net_flow": b["net_flow"],
            "order_count": a["order_count"]}


def top_flows(orders: list[dict], limit: int = 5) -> dict:
    by: dict[str, float] = {}
    for o in orders:
        if not flow_eligible(o) or str(o.get("ticker") or "").upper() in INDEX_NOISE:
            continue
        a, b = contribution(o)
        t = str(o.get("ticker"))
        by[t] = by.get(t, 0.0) + a - b
    inflow = sorted(((t, v) for t, v in by.items() if v > 0), key=lambda x: -x[1])[:limit]
    outflow = sorted(((t, v) for t, v in by.items() if v < 0), key=lambda x: x[1])[:limit]
    return {"inflow": [{"ticker": t, "net": round(v, 2)} for t, v in inflow],
            "outflow": [{"ticker": t, "net": round(v, 2)} for t, v in outflow]}


def dark_top(dark_total: list[dict], limit: int = 5) -> list[dict]:
    rows = sorted((b for b in dark_total or [] if (b.get("money") or 0) > 0), key=lambda b: -(b.get("money") or 0))[:limit]
    out = []
    for b in rows:
        lv = (b.get("top_levels") or [None])[0]
        out.append({"ticker": b.get("ticker"), "money": round(float(b.get("money") or 0), 2), "n": b.get("n"),
                    "level": lv.get("price") if lv else None, "level_usd": lv.get("usd") if lv else None})
    return out


def sane_flip(flip, spot):
    try:
        f = float(flip)
    except (TypeError, ValueError):
        return None
    if f != f:
        return None
    try:
        s = float(spot)
    except (TypeError, ValueError):
        return flip
    if s <= 0:
        return flip
    return None if abs(f / s - 1) > FLIP_MAX_DEV else flip


def sanitize_walls(walls: dict) -> dict:
    out = {}
    for t, w in (walls or {}).items():
        if not isinstance(w, dict):
            out[t] = w
            continue
        w = dict(w)
        if w.get("gamma_flip") is not None:
            fixed = sane_flip(w.get("gamma_flip"), w.get("spot"))
            if fixed is None:
                w["gamma_flip_rejected"] = w.get("gamma_flip")
                w["gamma_flip"] = None
        out[t] = w
    return out


def history_path(root: Path) -> Path:
    env = os.environ.get("LIVE_WINDOW_FLOW_HISTORY_PATH", "").strip()
    return Path(env) if env else Path(root) / "data" / "live_window" / "daily_market_flow.json"


class DailyFlowHistory:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.last_write = 0.0
        self.last_sig = None

    def load(self) -> dict:
        try:
            doc = json.loads(self.path.read_text(encoding="utf-8"))
            days = doc.get("days", doc) if isinstance(doc, dict) else {}
            return {k: v for k, v in days.items() if isinstance(v, dict) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(k))}
        except Exception:  # noqa: BLE001
            return {}

    def record(self, day: str | None, orders: list[dict], now: float | None = None, force: bool = False) -> bool:
        """写入当天记录。日期不是 YYYY-MM-DD、或当天没有任何大单时不写（休市 / 节假日不留 0 记录）。"""
        if not day or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(day)) or not orders:
            return False
        totals = daily_totals(orders)
        now = time.time() if now is None else now
        sig = (day, totals["net_call"], totals["net_put"], totals["order_count"], len(orders))
        with self.lock:
            if not force and self.last_sig is not None and now - self.last_write < WRITE_EVERY:
                return False
            if sig == self.last_sig and not force:
                return False
            days = self.load()
            days[day] = {"date": day, **totals,
                         "updated_at": datetime.fromtimestamp(now).astimezone().isoformat(timespec="seconds")}
            keep = dict(sorted(days.items())[-HISTORY_KEEP:])
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".flow_", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump({"days": keep}, f, ensure_ascii=False, indent=1)
                os.replace(tmp, self.path)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
            self.last_write, self.last_sig = now, sig
            return True

    def recent(self, limit: int = HISTORY_SHOW) -> list[dict]:
        days = self.load()
        return [days[k] | {"date": k} for k in sorted(days)[-limit:]]
