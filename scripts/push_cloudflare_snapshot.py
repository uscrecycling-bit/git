#!/usr/bin/env python3
"""Push freshly recorded cloud dark-pool / options snapshots to the SQRC BOT web app.

Reads the recorded per-trade files produced by the cloud recording jobs
(sqrc-data: darkpool_trades/<date>.csv, option_tickets/<date>.csv, option_trades/<date>.csv),
formats them into the exact /api/darkpool and /api/options JSON shapes served by the
Cloudflare Worker, and POSTs them to /__sqrc/ingest.

Direction is preserved, never dropped:
- dark pool: recorded 推断方向 偏买/偏卖 -> BUY/SELL. If the recorded direction is empty and the
  recorded NBBO bid/ask exists, classify by price vs midpoint (above -> BUY, below -> SELL).
- options: recorded ticket 标注 BULLISH/BEARISH/NEUTRAL -> BULL/BEAR/NEUT. If the ticket is
  UNCLEAR, recover the direction only when the recorded legs agree (BUY call / SELL put = bullish,
  SELL call / BUY put = bearish) or every leg traded at MID (-> NEUT). Otherwise keep "?".

This script is non-fatal by design: missing SQRC_CF_INGEST_KEY, missing files, or any network/HTTP
error is logged and the process exits 0 so the recording commit is never blocked.
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
import sys
import urllib.error
import urllib.request

DEFAULT_WEB_URL = "https://app.sqrc-bot.workers.dev"
SOURCE = "github-cloud-recorder"
DARKPOOL_MIN_NOTIONAL = 1_000_000
OPTION_MIN_PREMIUM = 1_000_000
OPTION_ULTRA = 10_000_000
DARKPOOL_UNUSUAL = 10_000_000
TIMEOUT_S = 15
BOARD_ETFS = {"SPY", "QQQ", "IWM", "DIA", "SMH", "SOXX", "XLK", "XLF", "XLE", "XLV", "ARKK", "TQQQ", "SQQQ", "GLD", "SLV", "TLT", "HYG", "EEM", "VTI", "VOO", "SGOV", "IBIT"}
INDEXES = {"SPX", "SPXW", "NDX", "NDXP", "RUT", "VIX", "XSP"}


def log(msg):
    print("[cf-push] " + str(msg), flush=True)


def money_m(value):
    return "$%.2fM" % (value / 1_000_000)


def _num(value):
    try:
        text = str(value if value is not None else "").replace(",", "").strip()
        if not text:
            return None
        n = float(text)
        return n if n == n else None
    except Exception:
        return None


def _compact(n):
    return int(n) if float(n).is_integer() else n


def _read_csv(text):
    return list(csv.DictReader(io.StringIO(text.lstrip("\ufeff"))))


def _is_voided(value):
    return str(value or "").strip().lower() in {"是", "1", "true", "y", "yes"}


def darkpool_side(row):
    """Return (BUY/SELL/None, origin). Recorded direction wins; NBBO only fills an empty one."""
    direction = (row.get("推断方向") or row.get("side") or "").strip()
    upper = direction.upper()
    if "买" in direction or upper in {"BUY", "B"}:
        return "BUY", "recorded"
    if "卖" in direction or upper in {"SELL", "S"}:
        return "SELL", "recorded"
    price, bid, ask = _num(row.get("价格")), _num(row.get("买价")), _num(row.get("卖价"))
    if price is not None and bid is not None and ask is not None and ask > 0 and ask >= bid:
        mid = (bid + ask) / 2
        if price > mid:
            return "BUY", "nbbo"
        if price < mid:
            return "SELL", "nbbo"
    return None, "unknown"


def _clock_rank(time_text):
    # Overnight session starts the prior evening (20:00 ET); times >= 20:00 sort before 00:00.
    t = (time_text or "")[:8]
    return ("0" + t) if t >= "20:00:00" else ("1" + t)


def build_darkpool_payload(text, date_hint=""):
    rows_in = _read_csv(text)
    stats = {"input_rows": len(rows_in), "voided": 0, "below_min": 0, "recorded": 0, "nbbo": 0, "unknown": 0}
    rows = []
    dates = set()
    for row in rows_in:
        if _is_voided(row.get("作废")):
            stats["voided"] += 1
            continue
        notional = _num(row.get("成交额"))
        symbol = (row.get("代码") or "").strip().upper()
        if not symbol or notional is None or notional < DARKPOOL_MIN_NOTIONAL:
            stats["below_min"] += 1
            continue
        side, origin = darkpool_side(row)
        stats[origin] += 1
        if side is None:
            continue
        date = (row.get("日期") or date_hint or "").strip()
        time_text = (row.get("时间") or "").strip()
        session = (row.get("时段") or "").strip()
        dates.add(date)
        item = {
            "id": "%s|%s|%s|%s|%s" % (date, time_text, symbol, _compact(notional), side),
            "date": date,
            "time": time_text,
            "symbol": symbol,
            "session": session,
            "notional": notional,
            "side": side,
            "delayed": bool(session) and session != "盘中",
            "unusual": notional >= DARKPOOL_UNUSUAL,
            "askPrompt": "%s %s %s" % (symbol, side, money_m(notional)),
        }
        price = _num(row.get("价格"))
        shares = _num(row.get("股数"))
        if price is not None:
            item["price"] = price
        if shares is not None:
            item["shares"] = shares
            item["sizeUnit"] = "股"
        rows.append(item)
    if not rows:
        return None, stats
    rows.sort(key=lambda r: (r["date"], _clock_rank(r["time"])), reverse=True)
    known = [d for d in dates if d]
    data_date = date_hint or (max(known) if known else "")
    by = {}
    for r in rows:
        cur = by.setdefault(r["symbol"], {
            "symbol": r["symbol"], "etf": r["symbol"] in BOARD_ETFS, "trades": 0, "buyTrades": 0, "sellTrades": 0,
            "notional": 0.0, "buyNotional": 0.0, "sellNotional": 0.0, "ultraBuy": 0, "ultraSell": 0,
            "bigBuy": 0, "bigSell": 0, "latest": "", "lean": "flat", "close": None,
        })
        cur["trades"] += 1
        cur["notional"] += r["notional"]
        tier = "ultra" if r["notional"] >= 50_000_000 else "big"
        if r["side"] == "BUY":
            cur["buyTrades"] += 1
            cur["buyNotional"] += r["notional"]
            cur[tier + "Buy"] += 1
        else:
            cur["sellTrades"] += 1
            cur["sellNotional"] += r["notional"]
            cur[tier + "Sell"] += 1
        if not cur["latest"] or _clock_rank(r["time"]) > _clock_rank(cur["latest"]):
            cur["latest"] = r["time"]
        if r.get("price") is not None and cur["close"] is None:
            cur["close"] = r["price"]
    board_rows = []
    for cur in by.values():
        cur["lean"] = "buy" if cur["buyNotional"] > cur["sellNotional"] else "sell" if cur["sellNotional"] > cur["buyNotional"] else "flat"
        board_rows.append(cur)
    board_rows.sort(key=lambda b: (-b["notional"], b["symbol"]))
    cadence = "GitHub 云端录制 · 交易日 " + data_date
    payload = {
        "available": True,
        "configured": True,
        "data_date": data_date,
        "available_dates": sorted(known, reverse=True),
        "source": "Alpaca SIP",
        "source_label": "Alpaca SIP",
        "cadence": cadence,
        "min_notional": DARKPOOL_MIN_NOTIONAL,
        "total": len(rows),
        "delayed_count": sum(1 for r in rows if r["delayed"]),
        "unusual_count": sum(1 for r in rows if r["unusual"]),
        "rows": rows,
        "equity_rows": rows,
        "crypto_rows": [],
        "crypto_count": 0,
        "board": {
            "available": True,
            "sessionDate": data_date,
            "latestTime": rows[0]["time"] if rows else None,
            "sourceLabel": "Alpaca SIP",
            "cadence": cadence,
            "rows": board_rows,
        },
        "live_session_date": data_date,
        "data_source": "Alpaca SIP",
        "pushed_by": SOURCE,
    }
    return payload, stats


_LEG_RE = re.compile(r"(?:🟢|🔴|⚪)\s*(\?|BUY|SELL)\s+[\d,]+x\s+\S+\s+[\d.]+\s+(Call|Put)\b", re.I)
_SIDE_RE = re.compile(r"\n\s+(BID|ASK|MID)\s*\|")


def _tone_from_label(label):
    text = (label or "").upper()
    if "BULLISH" in text:
        return "BULL"
    if "BEARISH" in text:
        return "BEAR"
    if "NEUTRAL" in text:
        return "NEUT"
    return "?"


def _leg_tone(action, right):
    action = action.upper()
    right = right.upper()
    if action not in {"BUY", "SELL"}:
        return None
    bullish = (action == "BUY" and right == "CALL") or (action == "SELL" and right == "PUT")
    return "BULL" if bullish else "BEAR"


def option_tone(row):
    """Return (tone, origin). Recorded label wins; leg action / NBBO side only resolves UNCLEAR."""
    tone = _tone_from_label(row.get("标注") or "")
    if tone != "?":
        return tone, "recorded"
    ticket = row.get("完整单子") or ""
    legs = _LEG_RE.findall(ticket)
    sides = _SIDE_RE.findall(ticket)
    tones = set()
    unresolved = False
    for idx, (action, right) in enumerate(legs):
        leg = _leg_tone(action, right)
        if leg is None and idx < len(sides) and sides[idx] in {"BID", "ASK"}:
            leg = _leg_tone("BUY" if sides[idx] == "ASK" else "SELL", right)
        if leg is None:
            unresolved = True
        else:
            tones.add(leg)
    if legs and not unresolved and len(tones) == 1:
        return tones.pop(), "legs"
    if legs and len(sides) >= len(legs) and all(s == "MID" for s in sides):
        return "NEUT", "mid"
    return "?", "unknown"


def _tags(row, ticket, legs):
    blob = "%s %s %s" % (row.get("单子") or "", row.get("标注") or "", ticket)
    tags = []

    def add(tag, cond):
        if cond and tag not in tags:
            tags.append(tag)

    add("Call", bool(re.search(r"\bCall\b", blob, re.I)) or "看涨" in blob)
    add("Put", bool(re.search(r"\bPut\b", blob, re.I)) or "看跌" in blob)
    add("SWEEP", bool(re.search(r"\bSWEEP\b", blob, re.I)))
    add("Ask", bool(re.search(r"\bASK\b", blob)))
    add("Bid", bool(re.search(r"\bBID\b", blob)))
    for m in ("OTM", "ITM", "ATM"):
        add(m, bool(re.search(r"\b" + m + r"\b", blob)))
    vol_oi = [float(x) for x in re.findall(r"Vol/OI\s*([0-9.]+)\s*x", blob, re.I)]
    add("Vol>OI", any(v > 1 for v in vol_oi) or "Vol>OI" in blob)
    add("Opening", bool(re.search(r"\bOpening\b", blob, re.I)))
    add("Multi-leg", (legs or 0) > 1 or bool(re.search(r"Spread|Multi-leg|Strangle|Butterfly|Condor|Roll", blob, re.I)))
    add("0DTE", bool(re.search(r"\b0DTE\b|\b0 DTE\b", blob)))
    return tags


def _badge(symbol):
    if symbol in INDEXES:
        return "INDEX"
    if symbol in BOARD_ETFS:
        return "ETF"
    return "STOCK"


def build_options_payload(tickets_text, trades_text=None, date_hint=""):
    tickets = _read_csv(tickets_text)
    stats = {"input_rows": len(tickets), "below_min": 0, "recorded": 0, "legs": 0, "mid": 0, "unknown": 0}
    sweep_keys = set()
    if trades_text:
        for t in _read_csv(trades_text):
            if "SWEEP" in (t.get("成交方式") or "").upper():
                sweep_keys.add("%s|%s" % ((t.get("代码") or "").strip().upper(), (t.get("时间") or "")[:8]))
    rows = []
    dates = set()
    for row in tickets:
        premium = _num(row.get("合计金额"))
        symbol = (row.get("代码") or "").strip().upper()
        if not symbol or premium is None or premium < OPTION_MIN_PREMIUM:
            stats["below_min"] += 1
            continue
        date = (row.get("日期") or date_hint or "").strip()
        time_text = (row.get("时间") or "").strip()
        ticket = row.get("完整单子") or ""
        legs = _num(row.get("腿数"))
        tone, origin = option_tone(row)
        stats[origin] += 1
        tags = _tags(row, ticket, legs)
        if "%s|%s" % (symbol, time_text[:8]) in sweep_keys and "SWEEP" not in tags:
            tags.append("SWEEP")
        dates.add(date)
        item = {
            "id": "%s|%s|%s|%s|%s" % (date, time_text, symbol, _compact(premium), row.get("合约") or ""),
            "date": date,
            "time": time_text,
            "symbol": symbol,
            "order": row.get("单子") or "Option",
            "tone": tone,
            "premium": premium,
            "unusual": premium >= OPTION_ULTRA,
            "tags": tags,
            "ticket": ticket,
            "askPrompt": "%s %s %s %s" % (symbol, row.get("单子") or "", tone, money_m(premium)),
        }
        spot = _num(row.get("现价"))
        if spot is not None:
            item["spot"] = spot
        if legs is not None:
            item["legs"] = int(legs)
        rows.append(item)
    if not rows:
        return None, stats
    rows.sort(key=lambda r: (r["date"], r["time"]), reverse=True)
    known = [d for d in dates if d]
    data_date = date_hint or (max(known) if known else "")
    by = {}
    tone_key = {"BULL": "bull", "BEAR": "bear", "NEUT": "neut"}
    for r in rows:
        cur = by.setdefault(r["symbol"], {
            "symbol": r["symbol"], "badge": _badge(r["symbol"]), "trades": 0, "callTrades": 0, "putTrades": 0,
            "premium": 0.0, "bullPremium": 0.0, "bearPremium": 0.0,
            "ultra": {"bull": 0, "bear": 0, "neut": 0, "unknown": 0},
            "big": {"bull": 0, "bear": 0, "neut": 0, "unknown": 0},
            "latest": None, "lean": "flat",
        })
        cur["trades"] += 1
        cur["premium"] += r["premium"]
        if r["tone"] == "BULL":
            cur["bullPremium"] += r["premium"]
        if r["tone"] == "BEAR":
            cur["bearPremium"] += r["premium"]
        if "Call" in r["tags"] and "Put" not in r["tags"]:
            cur["callTrades"] += 1
        if "Put" in r["tags"] and "Call" not in r["tags"]:
            cur["putTrades"] += 1
        bucket = cur["ultra"] if r["premium"] >= OPTION_ULTRA else cur["big"]
        bucket[tone_key.get(r["tone"], "unknown")] += 1
        t = r["time"][:8]
        if t and (not cur["latest"] or t > cur["latest"]):
            cur["latest"] = t
    board_rows = []
    for cur in by.values():
        if not cur["callTrades"] and not cur["putTrades"]:
            cur["callTrades"] = None
            cur["putTrades"] = None
        cur["lean"] = "bull" if cur["bullPremium"] > cur["bearPremium"] else "bear" if cur["bearPremium"] > cur["bullPremium"] else "flat"
        board_rows.append(cur)
    board_rows.sort(key=lambda b: (-b["premium"], b["symbol"]))
    cadence = "GitHub 云端录制 · 交易日 " + data_date
    payload = {
        "available": True,
        "configured": True,
        "data_date": data_date,
        "available_dates": sorted(known, reverse=True),
        "source": "Alpaca OPRA",
        "source_label": "Alpaca OPRA",
        "cadence": cadence,
        "min_premium": OPTION_MIN_PREMIUM,
        "unusual_premium": OPTION_ULTRA,
        "total": len(rows),
        "unusual_count": sum(1 for r in rows if r["unusual"]),
        "board": {
            "available": True,
            "sessionDate": data_date,
            "latestTime": max((b["latest"] for b in board_rows if b["latest"]), default=None),
            "sourceLabel": "Alpaca OPRA",
            "cadence": cadence,
            "columns": {"callPut": True, "bullBear": True, "ultra": True, "big": True, "latest": True},
            "rows": board_rows,
        },
        "rows": rows,
        "pushed_by": SOURCE,
    }
    return payload, stats


def _candidate_dirs():
    dirs = []
    if os.environ.get("SQRC_DATA_DIR"):
        dirs.append(os.environ["SQRC_DATA_DIR"])
    dirs += ["private", ".", "data"]
    return dirs


def _latest_file(folder):
    if not os.path.isdir(folder):
        return None
    names = sorted(n for n in os.listdir(folder) if re.fullmatch(r"\d{4}-\d{2}-\d{2}\.csv", n))
    if not names:
        return None
    return names[-1][:10], os.path.join(folder, names[-1])


def _gh_get(path, accept):
    token = os.environ.get("SQRC_DATA_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
    repo = os.environ.get("SQRC_DATA_REPO", "uscrecycling-bit/sqrc-data")
    if not token:
        return None
    req = urllib.request.Request(
        "https://api.github.com/repos/%s/contents/%s" % (repo, path),
        headers={"Authorization": "Bearer " + token, "Accept": accept, "User-Agent": "sqrc-cf-push"},
    )
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
            return resp.read().decode("utf-8")
    except Exception as exc:
        log("github read %s skipped: %s" % (path, type(exc).__name__))
        return None


def _github_latest(kind):
    listing = _gh_get(kind, "application/vnd.github+json")
    if not listing:
        return None
    try:
        names = sorted(x.get("name", "") for x in json.loads(listing) if re.fullmatch(r"\d{4}-\d{2}-\d{2}\.csv", x.get("name", "")))
    except Exception:
        return None
    if not names:
        return None
    text = _gh_get("%s/%s" % (kind, names[-1]), "application/vnd.github.raw")
    return (names[-1][:10], text) if text else None


def load_recorded(kind):
    for base in _candidate_dirs():
        hit = _latest_file(os.path.join(base, kind))
        if hit:
            with open(hit[1], encoding="utf-8") as fh:
                return hit[0], fh.read()
    return _github_latest(kind)


def post_snapshots(snapshots, key, base_url):
    body = json.dumps({"source": SOURCE, "snapshots": snapshots}, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        base_url.rstrip("/") + "/__sqrc/ingest",
        data=body,
        method="POST",
        headers={"Content-Type": "application/json", "X-SQRC-Ingest-Key": key, "User-Agent": "sqrc-cf-push"},
    )
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")[:500]
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", "replace")[:300]
    except Exception as exc:
        return 0, type(exc).__name__


def main(argv=None):
    try:
        args = argv if argv is not None else sys.argv[1:]
        dry = "--dry-run" in args
        key = (os.environ.get("SQRC_CF_INGEST_KEY") or "").strip()
        if not key and not dry:
            log("SQRC_CF_INGEST_KEY not set; skipping Cloudflare push (recording unaffected)")
            return 0
        base_url = (os.environ.get("SQRC_CF_WEB_URL") or DEFAULT_WEB_URL).strip()
        snapshots = []
        dark = load_recorded("darkpool_trades")
        if dark:
            payload, stats = build_darkpool_payload(dark[1], dark[0])
            log("darkpool %s direction audit: %s" % (dark[0], json.dumps(stats, ensure_ascii=False)))
            if payload:
                snapshots.append({"target": "darkpool", "date": payload["data_date"], "payload": payload})
        else:
            log("darkpool_trades not found; skipping darkpool")
        tickets = load_recorded("option_tickets")
        if tickets:
            trades = load_recorded("option_trades")
            trades_text = trades[1] if trades and trades[0] == tickets[0] else None
            payload, stats = build_options_payload(tickets[1], trades_text, tickets[0])
            log("options %s direction audit: %s" % (tickets[0], json.dumps(stats, ensure_ascii=False)))
            if payload:
                snapshots.append({"target": "options", "date": payload["data_date"], "payload": payload})
        else:
            log("option_tickets not found; skipping options")
        if not snapshots:
            log("nothing to push")
            return 0
        if dry:
            out = os.environ.get("SQRC_CF_DRY_OUT", "")
            if out:
                with open(out, "w", encoding="utf-8") as fh:
                    json.dump({"source": SOURCE, "snapshots": snapshots}, fh, ensure_ascii=False)
            log("dry-run: built %s" % [s["target"] for s in snapshots])
            return 0
        status, text = post_snapshots(snapshots, key, base_url)
        safe = text.replace(key, "[redacted]") if key else text
        log("POST /__sqrc/ingest -> %s %s" % (status, safe))
    except Exception as exc:
        log("push skipped after error: %s: %s" % (type(exc).__name__, str(exc)[:200]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
