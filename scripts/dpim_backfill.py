"""盘后给已记录的暗池大单补 DPIM 标签。只追加旁路标签，不改原始文件。

主路径是收盘后全量：美东 16:20 起，用 SIP 历史 NBBO 给当天每一笔合格大单打标签。
盘中滚动回补默认关闭，避免和看盘抢免费档每分钟 200 次额度。
可中断后续跑，重复运行不覆盖已有标签。
  python scripts/dpim_backfill.py --after-close --data-root data/live_window --labels data/live_window/dpim_labels

没有密钥或没有报价时标 ?，不用上一笔涨跌硬猜。不构成投资建议。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab.dpim_labels import day_counts, merge_labels, print_key  # noqa: E402
from quant_lab import dpim_store  # noqa: E402
from quant_lab.dpim_resolve import (  # noqa: E402
    classify_row,
    fetch_quotes_window,
    fetch_trades_window,
    sip_history_ready,
)
from quant_lab.live_record_io import load_sidecar  # noqa: E402

WATCH = ["QQQ", "SPY", "IWM", "TSLA", "SPCX", "SPX", "MU", "GOOGL", "NVDA", "AVGO", "VST", "SMH"]
NY = ZoneInfo("America/New_York")
AFTER_CLOSE_HOUR = 16
AFTER_CLOSE_MINUTE = 20


def after_close_ready(now: datetime | None = None) -> bool:
    """Weekday after 16:20 ET, or any time on a later calendar day for past sessions."""
    now = now or datetime.now(NY)
    if now.tzinfo is None:
        now = now.replace(tzinfo=NY)
    else:
        now = now.astimezone(NY)
    return (now.hour, now.minute) >= (AFTER_CLOSE_HOUR, AFTER_CLOSE_MINUTE)


def _iter_dark_rows(data_root: Path):
    dark = Path(data_root) / "dark"
    if not dark.is_dir():
        return
    for path in sorted(dark.glob("*.jsonl")):
        day = path.stem[:10]
        if len(day) != 10:
            continue
        for row in load_sidecar(path):
            if isinstance(row, dict):
                yield day, row
    for day_dir in sorted(p for p in dark.iterdir() if p.is_dir()):
        day = day_dir.name[:10]
        if len(day) != 10:
            continue
        for path in sorted(day_dir.glob("*.jsonl")):
            for row in load_sidecar(path):
                if isinstance(row, dict):
                    yield day, row


def _label_row(row: dict, quotes, trades) -> dict:
    got = classify_row(row, quotes=quotes, trades=trades)
    front = got.get("front") or "?"
    if got.get("excluded"):
        front = ""
    # 没有有效报价时不得用 tick 猜方向
    if got.get("position") in ("NO_QUOTE_OR_INVALID", None, "") or "missing_quote" in str(got.get("reason") or ""):
        if front in ("BUY", "SELL"):
            front = "?"
            got["grade"] = "U"
            got["side"] = 0
    return {
        "key": print_key(row),
        "ticker": row.get("ticker"),
        "ns": row.get("ns"),
        "price": row.get("price"),
        "size": row.get("size"),
        "money": row.get("money"),
        "front": front or "?",
        "grade": got.get("grade") or "U",
        "side": got.get("side") or 0,
        "position": got.get("position"),
        "reason": got.get("reason"),
        "attributes": got.get("attributes") or [],
        "excluded": bool(got.get("excluded")),
    }


def backfill(data_root: Path, labels: Path, *, allow_network: bool, now_ns: int | None = None) -> dict:
    by_day: dict[str, list[dict]] = {}
    skipped_recent = 0
    for day, row in _iter_dark_rows(data_root):
        money = float(row.get("money") or 0)
        if money < 1_000_000:
            continue
        if not sip_history_ready(row.get("ns"), now_ns=now_ns):
            skipped_recent += 1
            continue
        by_day.setdefault(day, []).append(row)

    written = 0
    report = []
    for day, rows in sorted(by_day.items()):
        quotes_by = {}
        trades_by = {}
        if allow_network and ad.has_keys():
            symbols = sorted({str(r.get("ticker") or "").upper() for r in rows if r.get("ticker")})
            for symbol in symbols:
                nss = [int(r["ns"]) for r in rows if str(r.get("ticker") or "").upper() == symbol and r.get("ns") is not None]
                if not nss:
                    continue
                quotes_by[symbol] = fetch_quotes_window(symbol, min(nss) - 2_000_000_000, max(nss))
                trades_by[symbol] = fetch_trades_window(symbol, min(nss) - 300_000_000_000, max(nss) + 1)
        labeled = []
        for row in rows:
            symbol = str(row.get("ticker") or "").upper()
            labeled.append(_label_row(row, quotes_by.get(symbol), trades_by.get(symbol)))
        written += merge_labels(labels, day, labeled)
        report.append(day_counts(labels, day))
    return {"written": written, "skipped_recent": skipped_recent, "days": report, "network": bool(allow_network and ad.has_keys())}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Merge-only DPIM label backfill")
    p.add_argument("--data-root", default="data/live_window")
    p.add_argument("--labels", default="data/live_window/dpim_labels")
    p.add_argument("--offline", action="store_true", help="do not call Alpaca; missing quotes become ?")
    p.add_argument("--after-close", action="store_true", help="primary path: full pass from 16:20 ET")
    p.add_argument("--intraday", action="store_true", help="optional 15-minute lag pass; off unless asked")
    p.add_argument("--force", action="store_true", help="run after-close pass before 16:20 ET")
    args = p.parse_args(argv)
    if args.intraday and not args.after_close:
        print("盘中滚动回补默认关闭。盘后请用 --after-close。")
        return 0
    if args.after_close and not args.force and not after_close_ready():
        print("未到美东 16:20，盘后全量回补先不跑。")
        return 0
    if not args.after_close and not args.force:
        print("主路径是盘后全量。请加 --after-close（16:20 ET 之后），或 --force。")
        return 0
    got = backfill(Path(args.data_root), Path(args.labels), allow_network=not args.offline)
    store = Path(args.data_root) / "dpim_store"
    fetched = fetch_all_dark_day(store, allow_network=not args.offline)
    print(json.dumps({"written": got["written"], "skipped_recent": got["skipped_recent"],
                      "network": got["network"], "days": got["days"],
                      "all_prints": fetched, "estimate": dpim_store.estimate_day()}, ensure_ascii=False))
    return 0


def fetch_all_dark_day(store: Path, *, allow_network: bool, day: str | None = None) -> dict:
    """After close: pull every exchange-D print for the watchlist and label it. Merge-only sqlite."""
    import pandas as pd
    from quant_lab.dpim_resolve import classify_row, fetch_quotes_window, sip_history_ready

    day = day or str(pd.Timestamp.now(tz=ad.NY).date())
    if not allow_network or not ad.has_keys():
        return {"day": day, "stored": 0, "reason": "no_keys_or_offline", "aggregates": dpim_store.aggregates(store, day)}
    start = pd.Timestamp(f"{day} 04:00", tz=ad.NY)
    end = pd.Timestamp(f"{day} 20:00", tz=ad.NY)
    stored = 0
    for symbol in WATCH:
        params = {"start": ad._iso(start), "end": ad._iso(end), "limit": 10000, "feed": "sip"}
        prints = []
        from quant_lab.dpim_resolve import acquire_dark_budget
        acquire_dark_budget()
        for page in ad._paged(f"{ad.BASE}/{symbol}/trades", params, "trades"):
            for tr in page or []:
                if tr.get("x") != ad.OFF_EXCHANGE:
                    continue
                if str(tr.get("u") or "").lower() in ("canceled", "cancelled", "incorrect", "corrected"):
                    continue
                ts = pd.Timestamp(tr["t"])
                ns = int(ts.tz_convert("UTC").value)
                if not sip_history_ready(ns):
                    continue
                price, size = float(tr["p"]), float(tr["s"])
                if price * size < 1_000_000:
                    continue
                prints.append({"symbol": symbol, "ticker": symbol, "ns": ns, "price": price, "size": size,
                               "notional": price * size, "conditions": tr.get("c") or [],
                               "trade_id": str(tr.get("i") or ""), "when": ""})
        if not prints:
            continue
        quotes = fetch_quotes_window(symbol, min(p["ns"] for p in prints) - 2_000_000_000, max(p["ns"] for p in prints))
        labeled = []
        for row in prints:
            got = classify_row(row, quotes=quotes, trades=None)
            front = got.get("front") or "?"
            if got.get("position") in ("NO_QUOTE_OR_INVALID", "") or "missing_quote" in str(got.get("reason") or ""):
                front = "?"
            labeled.append(row | {"front": front, "grade": got.get("grade") or "U", "side": got.get("side") or 0,
                                  "position": got.get("position") or "", "reason": got.get("reason") or "",
                                  "conditions": "".join(row.get("conditions") or [])})
        stored += dpim_store.merge_prints(store, day, labeled)
    return {"day": day, "stored": stored, "aggregates": dpim_store.aggregates(store, day)}


if __name__ == "__main__":
    raise SystemExit(main())
