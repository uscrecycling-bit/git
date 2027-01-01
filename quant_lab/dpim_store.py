"""盘后暗池派生库：每天一个 sqlite，只追加，不改原始成交文件。

只保存监视名单里交易所代码 D、单笔金额 ≥ 100 万美元的场外成交。
扫描时可以读全部成交，但不到 100 万的不写入。
每笔带 BUY / SELL / MID / ? 与等级 A/B/C/U/X。观察用，权重 0.0。
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

PRODUCTION_WEIGHT = 0.0
WATCHLIST = ("QQQ", "SPY", "IWM", "TSLA", "SPCX", "SPX", "MU", "GOOGL", "NVDA", "AVGO", "VST", "SMH")
MIN_NOTIONAL = 1_000_000.0
UNUSUAL_NOTIONAL = 10_000_000.0

SCHEMA = """
CREATE TABLE IF NOT EXISTS prints (
  symbol TEXT NOT NULL,
  ns INTEGER NOT NULL,
  trade_id TEXT NOT NULL DEFAULT '',
  price REAL NOT NULL,
  size REAL NOT NULL,
  notional REAL NOT NULL,
  conditions TEXT NOT NULL DEFAULT '',
  front TEXT NOT NULL,
  grade TEXT NOT NULL,
  side INTEGER NOT NULL DEFAULT 0,
  position TEXT NOT NULL DEFAULT '',
  reason TEXT NOT NULL DEFAULT '',
  PRIMARY KEY (symbol, ns, trade_id, price, size)
);
CREATE TABLE IF NOT EXISTS day_agg (
  symbol TEXT NOT NULL,
  front TEXT NOT NULL,
  n INTEGER NOT NULL,
  volume REAL NOT NULL,
  notional REAL NOT NULL,
  PRIMARY KEY (symbol, front)
);
"""


def db_path(folder: Path, day: str) -> Path:
    return Path(folder) / f"{str(day)[:10]}.sqlite"


def connect(folder: Path, day: str) -> sqlite3.Connection:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path(folder, day))
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(SCHEMA)
    return con


def merge_prints(folder: Path, day: str, rows: list[dict]) -> int:
    """Insert prints whose keys are new. Existing rows are left unchanged."""
    rows = [row for row in rows if float(row.get("notional") or float(row.get("price") or 0) * float(row.get("size") or 0)) >= MIN_NOTIONAL]
    if not rows:
        return 0
    con = connect(folder, day)
    added = 0
    try:
        for row in rows:
            front = row.get("front") or "?"
            grade = row.get("grade") or "U"
            symbol = str(row.get("symbol") or row.get("ticker") or "").upper()
            ns = int(row["ns"])
            trade_id = str(row.get("trade_id") or "")
            price = float(row["price"])
            size = float(row["size"])
            existing = con.execute(
                "SELECT front FROM prints WHERE symbol=? AND ns=? AND trade_id=? AND price=? AND size=?",
                (symbol, ns, trade_id, price, size),
            ).fetchone()
            if existing and str(existing[0] or "?") == "?" and front in ("BUY", "SELL", "MID"):
                con.execute(
                    """UPDATE prints SET front=?, grade=?, side=?, position=?, reason=?, conditions=?
                       WHERE symbol=? AND ns=? AND trade_id=? AND price=? AND size=?""",
                    (
                        front,
                        grade if grade in ("A", "B", "C", "U", "X") else "U",
                        int(row.get("side") or 0),
                        str(row.get("position") or ""),
                        str(row.get("reason") or ""),
                        str(row.get("conditions") or ""),
                        symbol, ns, trade_id, price, size,
                    ),
                )
                added += 1
                continue
            cur = con.execute(
                """INSERT OR IGNORE INTO prints
                   (symbol, ns, trade_id, price, size, notional, conditions, front, grade, side, position, reason)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    str(row.get("symbol") or row.get("ticker") or "").upper(),
                    int(row["ns"]),
                    str(row.get("trade_id") or ""),
                    float(row["price"]),
                    float(row["size"]),
                    float(row.get("notional") or float(row["price"]) * float(row["size"])),
                    str(row.get("conditions") or ""),
                    front if front in ("BUY", "SELL", "MID", "?") else "?",
                    grade if grade in ("A", "B", "C", "U", "X") else "U",
                    int(row.get("side") or 0),
                    str(row.get("position") or ""),
                    str(row.get("reason") or ""),
                ),
            )
            added += cur.rowcount
        _rebuild_agg(con)
        con.commit()
    finally:
        con.close()
    return added


def _rebuild_agg(con: sqlite3.Connection) -> None:
    con.execute("DELETE FROM day_agg")
    con.execute(
        """INSERT INTO day_agg (symbol, front, n, volume, notional)
           SELECT symbol, front, COUNT(*), SUM(size), SUM(notional)
           FROM prints GROUP BY symbol, front"""
    )


def aggregates(folder: Path, day: str) -> list[dict]:
    path = db_path(folder, day)
    if not path.is_file():
        return []
    con = sqlite3.connect(path)
    try:
        rows = con.execute(
            "SELECT symbol, front, n, volume, notional FROM day_agg ORDER BY symbol, front"
        ).fetchall()
    finally:
        con.close()
    by: dict[str, dict] = {}
    for symbol, front, n, volume, notional in rows:
        item = by.setdefault(symbol, {"symbol": symbol, "n": 0, "notional": 0.0,
                                      "BUY": 0.0, "SELL": 0.0, "MID": 0.0, "?": 0.0,
                                      "BUY_n": 0, "SELL_n": 0, "MID_n": 0, "?_n": 0,
                                      "X": 0.0, "U": 0.0, "stale": 0.0,
                                      "X_n": 0, "U_n": 0, "stale_n": 0})
        item["n"] += int(n)
        item["notional"] += float(notional or 0)
        if front in ("BUY", "SELL", "MID", "?"):
            item[front] += float(notional or 0)
            item[f"{front}_n"] += int(n)
    con = sqlite3.connect(path)
    try:
        detail = con.execute(
            "SELECT symbol, grade, reason, notional FROM prints WHERE front='?'"
        ).fetchall()
    finally:
        con.close()
    for symbol, grade, reason, notional in detail:
        item = by.get(symbol)
        if not item:
            continue
        money = float(notional or 0)
        text = str(reason or "")
        if "stale_quote" in text:
            item["stale"] += money
            item["stale_n"] += 1
        elif grade == "X" or "outside_spread" in text or "special_condition" in text:
            item["X"] += money
            item["X_n"] += 1
        else:
            item["U"] += money
            item["U_n"] += 1
    out = []
    for item in by.values():
        total = item["notional"] or 0.0
        item["unk_share"] = (item["?"] / total) if total else None
        out.append(item)
    return out


def page_prints(folder: Path, day: str, symbol: str, *, offset: int = 0, limit: int = 100) -> dict:
    path = db_path(folder, day)
    limit = max(1, min(int(limit), 500))
    offset = max(0, int(offset))
    if not path.is_file():
        return {"day": day, "symbol": symbol, "total": 0, "offset": offset, "rows": []}
    con = sqlite3.connect(path)
    try:
        symbol = str(symbol or "").upper()
        if symbol:
            total = con.execute("SELECT COUNT(*) FROM prints WHERE symbol=?", (symbol,)).fetchone()[0]
            rows = con.execute(
                """SELECT symbol, ns, trade_id, price, size, notional, front, grade, side, position, reason
                   FROM prints WHERE symbol=? ORDER BY ns LIMIT ? OFFSET ?""",
                (symbol, limit, offset),
            ).fetchall()
        else:
            total = con.execute("SELECT COUNT(*) FROM prints").fetchone()[0]
            rows = con.execute(
                """SELECT symbol, ns, trade_id, price, size, notional, front, grade, side, position, reason
                   FROM prints ORDER BY ns LIMIT ? OFFSET ?""",
                (limit, offset),
            ).fetchall()
    finally:
        con.close()
    keys = ("symbol", "ns", "trade_id", "price", "size", "notional", "front", "grade", "side", "position", "reason")
    return {"day": str(day)[:10], "symbol": symbol, "total": int(total), "offset": offset,
            "rows": [dict(zip(keys, row)) for row in rows]}


def estimate_day(symbols: int = 12, trade_pages: int = 40, quote_pages: int = 80) -> dict:
    """Rough free-tier budget. Actual pages depend on the day; this is an upper planning figure."""
    requests = symbols * (trade_pages + quote_pages)
    minutes = requests / 180.0
    # sqlite row ~ 120 bytes before indexes; SPY/QQQ dominate.
    disk_mb = symbols * 8
    return {"symbols": symbols, "requests": requests, "minutes_at_180": round(minutes, 1),
            "disk_mb_order": disk_mb, "note": "按每只股票成交页+报价页估算，实盘以分页为准"}
