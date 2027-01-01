"""Custom SQRC看盘 alerts. Matching is O(new rows); Discord is rate-limited.

Runs off the live ingest hot path. Replay / backfill / history never push.
Secrets stay in DISCORD_WEBHOOK_URL. Channel is fixed. PRODUCTION_WEIGHT = 0.0.
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path

from quant_lab.live_monitor import (
    dark_pool_large_order_threshold,
    dark_pool_unusual_threshold,
    option_large_order_threshold,
    option_unusual_threshold,
)
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT
from quant_lab.stream_health import sanitize_error

assert PRODUCTION_WEIGHT == 0.0

DISCORD_CHANNEL_ID = "1578609842476552385"
WATCHLIST = ("QQQ", "SPY", "IWM", "TSLA", "SPCX", "SPX", "MU", "GOOGL", "NVDA", "AVGO", "VST", "SMH")
TYPES = ("option_large", "option_unusual", "dark_large", "dark_unusual")
DIRECTIONS = ("", "BUY", "SELL", "BULL", "BEAR")
SEEN_CAP = 4000
QUEUE_CAP = 32
PUSH_PER_MIN = 6
TOAST_KEEP = 20
HISTORY_AGE_S = 120.0
CONFIG_NAME = "alerts.json"


def default_threshold(kind: str, symbol: str) -> float:
    if kind == "option_large":
        return float(option_large_order_threshold(symbol))
    if kind == "option_unusual":
        return float(option_unusual_threshold(symbol))
    if kind == "dark_unusual":
        return float(dark_pool_unusual_threshold(symbol))
    return float(dark_pool_large_order_threshold(symbol))


def default_config() -> dict:
    rules = []
    for symbol in WATCHLIST:
        rules.append({
            "id": f"{symbol}-option_large",
            "symbol": symbol,
            "type": "option_large",
            "threshold": default_threshold("option_large", symbol),
            "direction": "",
            "enabled": True,
        })
        rules.append({
            "id": f"{symbol}-option_unusual",
            "symbol": symbol,
            "type": "option_unusual",
            "threshold": default_threshold("option_unusual", symbol),
            "direction": "",
            "enabled": True,
        })
        rules.append({
            "id": f"{symbol}-dark_large",
            "symbol": symbol,
            "type": "dark_large",
            "threshold": default_threshold("dark_large", symbol),
            "direction": "",
            "enabled": True,
        })
        rules.append({
            "id": f"{symbol}-dark_unusual",
            "symbol": symbol,
            "type": "dark_unusual",
            "threshold": default_threshold("dark_unusual", symbol),
            "direction": "",
            "enabled": True,
        })
    return {
        "discord": True,
        "watchlist": list(WATCHLIST),
        "rules": rules,
        "production_weight": PRODUCTION_WEIGHT,
    }


def config_path(data_root: Path) -> Path:
    env = os.environ.get("LIVE_WINDOW_ALERTS_PATH", "").strip()
    return Path(env) if env else Path(data_root) / CONFIG_NAME


def load_config(path: Path) -> dict:
    if not path.is_file():
        return default_config()
    try:
        got = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default_config()
    return normalize_config(got)


def normalize_config(raw: dict | None) -> dict:
    base = default_config()
    if not isinstance(raw, dict):
        return base
    watch = []
    for item in raw.get("watchlist") or base["watchlist"]:
        name = str(item or "").strip().upper()
        if name and name not in watch:
            watch.append(name)
    rules = []
    for i, row in enumerate(raw.get("rules") or []):
        if not isinstance(row, dict):
            continue
        symbol = str(row.get("symbol") or "").strip().upper()
        kind = str(row.get("type") or "").strip()
        if not symbol or kind not in TYPES:
            continue
        direction = str(row.get("direction") or "").strip().upper()
        if direction not in DIRECTIONS:
            direction = ""
        try:
            threshold = float(row.get("threshold"))
        except (TypeError, ValueError):
            threshold = default_threshold(kind, symbol)
        rules.append({
            "id": str(row.get("id") or f"{symbol}-{kind}-{i}"),
            "symbol": symbol,
            "type": kind,
            "threshold": max(0.0, threshold),
            "direction": direction,
            "enabled": bool(row.get("enabled", True)),
        })
    if not rules:
        rules = base["rules"]
    return {
        "discord": bool(raw.get("discord", True)),
        "watchlist": watch or list(WATCHLIST),
        "rules": rules,
        "production_weight": PRODUCTION_WEIGHT,
    }


def save_config(path: Path, raw: dict) -> dict:
    got = normalize_config(raw)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(got, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return got


def option_direction(row: dict) -> str:
    badge = str(((row.get("flow") or {}).get("badge") or "")).upper()
    if badge in {"BULL", "BEAR"}:
        return badge
    return ""


def dark_direction(row: dict) -> str:
    d = str(((row.get("dark") or {}).get("dir") or "")).lower()
    if d == "buy":
        return "BUY"
    if d == "sell":
        return "SELL"
    return ""


def is_history_row(row: dict, *, now: float | None = None) -> bool:
    if row.get("replay") or row.get("backfill") or row.get("reconciled"):
        return True
    source = str(row.get("source") or row.get("flow_source") or "")
    if source in {"after_close_reconcile", "replay", "history", "backfill"}:
        return True
    if (row.get("dark") or {}).get("delayed") or row.get("is_delayed"):
        # Delayed dark prints can still toast live, but backfilled history is skipped by age.
        pass
    ns = row.get("ns")
    stamp = time.time() if now is None else float(now)
    try:
        if ns:
            age = stamp - (int(ns) / 1_000_000_000)
            if age > HISTORY_AGE_S:
                return True
    except (TypeError, ValueError):
        pass
    return False


def row_id(kind: str, row: dict) -> str:
    return f"{kind}:{row.get('id') or row.get('trade_id') or row.get('ns')}:{row.get('ticker')}:{row.get('money')}"


def match_rule(rule: dict, row: dict, *, option: bool) -> bool:
    if not rule.get("enabled", True):
        return False
    ticker = str(row.get("ticker") or "").upper()
    want = str(rule.get("symbol") or "").upper()
    if want not in {"*", ticker} and not (want == "SPX" and ticker in {"SPX", "SPXW"}):
        return False
    kind = rule["type"]
    if option and kind not in {"option_large", "option_unusual"}:
        return False
    if (not option) and kind not in {"dark_large", "dark_unusual"}:
        return False
    try:
        money = float(row.get("money") or 0)
    except (TypeError, ValueError):
        return False
    if money < float(rule.get("threshold") or 0):
        return False
    direction = str(rule.get("direction") or "")
    if not direction:
        return True
    got = option_direction(row) if option else dark_direction(row)
    if direction in {"BULL", "BEAR"}:
        return option and got == direction
    if direction in {"BUY", "SELL"}:
        return (not option) and got == direction
    return False


class AlertEngine:
    """Bounded, de-duplicated matcher. Discord work stays on this object, not Tape."""

    def __init__(self, *, push_per_min: int = PUSH_PER_MIN, queue_cap: int = QUEUE_CAP):
        self.push_per_min = max(1, int(push_per_min))
        self.queue_cap = max(1, int(queue_cap))
        self._lock = threading.Lock()
        self._seen: deque[str] = deque(maxlen=SEEN_CAP)
        self._seen_set: set[str] = set()
        self._push_at: deque[float] = deque()
        self.toasts: deque[dict] = deque(maxlen=TOAST_KEEP)
        self.seeded = False

    def seed(self, payload: dict) -> None:
        with self._lock:
            for row in payload.get("options") or []:
                self._remember(row_id("o", row))
            for row in payload.get("dark") or []:
                self._remember(row_id("d", row))
            self.seeded = True

    def _remember(self, key: str) -> bool:
        if key in self._seen_set:
            return False
        if len(self._seen) == self._seen.maxlen:
            old = self._seen[0]
            self._seen_set.discard(old)
        self._seen.append(key)
        self._seen_set.add(key)
        return True

    def evaluate(self, payload: dict, config: dict, *, now: float | None = None, live: bool = True) -> list[dict]:
        stamp = time.time() if now is None else float(now)
        if not live:
            return []
        hits = []
        rules = [r for r in (config.get("rules") or []) if r.get("enabled", True)]
        watch = {str(s).upper() for s in (config.get("watchlist") or WATCHLIST)}
        with self._lock:
            if not self.seeded:
                for row in payload.get("options") or []:
                    self._remember(row_id("o", row))
                for row in payload.get("dark") or []:
                    self._remember(row_id("d", row))
                self.seeded = True
                return []
            for row in payload.get("options") or []:
                ticker = str(row.get("ticker") or "").upper()
                if watch and ticker not in watch and ticker not in {"SPXW"}:
                    continue
                key = row_id("o", row)
                if not self._remember(key):
                    continue
                if is_history_row(row, now=stamp):
                    continue
                for rule in rules:
                    if match_rule(rule, row, option=True):
                        hits.append(self._event(rule, row, option=True, now=stamp))
                        break
            for row in payload.get("dark") or []:
                ticker = str(row.get("ticker") or "").upper()
                if watch and ticker not in watch:
                    continue
                key = row_id("d", row)
                if not self._remember(key):
                    continue
                if is_history_row(row, now=stamp):
                    continue
                for rule in rules:
                    if match_rule(rule, row, option=False):
                        hits.append(self._event(rule, row, option=False, now=stamp))
                        break
            for hit in hits:
                self.toasts.appendleft(hit)
        return hits

    def _event(self, rule: dict, row: dict, *, option: bool, now: float) -> dict:
        direction = option_direction(row) if option else dark_direction(row)
        money = float(row.get("money") or 0)
        title = f"{row.get('ticker')} {'期权' if option else '暗池'} {direction or '?'} ${money:,.0f}"
        return {
            "id": row_id("o" if option else "d", row),
            "rule_id": rule.get("id"),
            "symbol": row.get("ticker"),
            "type": rule.get("type"),
            "direction": direction,
            "money": money,
            "time": row.get("time"),
            "title": title,
            "at": now,
        }

    def allow_push(self, now: float | None = None) -> bool:
        stamp = time.time() if now is None else float(now)
        with self._lock:
            while self._push_at and stamp - self._push_at[0] > 60.0:
                self._push_at.popleft()
            if len(self._push_at) >= self.push_per_min:
                return False
            self._push_at.append(stamp)
            return True

    def recent(self) -> list[dict]:
        with self._lock:
            return list(self.toasts)


def webhook_channel_id(url: str) -> str:
    req = urllib.request.Request(url, method="GET", headers={"User-Agent": "sqrc-window-alerts"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        payload = json.loads(resp.read().decode())
    return str(payload.get("channel_id") or "")


def post_discord(content: str, *, dry_run: bool = False) -> str:
    url = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
    if dry_run or not url:
        return "discord skipped"
    try:
        channel = webhook_channel_id(url)
    except Exception as exc:  # noqa: BLE001
        return f"discord channel check failed: {type(exc).__name__}"
    if channel != DISCORD_CHANNEL_ID:
        return "discord refused: webhook is not the SQRC alert channel"
    body = json.dumps({
        "content": content[:1900],
        "username": "SQRC看盘提醒",
        "allowed_mentions": {"parse": []},
    }).encode()
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={"Content-Type": "application/json", "User-Agent": "sqrc-window-alerts"},
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            resp.read()
    except Exception as exc:  # noqa: BLE001
        return "discord failed: " + sanitize_error(exc)
    return "discord sent"
