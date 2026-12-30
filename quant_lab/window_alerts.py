"""SQRC看盘自定义报警：规则、同方向连续大单、去重。

只根据看盘已经给出的大单列表判断，不改方向规则、大单门槛或 PRODUCTION_WEIGHT。
`?` / NEUT / 绑定 / 不明方向从不计入，也不打断连续。只有达到金额的相反方向才打断。
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

PRODUCTION_WEIGHT = 0.0
DISCORD_CHANNEL_ID = "1578609842476552385"
DISCORD_NEWS_CHANNEL_ID = "1586234932664074263"
MAX_RULES = 20
NOTICE_KEEP = 30
TICKER_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")
OPTION_DIRS = frozenset({"BULL", "BEAR"})
DARK_DIRS = frozenset({"BUY", "SELL"})
UNKNOWN_DIRS = frozenset({"", "?", "NEUT", "UNK", "UNKNOWN", "MID", "PIN", "NONE"})

ROOT = Path(__file__).resolve().parents[1]


def alerts_dir(root: Path | None = None) -> Path:
    env = os.environ.get("LIVE_WINDOW_ALERTS_DIR", "").strip()
    if env:
        return Path(env)
    return Path(root or ROOT) / "data" / "live_window"


def config_path(root: Path | None = None) -> Path:
    env = os.environ.get("LIVE_WINDOW_ALERTS_PATH", "").strip()
    return Path(env) if env else alerts_dir(root) / "alerts.json"


def notices_path(root: Path | None = None) -> Path:
    return alerts_dir(root) / "alert_notices.json"


def state_path(root: Path | None = None) -> Path:
    return alerts_dir(root) / "alert_state.json"


def default_config() -> dict:
    return {
        "enabled": True,
        "page_notice": True,
        "discord": False,
        "rules": [],
        "production_weight": PRODUCTION_WEIGHT,
    }


def _as_float(value, default=0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if number != number:
        return default
    return number


def _as_int(value, default=0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def normalize_symbol(raw) -> str:
    text = str(raw or "").strip().upper()
    if not text or text in {"*", "ALL", "全部"}:
        return ""
    return text if TICKER_RE.fullmatch(text) else ""


def normalize_market(raw) -> str:
    text = str(raw or "").strip().lower()
    if text in {"dark", "darkpool", "dark_pool", "暗池"}:
        return "dark"
    return "option"


def normalize_direction(market: str, raw) -> str:
    text = str(raw or "").strip().upper()
    if market == "dark":
        if text in {"BUY", "BULL", "B"}:
            return "BUY"
        if text in {"SELL", "BEAR", "S"}:
            return "SELL"
        return ""
    if text in {"BULL", "BUY", "CALL"}:
        return "BULL"
    if text in {"BEAR", "SELL", "PUT"}:
        return "BEAR"
    return ""


def clean_rule(raw: dict | None, index: int = 0) -> dict | None:
    if not isinstance(raw, dict):
        return None
    market = normalize_market(raw.get("market") or raw.get("kind"))
    direction = normalize_direction(market, raw.get("direction") or raw.get("side"))
    if not direction:
        return None
    symbol_raw = raw.get("symbol") or raw.get("ticker") or ""
    symbol = normalize_symbol(symbol_raw)
    if str(symbol_raw).strip() and not symbol:
        return None
    count = max(2, min(20, _as_int(raw.get("count") or raw.get("n"), 3)))
    minutes = max(1, min(120, _as_int(raw.get("minutes") or raw.get("window_min"), 10)))
    premium = max(0.0, _as_float(raw.get("min_premium") or raw.get("min_notional") or raw.get("premium"), 0.0))
    rule_id = str(raw.get("id") or f"r{index + 1}").strip()[:40] or f"r{index + 1}"
    enabled = raw.get("enabled")
    return {
        "id": rule_id,
        "enabled": False if enabled is False else True,
        "symbol": symbol,
        "market": market,
        "direction": direction,
        "min_premium": premium,
        "count": count,
        "minutes": minutes,
    }


def clean_config(raw: dict | None) -> dict:
    data = raw if isinstance(raw, dict) else {}
    rules = []
    seen = set()
    for i, item in enumerate(data.get("rules") or []):
        rule = clean_rule(item, i)
        if not rule:
            continue
        if rule["id"] in seen:
            rule["id"] = f"{rule['id']}-{i + 1}"
        seen.add(rule["id"])
        rules.append(rule)
        if len(rules) >= MAX_RULES:
            break
    return {
        "enabled": False if data.get("enabled") is False else True,
        "page_notice": False if data.get("page_notice") is False else True,
        "discord": True if data.get("discord") is True else False,
        "rules": rules,
        "production_weight": PRODUCTION_WEIGHT,
    }


def _atomic_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def load_config(root: Path | None = None) -> dict:
    path = config_path(root)
    if not path.is_file():
        return default_config()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return default_config()
    return clean_config(raw if isinstance(raw, dict) else {})


def save_config(raw: dict | None, root: Path | None = None) -> dict:
    cfg = clean_config(raw)
    _atomic_write(config_path(root), cfg)
    return cfg


def load_json(path: Path, fallback):
    if not path.is_file():
        return fallback
    try:
        got = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return fallback
    return got if isinstance(got, type(fallback)) else fallback


def option_direction(row: dict) -> str:
    """Only the badge shown on the page. Never fall back to internal side."""
    flow = row.get("flow") if isinstance(row.get("flow"), dict) else {}
    badge = str(flow.get("badge") or "").strip().upper()
    if badge in OPTION_DIRS:
        return badge
    return "?"


def dark_direction(row: dict) -> str:
    """Only dark.dir shown on the page. 绑定 / unk / ? never count. Never fall back to side."""
    view = row.get("dark") if isinstance(row.get("dark"), dict) else {}
    direc = str(view.get("dir") or "").strip().lower()
    if direc == "buy":
        return "BUY"
    if direc == "sell":
        return "SELL"
    return "?"


def order_premium(row: dict) -> float:
    return max(0.0, _as_float(row.get("money") or row.get("premium") or row.get("notional"), 0.0))


def order_ns(row: dict) -> int:
    ns = _as_int(row.get("ns"), 0)
    if ns > 0:
        return ns
    return 0


def order_key(row: dict) -> str:
    if row.get("id") not in (None, ""):
        return str(row.get("id"))
    return f"{row.get('ticker')}|{order_ns(row)}|{order_premium(row)}|{row.get('symbol') or ''}"


def _row_direction(market: str, row: dict) -> str:
    return dark_direction(row) if market == "dark" else option_direction(row)


def extract_orders(payload: dict | None, market: str) -> list[dict]:
    data = payload if isinstance(payload, dict) else {}
    key = "dark" if market == "dark" else "options"
    rows = data.get(key) if isinstance(data.get(key), list) else []
    out = []
    for row in rows:
        if isinstance(row, dict):
            out.append(row)
    out.sort(key=lambda r: (order_ns(r), order_key(r)))
    return out


def opposite_direction(market: str, direction: str) -> str:
    if market == "dark":
        return "SELL" if direction == "BUY" else "BUY"
    return "BEAR" if direction == "BULL" else "BULL"


def evaluate_rule(rule: dict, payload: dict | None, now_ns: int | None = None) -> list[dict]:
    """Latest qualifying streak. Time alone never creates a hit; caller decides whether it is new.

    Small orders and ? / NEUT / 绑定 are ignored and do not break the streak.
    Only an opposite-direction order that meets the amount breaks it.
    """
    del now_ns  # evaluation uses order timestamps, not the wall clock
    if not rule or not rule.get("enabled", True):
        return []
    market = rule["market"]
    want = rule["direction"]
    opposite = opposite_direction(market, want)
    symbol = rule.get("symbol") or ""
    min_prem = float(rule.get("min_premium") or 0)
    need = int(rule.get("count") or 3)
    window_ns = int(rule.get("minutes") or 10) * 60 * 1_000_000_000
    rows = extract_orders(payload, market)
    if symbol:
        rows = [r for r in rows if str(r.get("ticker") or "").upper() == symbol]
    if not rows:
        return []
    groups: dict[str, list[dict]] = {}
    if symbol:
        groups[symbol] = rows
    else:
        for row in rows:
            key = str(row.get("ticker") or "").upper()
            if key:
                groups.setdefault(key, []).append(row)
    hits = []
    for tickers, group in groups.items():
        streak: list[dict] = []
        for row in group:
            prem = order_premium(row)
            if prem < min_prem:
                continue
            direction = _row_direction(market, row)
            if direction == opposite:
                streak = []
                continue
            if direction != want:
                continue
            streak.append(row)
        if len(streak) < need:
            continue
        window_slice = streak[-need:]
        first, last = window_slice[0], window_slice[-1]
        if order_ns(first) and order_ns(last) and (order_ns(last) - order_ns(first)) > window_ns:
            continue
        hits.append(
            {
                "rule_id": rule["id"],
                "symbol": tickers,
                "market": market,
                "direction": want,
                "count": need,
                "minutes": int(rule.get("minutes") or 10),
                "min_premium": min_prem,
                "premium": order_premium(last),
                "streak_id": f"{order_key(window_slice[0])}:{order_ns(window_slice[0])}",
                "last_key": order_key(last),
                "last_ns": order_ns(last),
                "n": len(streak),
                "qualifying_keys": [order_key(r) for r in streak],
            }
        )
    return hits


def dedupe_key(event: dict) -> str:
    return "|".join(
        [
            str(event.get("rule_id") or ""),
            str(event.get("symbol") or ""),
            str(event.get("market") or ""),
            str(event.get("direction") or ""),
            str(event.get("streak_id") or ""),
        ]
    )


def format_alert_zh(event: dict) -> str:
    market = "暗池" if event.get("market") == "dark" else "期权"
    prem = float(event.get("premium") or 0)
    money = f"${prem / 1e6:.2f}M" if prem >= 1e6 else f"${prem:,.0f}"
    return (
        f"报警 {event.get('symbol') or '全部'} {market} {event.get('direction')}："
        f"{event.get('minutes')} 分钟内连续 {event.get('count')} 笔同方向大单，最近一笔 {money}。"
        "观察用，不构成投资建议。"
    )


def load_state(root: Path | None = None) -> dict:
    got = load_json(state_path(root), {})
    fired = got.get("fired") if isinstance(got.get("fired"), dict) else {}
    progress = got.get("progress") if isinstance(got.get("progress"), dict) else {}
    fingerprint = str(got.get("fingerprint") or "")
    order_keys = got.get("order_keys") if isinstance(got.get("order_keys"), list) else []
    return {"fired": fired, "progress": progress, "fingerprint": fingerprint, "order_keys": [str(k) for k in order_keys]}


def save_state(state: dict, root: Path | None = None) -> None:
    fired = state.get("fired") if isinstance(state.get("fired"), dict) else {}
    progress = state.get("progress") if isinstance(state.get("progress"), dict) else {}
    if len(fired) > 400:
        items = sorted(fired.items(), key=lambda kv: kv[1], reverse=True)[:300]
        fired = dict(items)
    _atomic_write(
        state_path(root),
        {
            "fired": fired,
            "progress": progress,
            "fingerprint": str(state.get("fingerprint") or ""),
            "order_keys": list(state.get("order_keys") or []),
        },
    )


def payload_order_keys(payload: dict | None) -> list[str]:
    data = payload if isinstance(payload, dict) else {}
    keys = []
    for market in ("option", "dark"):
        for row in extract_orders(data, market):
            keys.append(f"{market}:{order_key(row)}:{order_ns(row)}")
    return keys


def payload_fingerprint(payload: dict | None) -> str:
    return "|".join(payload_order_keys(payload))


def progress_key(rule: dict, symbol: str) -> str:
    return "|".join([str(rule.get("id") or ""), symbol, str(rule.get("market") or ""), str(rule.get("direction") or "")])


def load_notices(root: Path | None = None) -> dict:
    got = load_json(notices_path(root), {})
    rows = got.get("alerts") if isinstance(got.get("alerts"), list) else []
    return {"ok": True, "alerts": rows[-NOTICE_KEEP:], "production_weight": PRODUCTION_WEIGHT}


def append_notice(event: dict, root: Path | None = None) -> dict:
    current = load_notices(root)
    rows = list(current.get("alerts") or [])
    rows.append(
        {
            "ts": time.time(),
            "text": format_alert_zh(event),
            "rule_id": event.get("rule_id"),
            "symbol": event.get("symbol"),
            "market": event.get("market"),
            "direction": event.get("direction"),
        }
    )
    payload = {"ok": True, "alerts": rows[-NOTICE_KEEP:], "production_weight": PRODUCTION_WEIGHT}
    _atomic_write(notices_path(root), payload)
    return payload


def scan_alerts(payload: dict | None, config: dict | None = None, state: dict | None = None, now_ns: int | None = None) -> tuple[list[dict], dict]:
    """Fire only when a new order arrives. One alert per streak; re-alert after N new qualifying orders."""
    del now_ns
    cfg = clean_config(config if config is not None else default_config())
    st = state if isinstance(state, dict) else {}
    fired = dict(st.get("fired") or {})
    progress = dict(st.get("progress") or {})
    keys_now = payload_order_keys(payload)
    fingerprint = "|".join(keys_now)
    previous = str(st.get("fingerprint") or "")
    prev_keys = set(st.get("order_keys") or [])
    if not prev_keys and previous:
        prev_keys = set(previous.split("|")) if previous else set()
    new_keys = [k for k in keys_now if k not in prev_keys]
    base = {"fired": fired, "progress": progress, "fingerprint": fingerprint, "order_keys": keys_now}
    if not cfg.get("enabled"):
        return [], base
    # 只由新单触发。窗口滑动、旧单掉出列表、时间走过，都不算新单。
    if previous and not new_keys:
        return [], {"fired": fired, "progress": progress, "fingerprint": fingerprint, "order_keys": keys_now}
    events = []
    for rule in cfg.get("rules") or []:
        if not rule.get("enabled", True):
            continue
        need = int(rule.get("count") or 3)
        for hit in evaluate_rule(rule, payload):
            pkey = progress_key(rule, str(hit.get("symbol") or ""))
            prev = progress.get(pkey) if isinstance(progress.get(pkey), dict) else {}
            last_fire_ns = _as_int(prev.get("last_fire_ns"), 0)
            keys = list(hit.get("qualifying_keys") or [])
            if last_fire_ns:
                # Count qualifying orders newer than the last alert. Need N fresh ones.
                newer = 0
                rows = extract_orders(payload, rule["market"])
                symbol = str(hit.get("symbol") or "")
                for row in rows:
                    if str(row.get("ticker") or "").upper() != symbol:
                        continue
                    if order_ns(row) <= last_fire_ns:
                        continue
                    if order_premium(row) < float(rule.get("min_premium") or 0):
                        continue
                    if _row_direction(rule["market"], row) != rule["direction"]:
                        continue
                    newer += 1
                if newer < need:
                    continue
            key = dedupe_key(hit)
            if key in fired and not last_fire_ns:
                continue
            fired[key] = time.time()
            progress[pkey] = {"last_fire_ns": hit.get("last_ns") or 0, "last_key": hit.get("last_key"), "keys": keys[-need:]}
            events.append(hit)
    return events, {"fired": fired, "progress": progress, "fingerprint": fingerprint, "order_keys": keys_now}


def pid_alive(pid: int) -> bool:
    """True if pid is still running. Windows must not use os.kill(pid, 0)."""
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return int(code.value) == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def webhook_url() -> str:
    return os.environ.get("DISCORD_WEBHOOK_URL", "").strip()


def webhook_channel_id(url: str, opener=None) -> str:
    req = urllib.request.Request(url, method="GET", headers={"User-Agent": "SQRC-window-alerts"})
    open_fn = opener or urllib.request.urlopen
    with open_fn(req, timeout=10) as resp:
        payload = json.loads(resp.read().decode())
    return str(payload.get("channel_id") or "")


def post_discord(url: str, content: str, opener=None) -> None:
    body = json.dumps(
        {
            "content": content[:1900],
            "username": "SQRC看盘报警",
            "allowed_mentions": {"parse": []},
        }
    ).encode()
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={"Content-Type": "application/json", "User-Agent": "SQRC-window-alerts"},
    )
    open_fn = opener or urllib.request.urlopen
    with open_fn(req, timeout=10) as resp:
        resp.read()


_channel_ok: dict[str, Any] = {"url": "", "ok": False, "checked": 0.0}


def discord_allowed(url: str, opener=None) -> bool:
    if not url:
        return False
    now = time.time()
    if _channel_ok["url"] == url and now - float(_channel_ok["checked"] or 0) < 300:
        return bool(_channel_ok["ok"])
    try:
        channel = webhook_channel_id(url, opener=opener)
    except Exception:  # noqa: BLE001
        _channel_ok.update(url=url, ok=False, checked=now)
        return False
    ok = channel == DISCORD_CHANNEL_ID and channel != DISCORD_NEWS_CHANNEL_ID
    _channel_ok.update(url=url, ok=ok, checked=now)
    return ok


def deliver(event: dict, config: dict, root: Path | None = None, opener=None) -> dict:
    """Write a page notice and optionally Discord. Never logs the webhook URL."""
    result = {"notice": False, "discord": False, "discord_skip": ""}
    cfg = clean_config(config)
    if cfg.get("page_notice"):
        append_notice(event, root=root)
        result["notice"] = True
    if not cfg.get("discord"):
        result["discord_skip"] = "off"
        return result
    url = webhook_url()
    if not url:
        result["discord_skip"] = "missing"
        return result
    if not discord_allowed(url, opener=opener):
        result["discord_skip"] = "channel"
        return result
    try:
        post_discord(url, format_alert_zh(event), opener=opener)
        result["discord"] = True
    except Exception as exc:  # noqa: BLE001
        result["discord_skip"] = type(exc).__name__
    return result


def fetch_json(base: str, path: str, timeout: float = 2.0) -> dict:
    req = urllib.request.Request(
        base.rstrip("/") + path,
        headers={"Host": base.split("://", 1)[-1], "Cache-Control": "no-store"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    got = json.loads(raw.decode("utf-8"))
    return got if isinstance(got, dict) else {}
