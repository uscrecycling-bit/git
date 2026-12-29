"""富途期权异动（特大单）只读接入，给看盘的“富途”页用。

- 走本机 OpenD 网关（默认 127.0.0.1:11111），只调用行情接口 get_option_event；不导入交易接口。
- 富途名单约晚 15 分钟，只收特大单；页面必须写明“延迟”，不能当实时。
- 只放内存，不落盘、不进仓库：重启后重新向富途取当天名单。
- 和 Alpaca 的大单分开显示，不参与评分（权重 0）。
"""
from __future__ import annotations

import math
import os
import socket
import threading
import time
from datetime import datetime
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
PRODUCTION_WEIGHT = 0.0
POLL_SECONDS = 60.0  # 限制是 30 秒 60 次，这里每分钟最多两次首页请求
IDLE_SECONDS = 300.0
PAGE_SIZE = 300
MAX_PAGES = 5
INDEX_CODES = {"SPX": "US..SPX", "SPXW": "US..SPX", "NDX": "US..NDX", "VIX": "US..VIX", "RUT": "US..RUT"}
STATES = {
    "off": "还没启动",
    "not_installed": "电脑还没装富途接口包（futu-api）",
    "opend_down": "没连上富途 OpenD：请打开 OpenD 并登录",
    "connecting": "正在连接富途 OpenD",
    "ok": "已连接 · 约晚 15 分钟",
    "error": "富途返回错误",
}


def _num(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def futu_codes(symbols) -> tuple[list[str], list[str]]:
    """自选股 → (个股/ETF 代码, 指数代码)。"""
    stocks, index = [], []
    for s in symbols or []:
        s = str(s).strip().upper()
        if not s:
            continue
        box, code = (index, INDEX_CODES[s]) if s in INDEX_CODES else (stocks, f"US.{s}")
        if code not in box:
            box.append(code)
    return stocks, index


def direction(ticker_type, option_type, strategy) -> str:
    """单腿才给方向；组合、中间成交、缺字段一律 ?。"""
    if strategy != "SINGLE_LEG":
        return "?"
    buy = {"BUY": True, "SELL": False}.get(ticker_type)
    call = {"CALL": True, "PUT": False}.get(option_type)
    if buy is None or call is None:
        return "?"
    return "BULL" if buy == call else "BEAR"


def normalize(event: dict) -> dict | None:
    ts, price, size = _num(event.get("fill_timestamp")), _num(event.get("price")), _num(event.get("volume"))
    if ts is None or price is None or size is None:
        return None
    when = datetime.fromtimestamp(ts, NY)
    owner = str(event.get("owner_code") or "").split(".")[-1]
    strategy = str(event.get("strategy_type") or "")
    side = str(event.get("ticker_type") or "")
    kind = str(event.get("option_type") or "")
    orders = event.get("order_type_list")
    orders = [str(x) for x in orders if x not in (None, "N/A", "NORMAL")] if isinstance(orders, (list, tuple)) else []
    row = {
        "ts": ts, "day": when.date().isoformat(), "time": when.strftime("%H:%M:%S"), "symbol": owner,
        "contract": str(event.get("option_code") or ""), "type": kind, "strike": _num(event.get("strike_price")),
        "expiry": str(event.get("strike_time") or "")[:10], "size": int(size), "price": price,
        "bid": _num(event.get("bid_price")), "ask": _num(event.get("ask_price")),
        "premium": _num(event.get("turnover")), "side": side, "oi": _num(event.get("total_open_interest")),
        "leg": {"SINGLE_LEG": "single", "MULTI_LEG": "multi"}.get(strategy, "?"), "tags": orders,
        "direction": direction(side, kind, strategy),
    }
    # 富途自己的情绪标签和买卖方向打架时，不猜。
    said = {"BULLISH": "BULL", "BEARISH": "BEAR"}.get(str(event.get("sentiment") or ""))
    if said and row["direction"] in ("BULL", "BEAR") and said != row["direction"]:
        row["direction"] = "?"
    return row


def summarize(rows: list[dict]) -> list[dict]:
    out: dict[str, dict] = {}
    for r in rows:
        s = out.setdefault(r["symbol"], {"symbol": r["symbol"], "bull_n": 0, "bull": 0.0, "bear_n": 0, "bear": 0.0,
                                         "unknown_n": 0, "multi_n": 0})
        if r["leg"] == "multi":
            s["multi_n"] += 1
        elif r["direction"] in ("BULL", "BEAR"):
            k = r["direction"].lower()
            s[k + "_n"] += 1
            s[k] += r["premium"] or 0.0
        else:
            s["unknown_n"] += 1
    return sorted(out.values(), key=lambda s: -(s["bull"] + s["bear"]))


def port_open(host: str, port: int, timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


class OpenDClient:
    """futu-api 的薄封装。OpenQuoteContext 在网关没开时会一直重试，所以先探端口。"""

    def __init__(self, host="127.0.0.1", port=11111):
        import futu  # 可选依赖：没装时看盘照常运行

        self.futu = futu
        self.ctx = futu.OpenQuoteContext(host=host, port=port)

    def page(self, codes, index: bool, page: str):
        f = self.futu
        flt = f.OptionEventFilter(f.EventIndicatorType.OWNER_LIST, security_list=list(codes))
        market = f.OptionMarket.US_INDEX if index else f.OptionMarket.US_SECURITY
        ret, data = self.ctx.get_option_event(market, count=PAGE_SIZE, page=page or None, filter_list=[flt])
        if ret != f.RET_OK:
            raise RuntimeError(str(data)[:200])
        return data["event_list"].to_dict("records"), data.get("next_page") or ""

    def close(self):
        self.ctx.close()


class FutuOptionFeed:
    def __init__(self, symbols, host=None, port=None, client=OpenDClient, probe=port_open, clock=time.time):
        self.symbols = symbols
        self.host = host or os.environ.get("FUTU_OPEND_HOST") or "127.0.0.1"
        self.port = int(port or os.environ.get("FUTU_OPEND_PORT") or 11111)
        self._client_cls, self._probe, self._clock = client, probe, clock
        self._client = None
        self._lock = threading.Lock()
        self._state, self._detail = "off", ""
        self._rows: list[dict] = []
        self._day = ""
        self._last_ok = None
        self._truncated = False
        self._thread = None

    def _set(self, state: str, detail: str = "") -> None:
        with self._lock:
            self._state, self._detail = state, detail

    def _drop(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            try:
                client.close()
            except Exception:  # noqa: BLE001
                pass

    def _fetch(self, codes, index: bool, day: str) -> tuple[list[dict], bool]:
        rows, page = [], ""
        for _ in range(MAX_PAGES):
            events, following = self._client.page(codes, index, page)
            got = [r for r in map(normalize, events) if r]
            rows += [r for r in got if r["day"] == day]
            if not following or following == page or any(r["day"] < day for r in got):
                return rows, False
            page = following
        return rows, True

    def poll(self) -> bool:
        """取一次当天全部名单并整批替换；失败保留上次结果并说明原因。"""
        try:
            if self._client is None:
                if not self._probe(self.host, self.port):
                    self._set("opend_down")
                    return False
                self._set("connecting")
                self._client = self._client_cls(self.host, self.port)
            day = datetime.fromtimestamp(self._clock(), NY).date().isoformat()
            rows, cut = [], False
            for codes, index in zip(futu_codes(self.symbols()), (False, True)):
                if codes:
                    got, more = self._fetch(codes, index, day)
                    rows, cut = rows + got, cut or more
        except ImportError:
            self._set("not_installed")
            return False
        except Exception as exc:  # noqa: BLE001 - 富途断线不能影响看盘
            self._drop()
            self._set("error", str(exc)[:200])
            return False
        rows.sort(key=lambda r: -r["ts"])
        with self._lock:
            self._rows, self._day, self._truncated = rows, day, cut
            self._last_ok, self._state, self._detail = self._clock(), "ok", ""
        return True

    def _wait(self) -> float:
        now = datetime.fromtimestamp(self._clock(), NY)
        busy = now.weekday() < 5 and 9 * 60 + 30 <= now.hour * 60 + now.minute <= 16 * 60 + 45
        return POLL_SECONDS if busy else IDLE_SECONDS

    def start(self, stop: threading.Event) -> None:
        if self._thread and self._thread.is_alive():
            return

        def run():
            while not stop.is_set():
                ok = self.poll()
                stop.wait(self._wait() if ok else POLL_SECONDS)
            self._drop()

        self._thread = threading.Thread(target=run, name="sqrc-futu-options", daemon=True)
        self._thread.start()

    def payload(self) -> dict:
        today = datetime.fromtimestamp(self._clock(), NY).date().isoformat()
        with self._lock:
            rows = self._rows if self._day == today else []
            state, detail, last, cut = self._state, self._detail, self._last_ok, self._truncated
        return {"state": state, "message": STATES.get(state, state), "detail": detail, "source": "futu",
                "delayed": True, "delay_note": "约晚 15 分钟", "weight": PRODUCTION_WEIGHT, "day": today,
                "last_ok": last, "age": None if last is None else max(0.0, self._clock() - last),
                "truncated": cut and bool(rows), "n": len(rows), "summary": summarize(rows), "rows": rows}


def empty_payload() -> dict:
    return FutuOptionFeed(lambda: []).payload()
