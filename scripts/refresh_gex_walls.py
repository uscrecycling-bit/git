"""刷新实时窗口的期权墙缓存 → data/gex_levels.json（用已订阅的 Alpaca，不另花钱）。看盘开着时会自己定时运行。

python scripts/refresh_gex_walls.py [--tickers TSLA NVDA SPY ...] [--offline]

- 用 Alpaca 合约接口的未平仓 + 期权快照的波动率（45 天内到期）算每个标的的 Call 墙、Put 墙、Gamma 翻转位和净 GEX；取不到再用雅虎。
- 不用 Cboe：它的网站拒绝程序读取（403，2026-12-29 实测），不绕。
- 墙 = 持仓 × Gamma 最大的行权价：Call 只看现价上方，Put 只看现价下方。未平仓是上一交易日的数。
- 同一次取数还算出各到期日、各价位的 Put / Call 持仓 → data/live_window/oi/<代码>.json（“多空”和“个股”页用）。
- 只存算好的汇总，不存原始期权链。
- 没装 yfinance、没网或某个标的抓取失败时，自动退回仓库里已有的 data/options_daily 和 data/options_chain 汇总。
- --offline 只用仓库里已有的数据，不联网。
- 实时窗口（scripts/live_window.py）没有这个文件也能正常运行。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from quant_lab import live_tape as lt  # noqa: E402


DEFAULT = ["TSLA", "NVDA", "SPY", "QQQ", "IWM", "SMH", "AAPL", "MSFT", "META", "GOOGL", "AMZN", "SPCX", "SPX", "NDX"]
YAHOO = {"SPX": "^SPX", "NDX": "^NDX", "VIX": "^VIX", "RUT": "^RUT"}


def _gamma(s: float, k: float, t: float, iv: float, r: float = 0.04) -> float:
    if t <= 0 or iv <= 0 or s <= 0 or k <= 0:
        return 0.0
    d1 = (math.log(s / k) + (r + iv * iv / 2) * t) / (iv * math.sqrt(t))
    return math.exp(-d1 * d1 / 2) / math.sqrt(2 * math.pi) / (s * iv * math.sqrt(t))


def walls_from_chain(rows: list[dict], spot: float) -> dict | None:
    """rows: type(call/put)、strike、openInterest、impliedVolatility、dte。做市商假设：客户卖出的 Call 在做市商手里（正），Put 为负。"""
    rows = [r for r in rows if r["strike"] > 0 and r["openInterest"] > 0 and 0.5 * spot < r["strike"] < 1.5 * spot and r["dte"] <= 45]
    if not rows or sum(r["openInterest"] for r in rows) < 1000:
        return None
    call_oi: dict[float, float] = {}
    put_oi: dict[float, float] = {}
    gex: dict[float, float] = {}
    call_gex: dict[float, float] = {}
    put_gex: dict[float, float] = {}
    for r in rows:
        k = float(r["strike"])
        g = _gamma(spot, k, max(r["dte"], 0.5) / 365, r["impliedVolatility"]) * r["openInterest"] * 100 * spot * spot * 0.01
        if r["type"] == "call":
            call_oi[k] = call_oi.get(k, 0) + r["openInterest"]
            call_gex[k] = call_gex.get(k, 0) + g
            gex[k] = gex.get(k, 0) + g
        else:
            put_oi[k] = put_oi.get(k, 0) + r["openInterest"]
            put_gex[k] = put_gex.get(k, 0) + g
            gex[k] = gex.get(k, 0) - g
    above = {k: v for k, v in call_gex.items() if k >= spot} or call_gex
    below = {k: v for k, v in put_gex.items() if k <= spot} or put_gex
    call_wall = max(above, key=above.get) if above else (max(call_oi, key=call_oi.get) if call_oi else None)
    put_wall = max(below, key=below.get) if below else (max(put_oi, key=put_oi.get) if put_oi else None)
    flip = None
    cum = 0.0
    prev = None
    for k in sorted(gex):
        before = cum
        cum += gex[k]
        if prev is not None and before < 0 <= cum:
            flip = k
            break
        prev = k
    return {"spot": round(spot, 2), "call_wall": call_wall, "put_wall": put_wall, "gamma_flip": flip,
            "net_gex": round(sum(gex.values()), 2)}


OCC = re.compile(r"^[A-Z0-9.]+?(\d{6})([CP])(\d{8})$")


def rows_from_chain(js: dict) -> tuple[list[dict], float | None, str]:
    """期权链 → walls_from_chain 要的行、现价、日期。字段不全的合约跳过，不补。"""
    data = js.get("data") or {}
    day = str(js.get("timestamp") or "")[:10]
    try:
        spot = float(data.get("current_price") or data.get("close"))
        today = datetime.strptime(day, "%Y-%m-%d").date()
    except (TypeError, ValueError):
        return [], None, ""
    rows = []
    for o in data.get("options") or []:
        m = OCC.match(str(o.get("option") or ""))
        try:
            oi, iv = float(o.get("open_interest") or 0), float(o.get("iv") or 0)
        except (TypeError, ValueError):
            continue
        if not m or oi <= 0 or iv <= 0:
            continue
        dte = (datetime.strptime(m[1], "%y%m%d").date() - today).days
        if dte >= 0:
            rows.append({"type": "call" if m[2] == "C" else "put", "strike": int(m[3]) / 1000, "openInterest": oi,
                         "impliedVolatility": iv, "dte": dte})
    return rows, spot, day


OI_DAYS = 120      # 多空日历看多远
OI_SPAN = 0.15     # 每个价位的持仓只留现价上下 15%


def oi_detail(js: dict) -> dict | None:
    """各到期日、各价位的 Put / Call 未平仓（派生汇总，不留合约明细）。未平仓是上一交易日收盘的数。

    每个到期日的墙 = 该到期日未平仓最多的行权价：Call 只看现价上方，Put 只看现价下方。"""
    data = js.get("data") or {}
    try:
        spot = float(data.get("current_price") or data.get("close"))
        today = datetime.strptime(str(js.get("timestamp") or "")[:10], "%Y-%m-%d").date()
    except (TypeError, ValueError):
        return None
    total: dict[str, list] = {}
    strikes: dict[str, dict] = {}
    for o in data.get("options") or []:
        m = OCC.match(str(o.get("option") or ""))
        try:
            oi = int(float(o.get("open_interest") or 0))
            exp = datetime.strptime(m[1], "%y%m%d").date() if m else None
        except (TypeError, ValueError):
            continue
        if exp is None or oi <= 0 or not 0 <= (exp - today).days <= OI_DAYS:
            continue
        i, day, k = (0 if m[2] == "P" else 1), exp.isoformat(), int(m[3]) / 1000
        total.setdefault(day, [0, 0])[i] += oi
        if abs(k / spot - 1) <= OI_SPAN:
            strikes.setdefault(day, {}).setdefault(k, [0, 0])[i] += oi
    if not total:
        return None
    out = []
    for day in sorted(total):
        near = strikes.get(day, {})
        puts = {k: v[0] for k, v in near.items() if k <= spot and v[0]}
        calls = {k: v[1] for k, v in near.items() if k >= spot and v[1]}
        out.append({"exp": day, "put_oi": total[day][0], "call_oi": total[day][1],
                    "put_wall": max(puts, key=puts.get) if puts else None,
                    "call_wall": max(calls, key=calls.get) if calls else None,
                    "strikes": [[k, *near[k]] for k in sorted(near)]})
    return {"as_of": today.isoformat(), "spot": round(spot, 2), "expiries": out}


def alpaca_chain(ticker: str, today=None) -> dict:
    """未平仓（合约接口，上一交易日收盘的数）+ 波动率（期权快照）+ 现价，拼成 rows_from_chain / oi_detail 用的样子。"""
    from quant_lab import alpaca_data as ad
    from quant_lab import alpaca_options as ao
    from quant_lab import option_flow as of

    day = today or datetime.now(ZoneInfo("America/New_York")).date()
    got = [c for page in ao._contract_pages(ticker, day, day + timedelta(days=OI_DAYS), "active") for c in page]
    oi = {c["symbol"]: c for c in got if c.get("open_interest") is not None}
    if not oi:
        raise RuntimeError(f"Alpaca 没有未平仓（合约 {len(got)} 个）")
    from quant_lab.alpaca_tier import option_feed, stock_feed
    trade = (ad._get(f"{ad.BASE}/{ticker}/trades/latest", {"feed": stock_feed()}) or {}).get("trade") or {}
    iv = {}
    near = {"feed": option_feed(), "limit": 1000, "expiration_date_lte": (day + timedelta(days=45)).isoformat()}
    for page in ad._paged(f"{of.BASE}/snapshots/{ticker}", near, "snapshots"):
        for sym, snap in (page or {}).items():
            iv[sym] = (snap or {}).get("impliedVolatility")
    dates = sorted({str(c.get("open_interest_date") or "") for c in oi.values()} - {""})
    return {"timestamp": day.isoformat(), "oi_date": dates[-1] if dates else "",
            "data": {"current_price": trade.get("p"),
                     "options": [{"option": sym, "open_interest": c["open_interest"], "iv": iv.get(sym)} for sym, c in oi.items()]}}


def fetch_alpaca(ticker: str) -> dict:
    js = alpaca_chain(ticker)
    rows, spot, day = rows_from_chain(js)
    got = walls_from_chain(rows, spot) if spot else None
    if not got:  # 说清楚为什么没用上，不能悄悄换成旧数据
        raise RuntimeError(f"{len(js['data']['options'])} 个合约，有波动率 {len(rows)} 个，现价 {spot}")
    return got | {"as_of": day, "oi_date": js["oi_date"], "source": "alpaca", "detail": (oi_detail(js) or {}) | {"oi_date": js["oi_date"]}}


def write_json(path: Path, body: dict) -> None:
    """先写临时文件再换上：看盘可能正在读。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(body, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, path)


def previous_totals(old: dict | None, new: dict) -> dict | None:
    """上一个持仓日各到期日的合计，用来算“比前一天多了多少”。同一天重算不能把对比冲掉；日期不明就不比。"""
    if not isinstance(old, dict) or not old.get("oi_date") or not new.get("oi_date"):
        return None
    if old["oi_date"] == new["oi_date"]:
        return old.get("prev")
    if old["oi_date"] > new["oi_date"]:
        return None
    return {"oi_date": old["oi_date"], "totals": {e["exp"]: [e["put_oi"], e["call_oi"]] for e in old.get("expiries") or []}}


def save_details(details: dict[str, dict]) -> None:
    """每只股票一个小文件，画面打开哪只才读哪只。取不到的保留上一份（里面有日期）。"""
    for t, d in details.items():
        path = ROOT / "data" / "live_window" / "oi" / f"{t}.json"
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            old = None
        write_json(path, {"ticker": t, "source": "alpaca"} | d | {"prev": previous_totals(old, d)})


def fetch_yahoo(ticker: str) -> dict | None:
    import yfinance as yf

    tk = yf.Ticker(YAHOO.get(ticker, ticker))
    h = tk.history(period="5d", auto_adjust=False)
    if h.empty:
        return None
    spot = float(h["Close"].iloc[-1])
    today = datetime.now().date()
    rows = []
    for exp in tk.options[:10]:
        dte = (datetime.strptime(exp, "%Y-%m-%d").date() - today).days
        if dte > 45:
            break
        ch = tk.option_chain(exp)
        for kind, df in (("call", ch.calls), ("put", ch.puts)):
            for _, r in df.iterrows():
                rows.append({"type": kind, "strike": float(r["strike"]), "openInterest": float(r.get("openInterest") or 0),
                             "impliedVolatility": float(r.get("impliedVolatility") or 0), "dte": max(dte, 0)})
    got = walls_from_chain(rows, spot)
    if got:
        got["as_of"] = h.index[-1].strftime("%Y-%m-%d")
    return got


def main() -> int:
    home = os.environ.get("SQRC_HOME") or str(Path.home() / "sqrc")
    os.environ.setdefault("SQRC_RATE_BUDGET_PATH", str(Path(home) / "logs" / "alpaca-rate-budget.json"))
    os.environ.setdefault("APCA_REST_PER_MIN", "180")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="*", default=DEFAULT)
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    out: dict[str, dict] = {}
    details: dict[str, dict] = {}
    notes: list[str] = []
    if not a.offline:
        for t in a.tickers:
            try:
                got = fetch_alpaca(t.upper())
                if got:
                    if got.get("detail"):
                        details[t.upper()] = got["detail"]
                    out[t.upper()] = {k: v for k, v in got.items() if k != "detail"}
            except Exception as e:  # noqa: BLE001
                notes.append(f"{t} Alpaca 没取到：{str(e)[:80] or type(e).__name__}")
    if not a.offline and any(t.upper() not in out for t in a.tickers):
        try:
            import yfinance  # noqa: F401
        except Exception:  # noqa: BLE001
            notes.append("没装 yfinance，改用仓库里已有的期权汇总")
            a.offline = True
    if not a.offline:
        for t in [t for t in a.tickers if t.upper() not in out]:
            try:
                got = fetch_yahoo(t.upper())
                if got:
                    out[t.upper()] = got | {"source": "yahoo"}
                else:
                    notes.append(f"{t}：雅虎没有可用的未平仓量")
            except Exception as e:  # noqa: BLE001
                notes.append(f"{t}：{str(e)[:80]}")
    path = ROOT / "data" / lt.GEX_JSON
    previous: dict = {}
    if path.is_file():  # 上一次刷新的结果：雅虎这次没抓到的标的先沿用
        try:
            previous = json.loads(path.read_text(encoding="utf-8-sig")).get("walls", {})
        except Exception:  # noqa: BLE001
            previous = {}
    # 仓库里的每日汇总（options_daily / options_chain）；不删现有文件，看盘可能正在读
    cached = lt.load_gex_walls(ROOT, use_cache=False)
    for t in a.tickers:
        t = t.upper()
        if t in out:
            continue
        if t in cached:
            out[t] = {k: v for k, v in cached[t].items() if k != "ticker"}
        elif isinstance(previous.get(t), dict):
            out[t] = previous[t]
    if not out:
        print("没有可用的期权墙数据，不写文件。", "；".join(notes))
        return 1
    day = max((str(w.get("as_of") or "") for w in out.values()), default="")
    write_json(path, {"as_of": day, "walls": out})
    save_details(details)
    print(f"写入 {path}：{len(out)} 只" + ("；" + "；".join(notes) if notes else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
