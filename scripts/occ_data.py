"""OCC（美国期权清算公司）免费批量数据（用户 2026-12-06：“接通 OCC”）。在 GitHub Actions 上跑（本地沙箱连不上 OCC）。

子命令：
  probe     试几个批量接口，打印返回的开头，确认格式和历史长度（只打印公开统计数的表头）
  oi        每日未平仓量汇总（期权系列查询，OCC 上一交易日数）：约 600 只（指数 + 流动池），
            总看涨 / 看跌未平仓、未平仓 P/C、60 天内看涨墙 / 看跌墙 → Release occ_oi.parquet。
            OCC 只给当前数、没有历史，所以每天存一份攒历史。
  （按账户类型的成交量接口只给百分比、只回溯 2 年，暂不接。）
只存 OCC 公开的汇总统计数。
"""
from __future__ import annotations

import io
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://marketdata.theocc.com"
HDR = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) SQRC research", "Accept": "text/csv,text/plain,*/*"}
T0 = time.time()
BUDGET = float(os.environ.get("OCC_BUDGET_MIN", "100")) * 60


def _get(path: str, params: dict) -> requests.Response | None:
    try:
        r = requests.get(f"{BASE}/{path}", params=params, headers=HDR, timeout=60)
        return r
    except Exception as e:  # noqa: BLE001
        print(f"[OCC] {path} 异常 {type(e).__name__}")
        return None


def probe() -> int:
    d = (pd.Timestamp.today() - pd.tseries.offsets.BDay(2)).strftime("%Y%m%d")
    old = "20120604"
    for path, params in (("onn-volume-download", {"productKind": "options", "reportType": "D", "reportDate": d, "reportFormat": "percent", "issues": "all", "reportView": "raw"}),
                         ("series-search", {"symbolType": "U", "symbol": "AAPL"})):
        r = _get(path, params)
        if r is not None:
            ls = r.text.splitlines()
            print(f"[OCC 样例] {path}：{len(ls)} 行")
            for l in ls[:14] + ["…"] + ls[len(ls) // 2:len(ls) // 2 + 4]:
                print(f"[OCC 样例] | {l[:220]}")
    tries = [
        ("onn-volume-download", {"productKind": "options", "reportType": "D", "reportDate": d, "reportFormat": "contracts", "issues": "all", "reportView": "raw"}),
        ("onn-volume-download", {"productKind": "options", "reportType": "D", "reportDate": d, "reportFormat": "percent", "issues": "all", "reportView": "raw"}),
        ("onn-volume-download", {"productKind": "options", "reportType": "D", "reportDate": old, "reportFormat": "contracts", "issues": "all", "reportView": "raw"}),
        ("volume-query", {"reportDate": d, "format": "csv", "volumeQueryType": "O", "symbolType": "U", "symbol": "AAPL", "reportType": "D", "accountType": "ALL", "productKind": "ALL", "porc": "BOTH", "contractDt": d}),
        ("daily-open-interest", {"reportDate": d, "format": "csv"}),
        ("open-interest", {"reportDate": d, "format": "csv"}),
        ("series-search", {"symbolType": "U", "symbol": "AAPL"}),
        ("exchange-volume", {"reportView": "regular", "reportType": "D", "reportDate": d, "instrumentType": "options", "format": "txt"}),
        ("weekly-volume-reports", {"reportDate": d, "reportType": "options", "reportClass": "equity", "format": "csv"}),
    ]
    for path, params in tries:
        r = _get(path, params)
        if r is None:
            continue
        body = r.text[:400].replace("\n", " ⏎ ")
        print(f"[OCC 探测] {path} {params.get('reportDate', '')} {params.get('reportFormat', '')} → HTTP {r.status_code}，{len(r.text)} 字节：{body}")
    return 0


def parse_series(txt: str, symbol: str) -> pd.DataFrame:
    """期权系列查询：每个到期日 × 行权价的看涨 / 看跌未平仓量（OCC 上一交易日数）。调整过的系列（如 2AAPL）不要。"""
    rows = []
    for l in txt.splitlines():
        f = [x.strip() for x in l.split("\t")]
        f = [x for x in f if x != ""]
        if len(f) < 8 or f[0] != symbol or not f[1].isdigit():
            continue
        try:
            exp = pd.Timestamp(int(f[1]), int(f[2]), int(f[3]))
            strike = int(f[4]) + int(f[5]) / 1000
            # C/P 列可能是 "C P"、"C" 或 "P"，未平仓量是它后面的两个数
            nums = [x for x in f[6:] if x.replace(",", "").isdigit()]
            call, put = float(nums[0].replace(",", "")), float(nums[1].replace(",", ""))
        except (ValueError, IndexError):
            continue
        rows.append((exp, strike, call, put))
    return pd.DataFrame(rows, columns=["expiry", "strike", "call_oi", "put_oi"])


def summarize(ch: pd.DataFrame, day: pd.Timestamp) -> dict:
    """派生汇总：总看涨 / 看跌未平仓、未平仓 P/C、60 天内看涨墙 / 看跌墙（未平仓最多的行权价）。"""
    if ch.empty:
        return {}
    near = ch[(ch["expiry"] >= day) & (ch["expiry"] <= day + pd.Timedelta(days=60))]
    by = near.groupby("strike")[["call_oi", "put_oi"]].sum() if len(near) else pd.DataFrame()
    c, p = ch["call_oi"].sum(), ch["put_oi"].sum()
    return {"call_oi": c, "put_oi": p, "oi_pc": p / c if c else None,
            "call_wall": float(by["call_oi"].idxmax()) if len(by) and by["call_oi"].max() > 0 else None,
            "put_wall": float(by["put_oi"].idxmax()) if len(by) and by["put_oi"].max() > 0 else None,
            "near_call_oi": near["call_oi"].sum(), "near_put_oi": near["put_oi"].sum(), "n_series": len(ch)}


def tickers(n: int) -> list[str]:
    core = ["SPY", "QQQ", "IWM", "DIA", "SPX", "NDX", "RUT", "VIX"]
    pool = []
    src = ROOT / "data" / "universe_liquid.csv"
    if src.exists():
        pool = [str(t).upper().replace("-", ".") for t in pd.read_csv(src).iloc[:, 0].dropna()]
    return list(dict.fromkeys(core + pool))[:n]


def oi_daily(out: Path, prev: Path | None) -> int:
    """每天存一次 OCC 未平仓量汇总（OCC 只给当前数，没有历史，只能从现在起攒）。"""
    day = (pd.Timestamp.today().normalize() - pd.tseries.offsets.BDay(1)).normalize()   # OCC 数是上一交易日的
    rows = []
    for t in tickers(int(os.environ.get("OCC_N", "600"))):
        if time.time() - T0 > BUDGET:
            print("[OCC] 本轮时间用完")
            break
        r = _get("series-search", {"symbolType": "U", "symbol": t})
        time.sleep(.3)
        if r is None or r.status_code != 200:
            continue
        sm = summarize(parse_series(r.text, t), day)
        if sm:
            rows.append({"date": day, "ticker": t.replace(".", "-"), **sm})
    old = pd.read_parquet(prev) if prev and prev.exists() else pd.DataFrame()
    if not rows:
        print("[OCC] 一只都没取到")
        return 1
    x = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    x["date"] = pd.to_datetime(x["date"])
    x = x.drop_duplicates(["date", "ticker"], keep="last").sort_values(["date", "ticker"])
    out.mkdir(parents=True, exist_ok=True)
    x.to_parquet(out / "occ_oi.parquet", index=False, compression="zstd")
    spy = next((r for r in rows if r["ticker"] == "SPY"), None)
    print(f"[OCC] {day.date()} 取到 {len(rows)} 只；累计 {x['date'].nunique()} 天" + (f"；SPY 未平仓 P/C {spy['oi_pc']:.2f}，看涨墙 {spy['call_wall']}，看跌墙 {spy['put_wall']}" if spy else ""))
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "probe"
    if cmd == "probe":
        sys.exit(probe())
    sys.exit(oi_daily(Path(sys.argv[2] if len(sys.argv) > 2 else "out"), Path(sys.argv[3]) if len(sys.argv) > 3 else None))
