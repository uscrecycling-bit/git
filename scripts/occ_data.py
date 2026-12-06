"""OCC（美国期权清算公司）免费批量数据（用户 2026-12-06：“接通 OCC”）。在 GitHub Actions 上跑（本地沙箱连不上 OCC）。

子命令：
  probe     试几个批量接口，打印返回的开头，确认格式和历史长度（只打印公开统计数的表头）
  backfill  每日“按账户类型的成交量”（客户 / 机构自营 / 做市商 × 看涨 / 看跌，按标的）→ Release occ_volume.parquet
            向前每日增量，向后按时间预算补历史；连续 60 个交易日没有文件视为到头。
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


def parse_account(txt: str, day: pd.Timestamp) -> pd.DataFrame:
    """按账户类型成交量（raw 视图）：找含 symbol / underlying 的表头行，其余数字列原样保留为 float32。"""
    lines = [l for l in txt.splitlines() if l.strip()]
    head = next((i for i, l in enumerate(lines) if any(k in l.lower() for k in ("symbol", "underlying", "issue"))), None)
    if head is None:
        return pd.DataFrame()
    sep = "\t" if "\t" in lines[head] else ","
    df = pd.read_csv(io.StringIO("\n".join(lines[head:])), sep=sep, dtype=str)
    df.columns = [c.strip() for c in df.columns]
    key = next(c for c in df.columns if any(k in c.lower() for k in ("symbol", "underlying", "issue")))
    out = pd.DataFrame({"date": day, "ticker": df[key].str.strip()})
    for c in df.columns:
        if c == key:
            continue
        v = pd.to_numeric(df[c].str.replace(",", "").str.replace("%", ""), errors="coerce")
        if v.notna().mean() > .8:
            out[c] = v.astype("float32")
    return out.dropna(subset=["ticker"])


def account_day(day: pd.Timestamp) -> pd.DataFrame | None:
    r = _get("onn-volume-download", {"productKind": "options", "reportType": "D", "reportDate": f"{day:%Y%m%d}",
                                     "reportFormat": os.environ.get("OCC_FORMAT", "contracts"), "issues": "all", "reportView": "raw"})
    if r is None or r.status_code != 200 or len(r.text) < 200:
        return None
    df = parse_account(r.text, day)
    return df if len(df) else None


def backfill(out: Path, prev: Path | None) -> int:
    old = pd.read_parquet(prev) if prev and prev.exists() else pd.DataFrame(columns=["date", "ticker"])
    have = set(pd.to_datetime(old["date"]).unique()) if len(old) else set()
    today = pd.Timestamp.today().normalize()
    first = min(have) if have else today
    fwd = list(pd.bdate_range(max(have) + pd.Timedelta(days=1) if have else today - pd.Timedelta(days=10), today))
    back = list(reversed(pd.bdate_range(pd.Timestamp(os.environ.get("OCC_START", "2010-01-01")), first - pd.Timedelta(days=1))))
    new, miss = [], 0
    for days, is_back in ((fwd, False), (back, True)):
        for d in days:
            if time.time() - T0 > BUDGET:
                print("[OCC] 本轮时间用完")
                break
            df = account_day(d)
            time.sleep(.5)
            if df is None:
                miss += is_back
                if is_back and miss >= 60:
                    print(f"[OCC] 历史到头：{d.date()} 之前没有")
                    break
                continue
            miss = 0
            new.append(df)
    if not new and not len(old):
        print("[OCC] 一天都没取到（先跑 probe 看格式）")
        return 1
    x = pd.concat([old] + new, ignore_index=True)
    x["date"] = pd.to_datetime(x["date"])
    x = x.drop_duplicates(["date", "ticker"], keep="last").sort_values(["date", "ticker"])
    out.mkdir(parents=True, exist_ok=True)
    x.to_parquet(out / "occ_volume.parquet", index=False, compression="zstd")
    print(f"[OCC] 新增 {len(new)} 天；共 {x['date'].nunique()} 天 {x['date'].min().date()} ~ {x['date'].max().date()}，"
          f"{x['ticker'].nunique()} 个标的；列：{list(x.columns)}")
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "probe"
    if cmd == "probe":
        sys.exit(probe())
    sys.exit(backfill(Path(sys.argv[2] if len(sys.argv) > 2 else "out"), Path(sys.argv[3]) if len(sys.argv) > 3 else None))
