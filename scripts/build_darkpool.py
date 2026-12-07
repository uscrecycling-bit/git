"""暗池数据中心：两份数据，都只存派生汇总，随 Release `data-prices` 发布。

  finra_short.parquet    FINRA 每日场外卖空量（Reg SHO，含暗池 / ATS 和券商内部撮合）
                         date, ticker, short, total。向前每天增量，向后一直补到 2010 年；
                         2018 年前没有合并文件（CNMS）时，把各报告设施的文件（FNSQ、FNYX、FNQC、FORF、FNRA）相加。
                         当天收盘后 FINRA 发布，t 日数据 t 日晚上可用。
  darkpool_ats.parquet   FINRA 每周场外成交量，按股票汇总；kind = ATS（真正的暗池）或 非ATS（券商内部撮合 / 做市商）：
                         week, ticker, kind, ats_shares, ats_trades, tier, available（可用日）。
                         FINRA 延后公布（一级 NMS 股票约 2 周，其余约 4 周），回测只能按 available 用。

用法：python scripts/build_darkpool.py <输出目录> [上一版 finra_short.parquet] [上一版 darkpool_ats.parquet] [代码名单.csv ...]
环境变量：DP_BUDGET_MIN（本轮分钟数，默认 150）、DP_START（向后补到哪天，默认 2010-01-01）。
"""
from __future__ import annotations

import io
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CDN = "https://cdn.finra.org/equity/regsho/daily/{fac}shvol{d:%Y%m%d}.txt"
FACILITIES = ("FNSQ", "FNYX", "FNQC", "FORF", "FNRA")   # 合并文件 CNMS 出现之前的各报告设施
ATS_API = "https://api.finra.org/data/group/otcMarket/name/weeklySummary"
UA = os.environ.get("SEC_USER_AGENT") or "SQRC research"
T0 = time.time()
BUDGET = float(os.environ.get("DP_BUDGET_MIN", "150")) * 60
START = pd.Timestamp(os.environ.get("DP_START", "2010-01-01"))


def _left() -> float:
    return BUDGET - (time.time() - T0)


_DIAG: dict[str, int] = {}


def _diag(key: str, msg: str) -> None:
    """同类问题只打印前 3 次，方便看日志排查（不含任何密钥）。"""
    _DIAG[key] = _DIAG.get(key, 0) + 1
    if _DIAG[key] <= 3:
        print(f"[诊断] {msg}")


def _get(url: str, data: bytes | None = None, tries: int = 3) -> bytes | None:
    for i in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers={
                "User-Agent": UA, "Accept": "application/json" if "api.finra.org" in url else "*/*",
                **({"Content-Type": "application/json"} if data else {})})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if "api.finra.org" in url:
                body = e.read()[:300].decode(errors="ignore") if hasattr(e, "read") else ""
                _diag("finra_api", f"FINRA 接口 HTTP {e.code}：{body}")
            if e.code in (400, 401, 403, 404):
                return None
        except Exception as e:  # noqa: BLE001
            if "api.finra.org" in url:
                _diag("finra_api_x", f"FINRA 接口异常 {type(e).__name__}: {str(e)[:200]}")
        time.sleep(2 * (i + 1))
    return None


def _parse(txt: bytes) -> pd.DataFrame | None:
    try:
        df = pd.read_csv(io.StringIO(txt.decode(errors="ignore")), sep="|", dtype={"Symbol": str})
    except Exception:  # noqa: BLE001
        return None
    if not {"Symbol", "ShortVolume", "TotalVolume"} <= set(df.columns):
        return None
    for c in ("ShortVolume", "TotalVolume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["ShortVolume", "TotalVolume"])[["Symbol", "ShortVolume", "TotalVolume"]]


def finra_day(d: pd.Timestamp) -> pd.DataFrame | None:
    """先拿合并文件；没有就把各设施文件相加。都没有返回 None。"""
    raw = _get(CDN.format(fac="CNMS", d=d))
    if raw is not None and (df := _parse(raw)) is not None:
        return df
    parts = []
    for fac in FACILITIES:
        raw = _get(CDN.format(fac=fac, d=d), tries=2)
        if raw is not None and (df := _parse(raw)) is not None:
            parts.append(df)
    if not parts:
        return None
    return pd.concat(parts).groupby("Symbol", as_index=False)[["ShortVolume", "TotalVolume"]].sum()


def _frame(d, df, want):
    if want:
        df = df[df["Symbol"].isin(want)]
    return pd.DataFrame({"date": d, "ticker": df["Symbol"].values,
                         "short": df["ShortVolume"].astype("float32").values,
                         "total": df["TotalVolume"].astype("float32").values})


def daily(old: pd.DataFrame, want: set[str]) -> pd.DataFrame:
    have = set(pd.to_datetime(old["date"]).unique()) if len(old) else set()
    if os.environ.get("DP_REFILL") == "1":
        have = set()          # 名单加了新代码（如历史成分）：全部日期重取一遍，新代码的历史一起补上
        print("[暗池] DP_REFILL=1：全部日期重取")
    today = pd.Timestamp.today().normalize()
    first = min(have) if have else today
    # 先补最近（向前），再往回补历史（向后，从新到旧）
    fwd = [d for d in pd.bdate_range(max(have) + pd.Timedelta(days=1) if have else today - pd.Timedelta(days=30), today)]
    back = [d for d in reversed(pd.bdate_range(START, first - pd.Timedelta(days=1)))]
    new, misses_back, done_back = [], 0, False
    with ThreadPoolExecutor(8) as ex:
        for batch_days, is_back in ((fwd, False), (back, True)):
            for i in range(0, len(batch_days), 16):
                if _left() < 1800:   # 给每周 ATS 留 30 分钟
                    print("[暗池] 本轮时间用完，下一轮接着补")
                    break
                chunk = batch_days[i:i + 16]
                for d, df in zip(chunk, ex.map(finra_day, chunk)):
                    if df is None:
                        if is_back:
                            misses_back += 1
                        continue
                    misses_back = 0
                    new.append(_frame(d, df, want))
                if is_back and misses_back >= 60:      # 连续 60 个交易日都没有文件：历史到头了
                    done_back = True
                    print(f"[暗池] 历史到头：{chunk[-1].date()} 之前没有文件")
                    break
    x = pd.concat([old] + new, ignore_index=True) if new else old
    x["date"] = pd.to_datetime(x["date"])
    x = x.drop_duplicates(["date", "ticker"], keep="last").sort_values(["date", "ticker"]).reset_index(drop=True)
    print(f"[暗池] 每日卖空量：新增 {len(new)} 天；共 {x['date'].nunique()} 天 "
          f"{x['date'].min().date()} ~ {x['date'].max().date()}，{x['ticker'].nunique()} 只{'（历史已补完）' if done_back else ''}")
    return x


# ---------------- 每周 ATS（真正的暗池） ----------------
ATS_COLS = {"issueSymbolIdentifier": "ticker", "totalWeeklyShareQuantity": "ats_shares",
            "totalWeeklyTradeCount": "ats_trades", "totalNotionalSum": "ats_notional", "weekStartDate": "week", "tierIdentifier": "tier",
            "initialPublishedDate": "available", "lastUpdateDate": "updated"}


KINDS = {"ATS_W_SMBL": "ATS", "OTC_W_SMBL": "非ATS"}   # ATS = 暗池；非ATS = 券商内部撮合 / 做市商


def ats_week(week: pd.Timestamp, code: str = "ATS_W_SMBL") -> pd.DataFrame | None:
    rows, off = [], 0
    while True:
        body = {"limit": 5000, "offset": off,
                "compareFilters": [{"compareType": "equal", "fieldName": "summaryTypeCode", "fieldValue": code},
                                   {"compareType": "equal", "fieldName": "weekStartDate", "fieldValue": f"{week:%Y-%m-%d}"}]}
        raw = _get(ATS_API, json.dumps(body).encode())
        if raw is None:
            return None if not rows else pd.DataFrame(rows)
        try:
            part = json.loads(raw)
        except ValueError:
            # FINRA 有时回 CSV
            try:
                part = pd.read_csv(io.BytesIO(raw)).to_dict("records")
            except Exception:  # noqa: BLE001
                if raw.strip():
                    _diag(f"parse_{code}", f"{code} {week.date()} 解析失败，开头：{raw[:200]!r}")
                return None           # 空响应 = 这周 FINRA 还没公布（延后 2–4 周），正常
        if isinstance(part, dict):
            _diag(f"dict_{code}", f"{code} {week.date()} 返回对象：{str(part)[:200]}")
            part = part.get("data") or part.get("rows") or []
        if not part:
            _diag(f"empty_{code}", f"{code} {week.date()} 返回空")
            break
        rows += part
        if len(part) < 5000:
            break
        off += 5000
    return pd.DataFrame(rows)


def ats(old: pd.DataFrame, want: set[str]) -> pd.DataFrame:
    if len(old) and "kind" not in old:
        old = old.assign(kind="ATS")
    parts = [old]
    for code, kind in KINDS.items():
        sub = old[old["kind"] == kind] if len(old) else old
        parts.append(_ats_kind(sub, want, code, kind))
    x = pd.concat(parts, ignore_index=True)
    if x.empty or "ticker" not in x:
        return x
    for c in ("week", "available", "updated"):
        if c in x:
            x[c] = pd.to_datetime(x[c], errors="coerce")
    x = x.drop_duplicates(["week", "ticker", "kind"], keep="last").sort_values(["week", "kind", "ticker"])
    for kind in x["kind"].unique():
        k = x[x["kind"] == kind]
        print(f"[暗池 {kind}] 共 {k['week'].nunique()} 周 {k['week'].min().date()} ~ {k['week'].max().date()}，{k['ticker'].nunique()} 只")
    return x.reset_index(drop=True)


def _ats_kind(old: pd.DataFrame, want: set[str], code: str, kind: str) -> pd.DataFrame:
    have = set(pd.to_datetime(old["week"]).unique()) if len(old) else set()
    if len(old) and ("ats_notional" not in old or old["ats_notional"].isna().all()):
        have = set()          # 旧数据没有成交金额：整段重取一次
    mon = pd.Timestamp.today().normalize() - pd.Timedelta(days=pd.Timestamp.today().weekday())
    weeks = [w for w in pd.date_range(end=mon, periods=52 * 12, freq="W-MON")[::-1] if w not in have or w > mon - pd.Timedelta(days=42)]
    new, empty_run, first = [], 0, True
    for w in weeks:
        if _left() < (60 if kind != "ATS" else 900):   # ATS 用到只剩 15 分钟，留给非 ATS
            print(f"[暗池 {kind}] 本轮时间用完")
            break
        df = ats_week(w, code)
        if first and df is not None and len(df):
            print(f"[暗池 {kind}] 字段：", list(df.columns))
            first = False
        if df is None or df.empty:
            empty_run += 1
            if empty_run >= 12 and w < mon - pd.Timedelta(days=120):
                print(f"[暗池 {kind}] {w.date()} 之前没有数据，停")
                break
            continue
        empty_run = 0
        df = df.rename(columns=ATS_COLS)
        keep = [c for c in ("week", "ticker", "ats_shares", "ats_trades", "ats_notional", "tier", "available", "updated") if c in df.columns]
        df = df[keep]
        if want:
            df = df[df["ticker"].isin(want)]
        new.append(df)
    if not new:
        print(f"[暗池 {kind}] 没取到新数据")
        return old.iloc[0:0]
    x = pd.concat(new, ignore_index=True)
    for c in ("week", "available", "updated"):
        if c in x:
            x[c] = pd.to_datetime(x[c], errors="coerce")
    if "available" not in x or x["available"].isna().all():
        # 没有发布日期字段时保守估计：周一起 + 一级 14 天 / 其他 28 天
        lag = x.get("tier", pd.Series("", index=x.index)).astype(str).str.contains("T1").map({True: 14, False: 28})
        x["available"] = x["week"] + pd.to_timedelta(lag + 4, unit="D")
    for c in ("ats_shares", "ats_trades", "ats_notional"):
        if c in x:
            x[c] = pd.to_numeric(x[c], errors="coerce").astype("float32")
    # 同一周同一只若有多档（tier）记录，相加
    agg = {c: "sum" for c in ("ats_shares", "ats_trades", "ats_notional") if c in x}
    agg.update({c: "first" for c in ("tier", "available", "updated") if c in x})
    x = x.groupby(["week", "ticker"], as_index=False).agg(agg)
    return x.assign(kind=kind)


def _tickers(paths: list[Path]) -> set[str]:
    want: set[str] = set()
    for p in paths:
        if p.exists() and p.name.startswith("members"):
            # 时点标普成分（含已退市 / 改名的历史成分）——防幸存者偏差（Codex 质检 #80 发现只覆盖 42%）
            m = pd.read_pickle(p)
            for st in m["set"]:
                want |= {str(t) for t in st} | {str(t).replace("-", ".") for t in st}
            continue
        if p.exists():
            df = pd.read_csv(p)
            col = next((c for c in df.columns if c.lower() in ("ticker", "symbol", "代码")), df.columns[0])
            want |= set(df[col].dropna().astype(str).str.replace("-", ".", regex=False))
            want |= set(df[col].dropna().astype(str))
    for f in (ROOT / "data" / "kline").glob("*.csv"):
        want.add(f.stem)
    return want


def main(argv: list[str]) -> int:
    out = Path(argv[0])
    out.mkdir(parents=True, exist_ok=True)
    prev_d = Path(argv[1]) if len(argv) > 1 else None
    prev_a = Path(argv[2]) if len(argv) > 2 else None
    want = _tickers([Path(p) for p in argv[3:]])
    print(f"[暗池] 代码名单 {len(want)} 只（空 = 全部）")
    old = pd.read_parquet(prev_d) if prev_d and prev_d.exists() else pd.DataFrame(columns=["date", "ticker", "short", "total"])
    d = daily(old, want)
    if len(d):
        d.to_parquet(out / "finra_short.parquet", index=False, compression="zstd")
    olda = pd.read_parquet(prev_a) if prev_a and prev_a.exists() else pd.DataFrame(columns=["week", "ticker"])
    a = ats(olda, want)
    if len(a):
        a.to_parquet(out / "darkpool_ats.parquet", index=False, compression="zstd")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
