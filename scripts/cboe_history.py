"""Cboe 免费历史补全（用户 2026-12-06：“做”）。

1. Put/Call 存档：Cboe 官方 CSV（总 / 股票 / 指数，约 2006–2019），并进 data/macro/cboe_pc.csv。
2. Put/Call 2019 年以后：按日期逐天取 Cboe 每日市场统计页，每轮补 CBOE_DAYS 天（默认 200），从新往旧补，
   补过的日期（包括休市日）记在 data/macro/cboe_pc_tried.txt，不重复请求。补完后每轮几乎不请求。
3. 波动率家族全历史由 scripts/macro_report.py 写 data/macro/vol_family.csv（不再只留 800 天）。
只存 Cboe 公开的每日汇总数。
"""
from __future__ import annotations

import io
import os
import re
import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
MACRO = ROOT / "data" / "macro"
PC = MACRO / "cboe_pc.csv"
TRIED = MACRO / "cboe_pc_tried.txt"
ARCHIVE = {"总P/C": "totalpc.csv", "股票P/C": "equitypc.csv", "指数P/C": "indexpc.csv"}
ARCHIVE_URL = "https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/{}"
DAILY_URL = "https://www.cboe.com/us/options/market_statistics/daily/"
HDR = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"}
NAMES = {"总P/C": "TOTAL PUT/CALL RATIO", "股票P/C": "EQUITY PUT/CALL RATIO",
         "指数P/C": "INDEX PUT/CALL RATIO", "SPX P/C": "SPX + SPXW + SPXO PUT/CALL RATIO"}
DAILY_START = pd.Timestamp("2019-10-01")


def parse_archive(text: str) -> pd.Series:
    """存档 CSV 前面有几行说明，找到以 DATE 开头的表头再读；比值列名含 P/C。"""
    lines = text.splitlines()
    head = next(i for i, l in enumerate(lines) if l.strip().upper().startswith(("DATE", "TRADE_DATE", "TRADE DATE")))
    d = pd.read_csv(io.StringIO("\n".join(lines[head:])))
    d.columns = [c.strip().upper() for c in d.columns]
    col = next(c for c in d.columns if "P/C" in c or "RATIO" in c)
    s = pd.Series(pd.to_numeric(d[col], errors="coerce").values, index=pd.to_datetime(d[d.columns[0]], errors="coerce"))
    return s[s.index.notna()].dropna().sort_index()


def parse_daily(html: str) -> dict:
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))
    rec = {}
    for k, label in NAMES.items():
        m = re.search(re.escape(label) + r"\s+([0-9]*\.[0-9]+)", text)
        if m:
            rec[k] = float(m.group(1))
    return rec


def _load() -> pd.DataFrame:
    if PC.is_file():
        x = pd.read_csv(PC)
        x["日期"] = pd.to_datetime(x["日期"])
        return x
    return pd.DataFrame(columns=["日期"])


def _save(x: pd.DataFrame) -> None:
    x = x.drop_duplicates("日期", keep="last").sort_values("日期")
    x["日期"] = pd.to_datetime(x["日期"]).dt.strftime("%Y-%m-%d")
    x.to_csv(PC, index=False)


def archive(x: pd.DataFrame) -> pd.DataFrame:
    parts = {}
    for k, f in ARCHIVE.items():
        try:
            r = requests.get(ARCHIVE_URL.format(f), headers=HDR, timeout=60)
            r.raise_for_status()
            parts[k] = parse_archive(r.text)
            print(f"[Cboe 存档] {k}：{parts[k].index[0].date()} ~ {parts[k].index[-1].date()}，{len(parts[k])} 天")
        except Exception as e:  # noqa: BLE001
            print(f"[Cboe 存档] {k} 取不到：{type(e).__name__}")
    if not parts:
        return x
    a = pd.DataFrame(parts).rename_axis("日期").reset_index()
    # 已有的（每日页面）优先，存档只补没有的日期
    have = set(x["日期"]) if len(x) else set()
    a = a[~a["日期"].isin(have)]
    return pd.concat([x, a], ignore_index=True)


def daily(x: pd.DataFrame, n: int) -> pd.DataFrame:
    tried = set(TRIED.read_text().split()) if TRIED.is_file() else set()
    have = {d.strftime("%Y-%m-%d") for d in x["日期"]} if len(x) else set()
    todo = [d for d in reversed(pd.bdate_range(DAILY_START, pd.Timestamp.today().normalize() - pd.Timedelta(days=1)))
            if d.strftime("%Y-%m-%d") not in have | tried][:n]
    rows, fails = [], 0
    for d in todo:
        try:
            r = requests.get(DAILY_URL, params={"dt": f"{d:%Y-%m-%d}"}, headers=HDR, timeout=30)
        except Exception:  # noqa: BLE001
            fails += 1
            if fails >= 10:
                print("[Cboe 每日] 连续失败，停")
                break
            continue
        if r.status_code != 200:
            continue                      # 临时错误不记“试过”，下轮再来
        rec = parse_daily(r.text)
        tried.add(f"{d:%Y-%m-%d}")        # 200 但没数（休市日）也记上，不再请求
        if "总P/C" in rec:
            rec["日期"] = d
            rows.append(rec)
    TRIED.write_text("\n".join(sorted(tried)) + "\n")
    print(f"[Cboe 每日] 本轮请求 {len(todo)} 天，取到 {len(rows)} 天，剩 "
          f"{len([d for d in pd.bdate_range(DAILY_START, pd.Timestamp.today()) if d.strftime('%Y-%m-%d') not in have | tried]) - len(rows)} 天")
    return pd.concat([x, pd.DataFrame(rows)], ignore_index=True) if rows else x


def main() -> int:
    MACRO.mkdir(parents=True, exist_ok=True)
    x = _load()
    if not len(x) or x["日期"].min() > pd.Timestamp("2010-01-01"):
        x = archive(x)
    x = daily(x, int(os.environ.get("CBOE_DAYS", "200")))
    _save(x)
    y = pd.read_csv(PC)
    print(f"[Cboe P/C] 共 {len(y)} 天 {y['日期'].iloc[0]} ~ {y['日期'].iloc[-1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
