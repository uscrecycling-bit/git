"""Massive（原 Polygon.io）免费版：全市场股票日线，直接写进私库 sqrc-data 的 massive/（用户 2026-12-23）。

一次请求 = 一天、全市场约 1.2 万只；免费版每分钟 5 次、只有收盘后的数据、约 2 年历史。
条款（massive.com/legal/market-data-terms-of-service，2026-12-23 查阅）：只供个人使用，不能分享，
**不能用来训练或微调模型**，停用后 30 天内要删除。所以单独放，不并进 kline，模型和特征代码不得读取。
日志公开，只写天数和行数。python scripts/massive_daily.py <私库目录> [--max-days 60]
"""
from __future__ import annotations

import argparse
import gzip
import io
import os
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
URL = "https://api.massive.com/v2/aggs/grouped/locale/us/market/stocks/{}"
WAIT = 13.0                # 每分钟最多 5 次
HISTORY = 725              # 免费版约 2 年
MIN_ROWS = 5000            # 少于这个数当作没出全，不存
COLS = {"T": "代码", "o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume", "vw": "VWAP", "n": "成交笔数"}
README = """# Massive 全市场日线（免费版）

- `daily/<年>/<日期>.csv.gz`：当天全部美股（约 1.2 万只），未复权。来源：Massive。
- 用途：核对 Alpaca、统计全市场涨跌家数。
- **不能用来训练或微调任何模型**，不能分享或公开（Massive 条款）。
- 停用 Massive 账号后，30 天内要删除这个文件夹。
"""


class Stop(Exception):
    """钥匙或套餐问题，重试没有用。"""


def trading_days(today: date, spy: Path = ROOT / "data/kline/SPY.csv") -> list[str]:
    """SPY 有日线的日子 + 之后的平日（假日会返回空，不存）。"""
    known = pd.read_csv(spy, usecols=["日期"])["日期"].astype(str).tolist()
    first = str(today - timedelta(days=HISTORY))
    later = pd.bdate_range(date.fromisoformat(known[-1]) + timedelta(days=1), today) if known[-1] < str(today) else []
    return [d for d in known if d >= first] + [str(d.date()) for d in later]


def fetch(day: str, key: str, get=requests.get, sleep=time.sleep) -> pd.DataFrame | None:
    """一天的全市场；还没出数据返回 None。钥匙只放在请求头，报错不带网址。"""
    for i in range(4):
        try:
            r = get(URL.format(day), params={"adjusted": "false"}, headers={"Authorization": f"Bearer {key}"}, timeout=60)
        except requests.RequestException as e:
            print("网络错误：", type(e).__name__)
            sleep(WAIT * (i + 1))
            continue
        if r.status_code == 200:
            rows = r.json().get("results") or []
            if len(rows) < MIN_ROWS:
                return None
            d = pd.DataFrame(rows).reindex(columns=list(COLS)).rename(columns=COLS)
            return d.dropna(subset=["代码", "Close"]).drop_duplicates("代码").sort_values("代码")
        if r.status_code == 401:
            raise Stop("钥匙不对")
        if r.status_code == 403:
            return None                      # 当天数据还没开放，或超出免费历史
        sleep(WAIT * (i + 2))                # 429 或服务器错误
    return None


def save(folder: Path, day: str, d: pd.DataFrame) -> None:
    p = folder / "daily" / day[:4] / f"{day}.csv.gz"
    p.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as z:
        z.write(d.to_csv(index=False).encode())
    p.write_bytes(buf.getvalue())


def run(private: Path, key: str, today: date, max_days: int, get=requests.get, sleep=time.sleep) -> int:
    folder = private / "massive"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "README.md").write_text(README, encoding="utf-8")
    todo = [d for d in reversed(trading_days(today)) if not (folder / "daily" / d[:4] / f"{d}.csv.gz").is_file()]
    got = 0
    for day in todo[:max_days]:              # 先补最近的
        d = fetch(day, key, get, sleep)
        if d is not None:
            save(folder, day, d)
            got += 1
        sleep(WAIT)
    print(f"Massive：新增 {got} 天，还差 {len(todo) - got} 天")
    return got


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("private", type=Path)
    ap.add_argument("--max-days", type=int, default=60)
    a = ap.parse_args(argv)
    key = os.getenv("MASSIVE_API_KEY", "").strip()
    if not key:
        print("没有 MASSIVE_API_KEY，跳过")
        return 0
    try:
        run(a.private, key, pd.Timestamp.now(tz="America/New_York").date(), a.max_days)
    except Stop as e:
        print("::error::Massive 停止：", e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
