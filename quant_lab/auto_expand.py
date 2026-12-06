"""数据中心自动扩充（用户 2026-12-06：“自动增加”）：每次运行在原名单之外，按成交额从高到低再加 N 只还没有数据的股票。

名单来源 data/universe_liquid.csv（按 20 日成交额中位数排序）；已有数据的（目标目录里已有 <代码>.csv）跳过。
N 由环境变量控制（默认 10），设为 0 即关闭。这样期权、主力资金等慢数据每天自动多覆盖一批，直到覆盖整个流动池。
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def next_batch(have_dir: Path, existing: list[str], env: str, default: int = 10) -> list[str]:
    n = int(os.getenv(env, str(default)) or 0)
    src = ROOT / "data" / "universe_liquid.csv"
    if n <= 0 or not src.exists():
        return []
    import pandas as pd

    pool = [str(t).upper().replace(".", "-") for t in pd.read_csv(src).iloc[:, 0].dropna()]
    have = {p.stem.upper() for p in Path(have_dir).glob("*.csv")} | {t.upper() for t in existing}
    skip = Path(have_dir) / "_自动扩充失败.txt"  # 连续失败的（新上市数据不够、代码格式不兼容）不再每轮重试，免得浪费时间预算
    if skip.exists():
        have |= {ln.split()[0].upper() for ln in skip.read_text(encoding="utf-8").splitlines() if ln.strip()}
    return [t for t in pool if t not in have][:n]


def record_failure(have_dir: Path, ticker: str, reason: str) -> None:
    """自动扩充补失败的代码记进跳过名单（只记自动扩充的；核心名单照常每天重试）。"""
    f = Path(have_dir) / "_自动扩充失败.txt"
    old = f.read_text(encoding="utf-8") if f.exists() else ""
    if ticker.upper() not in {ln.split()[0].upper() for ln in old.splitlines() if ln.strip()}:
        f.write_text(old + f"{ticker.upper()} {reason[:60]}\n", encoding="utf-8")
