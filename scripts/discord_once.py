"""收盘日报一天只发一轮（用户 2026-12-29：Discord 太吵）。同一天日报会跑好几次，日线没更新时还会把昨天的再发一遍。

python scripts/discord_once.py check   # 写 send=true/false 到 GITHUB_OUTPUT：日线已是最近收盘日、且这一天还没发过，才发
python scripts/discord_once.py mark    # 发完记下日期（data/discord_sent.json，由工作流提交）
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STATE = "data/discord_sent.json"
KEY = "收盘日报"


def last_session(now: pd.Timestamp) -> str:
    """最近一个已经收盘的交易日（含半日市）。"""
    import pandas_market_calendars as mcal

    s = mcal.get_calendar("NYSE").schedule((now - pd.Timedelta(days=12)).date(), now.date())
    return str(s.index[s["market_close"] <= now][-1].date())


def load_state() -> dict:
    """排队的那一轮检出的是旧版本，所以优先读远端最新的记录。"""
    subprocess.run(["git", "fetch", "-q", "origin", "main"], cwd=ROOT, check=False)
    got = subprocess.run(["git", "show", f"FETCH_HEAD:{STATE}"], cwd=ROOT, capture_output=True, text=True, check=False)
    try:
        return json.loads(got.stdout if got.returncode == 0 else (ROOT / STATE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def decide(session: str, bar_day: str, sent: str | None) -> tuple[bool, str]:
    if sent and sent >= session:
        return False, f"{session} 已经发过，不重发"
    if bar_day < session:
        return False, f"日线只到 {bar_day}，还没有 {session}，先不发旧数据"
    return True, f"{session} 第一次发"


def main(argv: list[str]) -> int:
    session = last_session(pd.Timestamp.now(tz="UTC"))
    if argv[:1] == ["mark"]:
        state = load_state() | {KEY: session}
        (ROOT / STATE).write_text(json.dumps(state, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"记下：{session} 已发")
        return 0
    bar_day = pd.read_csv(ROOT / "data/kline/SPY.csv", index_col=0).index[-1]
    send, why = decide(session, str(bar_day)[:10], load_state().get(KEY))
    print(why)
    if os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write(f"send={'true' if send else 'false'}\nsession={session}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
