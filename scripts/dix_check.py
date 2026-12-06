"""用 SqueezeMetrics 免费 DIX 历史核对我们自己算的 DIX（data/dix/history.csv）。
只做核对：不保存对方数据，只写相关系数等统计到 data/dix/核对.json。回测仍只用我们自己的 DIX。
"""
from __future__ import annotations

import io
import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
URL = "https://squeezemetrics.com/monitor/static/DIX.csv"


def main() -> int:
    try:
        req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0 SQRC research"})
        theirs = pd.read_csv(io.BytesIO(urllib.request.urlopen(req, timeout=60).read()), parse_dates=["date"])
    except Exception as e:  # noqa: BLE001
        print(f"[DIX 核对] 取不到 SqueezeMetrics：{type(e).__name__}")
        out = ROOT / "data" / "dix" / "核对.json"
        if not out.exists():
            out.write_text(json.dumps({"核对日": str(pd.Timestamp.today().date()), "状态": "取不到"}, ensure_ascii=False) + "\n", encoding="utf-8")
        return 0
    ours = pd.read_csv(ROOT / "data" / "dix" / "history.csv", parse_dates=["date"])
    m = ours.merge(theirs[["date", "dix"]], on="date").dropna(subset=["ratio", "dix"])
    res = {"核对日": str(pd.Timestamp.today().date()), "重合天数": int(len(m))}
    if len(m) >= 20:
        res.update({"水平相关": round(float(m["ratio"].corr(m["dix"])), 3),
                    "日变化相关": round(float(m["ratio"].diff().corr(m["dix"].diff())), 3),
                    "平均差": round(float((m["ratio"] - m["dix"]).mean()), 4),
                    "区间": f"{m['date'].min().date()} ~ {m['date'].max().date()}"})
    (ROOT / "data" / "dix" / "核对.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[DIX 核对]", res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
