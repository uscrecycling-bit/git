"""期权全量口径（用户 2026-12-06：个股仪表盘第 1 项要和 W3Data 对得上——“数据第一”）。

和 data/options_hist 的区别：成交量统计**全部行权价、全部到期日**（含当日到期），接近 W3Data 的全链成交；
ATM IV 口径不变（约 30 天到期、最接近现价）。只存派生日度数：data/options_full/<代码>.csv。
默认处理 focus.txt 的关注股，按已有最后日期增量补。用法：python scripts/options_full.py [代码 ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import alpaca_options as ao  # noqa: E402

OUT = ROOT / "data" / "options_full"


def run(t: str) -> str:
    p = OUT / f"{t}.csv"
    old = pd.read_csv(p, index_col=0, parse_dates=True) if p.is_file() else pd.DataFrame()
    start = old.index.max() + pd.Timedelta(days=1) if len(old) else ao.OPT_START
    new = ao.history(t, start=start, dte=(0, 900), band=None)  # 全部到期日：反推证实 W3Data 用全部合约（TSLA 12-04 看涨 1,104,584、P/C 0.85 与截图一致）
    if new.empty:
        return f"{t}：没有新数据"
    df = pd.concat([old, new])
    df = df[~df.index.duplicated(keep="last")].sort_index()
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    df.round(5).to_csv(tmp, encoding="utf-8")
    tmp.replace(p)
    last = df.iloc[-1]
    return f"{t}：{df.index.min():%Y-%m-%d} – {df.index.max():%Y-%m-%d}，{len(df)} 天；最新看涨 {int(last['看涨成交']):,}，P/C {last['PC成交']:.2f}"


if __name__ == "__main__":
    tick = [a.upper() for a in sys.argv[1:]]
    if not tick:
        f = ROOT / "focus.txt"
        tick = [x.split("#")[0].strip().upper() for x in f.read_text(encoding="utf-8").splitlines() if x.split("#")[0].strip()]
    bad = 0
    for t in dict.fromkeys(tick):
        try:
            print(run(t), flush=True)
        except Exception as exc:  # noqa: BLE001
            bad += 1
            print(f"{t}：失败 {type(exc).__name__}: {str(exc)[:160]}", flush=True)
    sys.exit(1 if bad == len(tick) and tick else 0)
