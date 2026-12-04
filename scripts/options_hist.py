"""用 Alpaca 免费档（2024-02 起）补齐 / 增量更新期权派生指标 → data/options_hist/<代码>.csv
用法：python scripts/options_hist.py [代码 ...]（默认：核心 7 只 + watchlist.txt）
只写派生指标（P/C 成交、平值 IV、偏度），不写原始合约行情。不构成投资建议。"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd

from quant_lab import alpaca_options as ao

OUT = ROOT / "data" / "options_hist"
CORE = ["SPY", "QQQ", "TSLA", "NVDA", "META", "GOOGL", "AAPL", "MSFT", "AMZN"]


def main(tks):
    OUT.mkdir(parents=True, exist_ok=True)
    log = []
    for tk in tks:
        p = OUT / f"{tk}.csv"
        old = pd.read_csv(p, index_col=0, parse_dates=True) if p.exists() else pd.DataFrame()
        start = max(ao.OPT_START, old.index.max() - pd.Timedelta(days=50)) if len(old) else ao.OPT_START
        try:
            new = ao.history(tk, start)
        except Exception as e:  # noqa: BLE001
            log.append(f"| {tk} | 失败：{str(e)[:80]} |")
            continue
        if new.empty:
            log.append(f"| {tk} | 没有期权数据 |")
            continue
        df = pd.concat([old[old.index < new.index.min()], new]) if len(old) else new
        df.round(5).to_csv(p, encoding="utf-8")
        log.append(f"| {tk} | {df.index.min():%Y-%m-%d} – {df.index.max():%Y-%m-%d}，{len(df)} 天；最新 P/C {df['PC成交'].iloc[-1]:.2f}、ATM IV {df['ATM_IV'].iloc[-1]:.0%} |")
        print(log[-1], flush=True)
    txt = ["# 期权历史（Alpaca 免费档，2024-02 起）", "", "| 代码 | 覆盖 |", "|---|---|", *log, "",
           "口径见 `quant_lab/alpaca_options.py`：近价合约（0.75–1.25 倍）、到期前 45 天；ATM IV 取约 30 天到期。只保存派生指标。"]
    (ROOT / "shared" / "期权历史.md").write_text("\n".join(txt) + "\n", encoding="utf-8")


if __name__ == "__main__":
    args = [a.upper() for a in sys.argv[1:]]
    if not args:
        wl = [ln.split("#")[0].strip().upper() for ln in (ROOT / "watchlist.txt").read_text(encoding="utf-8").splitlines()]
        wl = [x for x in wl if x and x.replace(".", "").replace("-", "").isalnum()]
        args = list(dict.fromkeys(CORE + wl))
    main(args)
