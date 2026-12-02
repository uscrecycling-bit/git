"""每日成交量监控脚本。GitHub Actions 每个交易日收盘后自动运行，也可以手动运行：

    python scripts/daily_volume.py

输出：
- reports/volume/最新.md          最新一天的日报
- reports/volume/YYYY-MM-DD.md    每天一份存档
- reports/volume/history.csv      每天每只股票的量比记录，方便以后分析
- 设置了环境变量 DISCORD_WEBHOOK_URL 时，把异常推送到 Discord
"""
import argparse
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import notify, volume_monitor as vm  # noqa: E402


def read_watchlist(path: Path) -> list[str]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip().upper()
        if line and line not in out:
            out.append(line)
    return out


def download(tickers: list[str]) -> dict[str, pd.DataFrame]:
    import yfinance as yf

    raw = yf.download(tickers, period="3mo", interval="1d", auto_adjust=False,
                      group_by="ticker", progress=False, threads=True)
    out = {}
    for tk in tickers:
        try:
            df = raw[tk] if isinstance(raw.columns, pd.MultiIndex) else raw
            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
            if len(df):
                out[tk] = df
        except KeyError:
            print(f"没有拿到 {tk} 的数据")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--watchlist", default=str(ROOT / "watchlist.txt"))
    ap.add_argument("--lookback", type=int, default=20)
    ap.add_argument("--high", type=float, default=2.0, help="量比高于这个值算放量")
    ap.add_argument("--low", type=float, default=0.5, help="量比低于这个值算缩量")
    ap.add_argument("--out", default=str(ROOT / "reports" / "volume"))
    args = ap.parse_args()

    tickers = read_watchlist(Path(args.watchlist))
    prices = download(tickers)
    table = vm.flag(vm.volume_snapshot(prices, args.lookback), args.high, args.low)
    report = vm.to_markdown(table, args.lookback)
    print(report)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not table.empty:
        date = str(table["日期"].max())
        (out / f"{date}.md").write_text(report, encoding="utf-8")
        hist = out / "history.csv"
        new = table.assign(日期=table["日期"].astype(str))
        if hist.exists():
            old = pd.read_csv(hist, dtype={"日期": str})
            new = pd.concat([old[old["日期"] != date], new], ignore_index=True)
        new.to_csv(hist, index=False, encoding="utf-8")
    (out / "最新.md").write_text(report, encoding="utf-8")

    # GitHub Actions 页面上直接显示日报
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        Path(summary).write_text(report, encoding="utf-8")

    if os.environ.get("DISCORD_WEBHOOK_URL"):
        notify.send_discord(vm.discord_message(table), dry_run=False)
        print("已推送到 Discord")


if __name__ == "__main__":
    main()
