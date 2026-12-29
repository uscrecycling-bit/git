"""用 Alpaca 免费档（2024-02 起）补齐 / 增量更新期权派生指标 → data/options_hist/<代码>.csv
用法：python scripts/options_hist.py [代码 ...]（默认：核心 7 只 + watchlist.txt）
只写派生指标（P/C 成交、平值 IV、偏度），不写原始合约行情。不构成投资建议。"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd

from quant_lab import alpaca_options as ao

OUT = ROOT / "data" / "options_hist"
CORE = ["SPY", "QQQ", "TSLA", "NVDA", "META", "GOOGL", "AAPL", "MSFT", "AMZN"]


def merge_history(old, new):
    data = pd.concat([old, new]).sort_index(kind="stable")
    return data.loc[~data.index.duplicated(keep="last")]


AUTO_ADDED = set()  # __main__ 块在模块作用域直接赋值，不用 global


def main(tks, start=None, end=None, *, optional=()):
    import os
    import time

    OUT.mkdir(parents=True, exist_ok=True)
    log, failures, rejected = [], 0, 0
    optional = set(optional)
    budget = float(os.getenv("OPTIONS_BUDGET_MIN", "0") or 0) * 60  # 时间预算：到点就停，已完成的照常提交，下次接着补
    t0 = time.time()
    for tk in tks:
        if budget and time.time() - t0 > budget:
            log.append(f"| （预算 {budget / 60:.0f} 分钟用完，剩余下次接着补） | |")
            print(log[-1], flush=True)
            break
        p = OUT / f"{tk}.csv"
        old = pd.read_csv(p, index_col=0, parse_dates=True) if p.exists() else pd.DataFrame()
        if start:
            first = start
        elif len(old):
            first = max(ao.OPT_START, old.index.max() - pd.Timedelta(days=50))
        elif tk in AUTO_ADDED:
            # 用户 2026-12-06：“期权数据太少了”——自动扩充的新股票先只补约 1 年（够算 365 日均值），快约 3 倍；
            # 核心 / 关注 / 自选股仍从 2024-02 补全。以后要更长再往回补。
            first = max(ao.OPT_START, pd.Timestamp.today().normalize() - pd.Timedelta(days=int(os.getenv("OPTIONS_NEW_DAYS", "400"))))
        else:
            first = ao.OPT_START
        try:
            new = ao.history(tk, first, end, log=lambda message: print(message, flush=True))
        except ao.UnderlyingSymbolRejected as e:
            reason = str(e).replace("|", "／").replace("\n", " ")
            if tk in optional:
                rejected += 1
                log.append(f"| {tk} | 可选扩充标的 · 供应商明确拒绝代码（无数据更新） · {reason} |")
            else:
                failures += 1
                log.append(f"| {tk} | 必需标的失败 · {reason} |")
            print(log[-1], flush=True)
            continue
        except Exception as e:  # noqa: BLE001
            failures += 1
            reason = str(e).replace("|", "／").replace("\n", " ") if isinstance(e, RuntimeError) else type(e).__name__
            log.append(f"| {tk} | 失败 · {reason} |")
            print(log[-1], flush=True)
            if not isinstance(e, RuntimeError):  # 只在运行日志里打印出错位置（不含密钥），方便排查 GEV / NBIS 等的 TypeError
                import traceback

                print("".join(traceback.format_exception(type(e), e, e.__traceback__)[-6:]), flush=True)
            # Transient or unclassified errors must not permanently blacklist an auto-added symbol.
            continue
        if new.empty:
            failures += 1
            log.append(f"| {tk} | 没有可用的完整期权日线 |")
            print(log[-1], flush=True)
            continue
        df = merge_history(old, new)
        temporary = p.with_suffix(".tmp")
        df.round(5).to_csv(temporary, encoding="utf-8")
        temporary.replace(p)
        log.append(f"| {tk} | {df.index.min():%Y-%m-%d} – {df.index.max():%Y-%m-%d}，{len(df)} 天；最新 P/C {df['PC成交'].iloc[-1]:.2f}、ATM IV {df['ATM_IV'].iloc[-1]:.0%} |")
        print(log[-1], flush=True)
    txt = ["# 期权历史（Alpaca，2024-02 起）", "",
           f"本轮失败 {failures}；可选标的代码被明确拒绝 {rejected}（覆盖缺口，不算成功更新，保留旧档；后续可重试）。", "", "| 代码 | 覆盖 |", "|---|---|", *log, "",
           "口径见 `quant_lab/alpaca_options.py`：近价合约（0.75–1.25 倍）、到期前 45 天；ATM IV 取约 30 天到期。只保存派生指标。"]
    (ROOT / "shared" / "期权历史.md").write_text("\n".join(txt) + "\n", encoding="utf-8")
    return 1 if failures else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tickers", metavar="代码", nargs="*")
    parser.add_argument("--start", type=pd.Timestamp, metavar="YYYY-MM-DD")
    parser.add_argument("--end", type=pd.Timestamp, metavar="YYYY-MM-DD")
    a = parser.parse_args()
    args = list(dict.fromkeys(t.upper().replace(".", "-") for t in a.tickers))
    optional = set()
    if not args:
        wl = [ln.split("#")[0].strip().upper() for ln in (ROOT / "watchlist.txt").read_text(encoding="utf-8").splitlines()]
        wl = [x for x in wl if x and x.replace(".", "").replace("-", "").isalnum()]
        focus = []
        if (ROOT / "focus.txt").exists():  # 用户重点关注（W3 风格个股面板要用期权历史）
            focus = [ln.split("#")[0].strip().upper() for ln in (ROOT / "focus.txt").read_text(encoding="utf-8").splitlines()]
            focus = [x for x in focus if x and x.replace(".", "").replace("-", "").isalnum()]
        args = list(dict.fromkeys(CORE + focus + wl))
        from quant_lab.auto_expand import next_batch  # 每天按成交额自动多补 OPTIONS_AUTO_ADD（默认 10）只

        add = next_batch(OUT, args, "OPTIONS_AUTO_ADD")
        AUTO_ADDED = set(add)
        if add:
            print(f"[期权历史] 自动扩充：{' '.join(add)}")
        args += add
        # 以前自动扩充的也每天更新，大股票先采（用户 2026-12-15：“先采集大股票”；之前只更新核心名单 + 当次新增，覆盖 236/806）
        kept = [p.stem for p in OUT.glob("*.csv") if not p.stem.startswith("_")]
        src = ROOT / "data" / "universe_liquid.csv"
        rank = {str(t).upper(): i for i, t in enumerate(pd.read_csv(src).iloc[:, 0])} if src.exists() else {}
        core = list(dict.fromkeys(CORE + focus))
        args = core + sorted(dict.fromkeys(t for t in args + kept if t not in core), key=lambda t: rank.get(t, 10**6))
        optional = set(args) - set(CORE + focus + wl)
    if a.start is not None and a.end is not None and a.start > a.end:
        parser.error('起始日期晚于结束日期')
    if not ao.ad.has_keys():
        parser.error('未配置 Alpaca 授权')
    raise SystemExit(main(args, a.start, a.end, optional=optional))
