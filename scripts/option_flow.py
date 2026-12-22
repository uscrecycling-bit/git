"""期权大单每日汇总：python scripts/option_flow.py [代码 ...]（留空 = focus.txt）

只能算最近一个完整交易日（全链成交量来自当日快照，过后取不回）。已有的股票跳过，可重复运行。
输出 data/option_flow/<代码>.csv（每日一行，供模型计算）、data/option_flow/contracts/<日期>.csv、shared/期权大单.md。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import option_flow as of  # noqa: E402
from quant_lab import sip_sessions as ss  # noqa: E402

OUT = ROOT / "data" / "option_flow"
CONTRACTS = OUT / "contracts"


def yi(v) -> str:
    return "—" if pd.isna(v) else f"{v / 1e8:.2f} 亿"


def upsert(path: Path, rows: list[dict], keys: list[str]) -> None:
    new = pd.DataFrame(rows)
    if path.exists():
        new = pd.concat([pd.read_csv(path), new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.drop_duplicates(keys, keep="last").sort_values(keys).to_csv(path, index=False)


def report(day: str, tickers: list[str], failed: list[str]) -> str:
    rows = []
    for t in tickers:
        p = OUT / f"{t}.csv"
        if p.exists():
            d = pd.read_csv(p)
            rows += d[d["session_date"] == day].to_dict("records")
    rows.sort(key=lambda r: -r["big_premium"])
    out = [f"# 期权大单（{day}，Alpaca 逐笔）", "",
           "单笔 ≥ 20 万美元。**分不出买方还是卖方**，看涨多不等于看多。多腿通常是价差、对冲或换仓。观察用，0 票。", "",
           "| 股票 | 全天 P/C（张数） | 大单笔数 | 大单总额 | 看涨 | 看跌 | ≥200 万笔数 | 多腿占比 |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        share = "—" if pd.isna(r["multileg_share"]) else f"{r['multileg_share']:.0%}"
        pc = "—" if pd.isna(r["pc_volume"]) else f"{r['pc_volume']:.2f}"
        out.append(f"| {r['ticker']} | {pc} | {r['big_trades']} | {yi(r['big_premium'])} | {yi(r['big_call_premium'])} | "
                   f"{yi(r['big_put_premium'])} | {r['ultra_trades']} | {share} |")
    path = CONTRACTS / f"{day}.csv"
    if path.exists():
        c = pd.read_csv(path)
        c = c[c["ticker"].isin(tickers)].sort_values("big_premium", ascending=False).groupby("ticker").head(3)
        out += ["", "## 每只成交额最大的 3 个合约（大单合计）", "", "| 股票 | 合约 | 大单笔数 | 张数 | 金额 | 多腿占比 |", "|---|---|---|---|---|---|"]
        for t in [r["ticker"] for r in rows]:
            for r in c[c["ticker"] == t].itertuples():
                out.append(f"| {t} | {r.expiration} {r.strike:g} {'看涨' if r.right == 'C' else '看跌'} | {r.big_trades} | {r.big_contracts:,} | {yi(r.big_premium)} | {r.multileg_share:.0%} |")
    if failed:
        out += ["", f"未取到：{'、'.join(failed)}"]
    return "\n".join(out + ["", "数据：Alpaca。不构成投资建议。", ""])


def main(argv: list[str]) -> int:
    tickers = [a.upper() for a in argv] or [
        s for s in (ln.split("#")[0].strip().upper() for ln in (ROOT / "focus.txt").read_text(encoding="utf-8").splitlines()) if s]
    tickers = list(dict.fromkeys(tickers))
    now = pd.Timestamp.now(tz=ad.NY)
    sched = ss.session_schedule(now - pd.Timedelta(days=10), now)
    done = ss.completed_sessions(sched, pd.Timestamp(ad._default_end()) - of.LATE)
    if not done:
        print("没有完整交易日")
        return 1
    target = max(done)
    if any(d > target and b[0] <= now for d, b in sched.items()):
        print("新交易日已开盘而数据还不完整，等收盘后再跑")
        return 0
    day, bounds = str(target.date()), done[target]
    meta = ad._get(f"{of.BASE}/meta/conditions/trade", {})
    multi, void = of.condition_sets(meta)
    if not multi:
        print("没有读到多腿条件码说明，停止")
        return 1
    print(day, "多腿条件码", "".join(sorted(multi)), "作废", "".join(sorted(void)), flush=True)
    failed = []
    for t in tickers:
        path = OUT / f"{t}.csv"
        if path.exists() and day in set(pd.read_csv(path)["session_date"]):
            continue
        try:
            row, contracts = of.build(t, day, bounds, multi, void)
        except Exception as exc:  # 不打印 URL 或密钥
            failed.append(t)
            print(f"{t}: 失败 {ss.fetch_error(exc)}", flush=True)
            continue
        upsert(path, [row], ["session_date"])
        if contracts:
            upsert(CONTRACTS / f"{day}.csv", contracts, ["ticker", "symbol"])
        print(t, "大单", row["big_trades"], yi(row["big_premium"]), "多腿", row["multileg_share"], flush=True)
    (ROOT / "shared" / "期权大单.md").write_text(report(day, tickers, failed), encoding="utf-8")
    return 1 if len(failed) == len(tickers) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
