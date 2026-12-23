"""逐笔主力资金回补（M4 简化版）：七大科技股，每天一行汇总，存 data/flow/<代码>.csv。

只存逐日汇总（成交额、主动净流入、大单/特大单净买、场外占比与大宗），不存原始逐笔。
免费档每分钟约 200 次请求，一天的逐笔要几十到上百次，所以分多次跑：
  - 从最近的交易日往回补，每次跑到时间预算（FLOW_BUDGET_MIN，默认 320 分钟）就停，已完成的天数随时落盘；
  - 下次再跑会接着补，直到 FLOW_START（默认一年前）。
用法：python scripts/flow_backfill.py [代码...]
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import sip_sessions as sip  # noqa: E402
from quant_lab.flow_quiet_window import wait_for_alpaca_capacity  # noqa: E402

MAG7 = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA"]
# 2026-12-05 扩充（用户：增加股票数量，ETF 也做）：大盘 / 行业 ETF + 热门股 + watchlist.txt
ETFS = ["SPY", "QQQ", "IWM", "DIA", "SMH", "XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC"]
HOT = ["AMD", "AVGO", "MU", "TSM", "PLTR", "COIN", "MSTR", "NFLX", "ORCL", "CRM", "VST", "CRWD", "PANW", "SNDK"]


# 第二层（2026-12-05 “继续增加”）：只补最近 120 天，控制运行时间
TIER2_ETF = ["SOXX", "XBI", "KRE", "ARKK", "GLD", "SLV", "TLT", "HYG", "IBIT", "TQQQ", "SQQQ", "SOXL", "EEM", "FXI", "KWEB", "XOP", "ITA", "XHB"]
# 大型 ETF（用户 2026-12-15：“大的 ETF”；按资产规模，顺哥持有的 VOO 也在内）：日 K + 主力资金，排在七巨头之后优先采
BIG_ETF = ["VOO", "IVV", "VTI", "QQQM", "SPLG", "VUG", "VTV", "VGT", "SCHD", "RSP", "VIG", "IWF", "IWD", "IJH", "IJR", "MDY",
           "VEA", "IEFA", "VXUS", "VWO", "IEMG", "EFA", "EWJ", "EWZ", "AGG", "BND", "LQD", "IEF", "SHY", "SGOV",
           "JEPI", "JEPQ", "MAGS", "IGV", "GDX", "URA", "TAN", "USO", "VNQ", "ETHA", "BITO", "UVXY", "VXX"]
TIER2 = ["BRK.B", "LLY", "V", "MA", "COST", "PEP", "MRK", "ABBV", "BAC", "WFC", "GS", "MS", "C", "CVX", "CAT", "DE", "GE",
         "BA", "LMT", "RTX", "HON", "UNP", "UPS", "QCOM", "INTC", "TXN", "AMAT", "LRCX", "KLAC", "ARM", "SMCI", "DELL",
         "ANET", "SHOP", "UBER", "ABNB", "PYPL", "SQ", "HOOD", "SOFI", "RIVN", "NIO", "BABA", "PDD", "DIS", "NKE",
         "SBUX", "MCD", "T", "VZ", "TMUS", "PFE", "JNJ", "TMO", "DHR", "NEE", "CEG", "SNOW", "DDOG", "NET", "ZS",
         "MRVL", "ON", "SMR", "OKLO", "IONQ", "RGTI", "NBIS", "APP", "RDDT"]
# 主题：电力（AI 用电 / 核电 / 电网）与量子计算（2026-12-05 用户点名），补一年
POWER = ["VST", "CEG", "NRG", "TLN", "GEV", "NEE", "SO", "DUK", "OKLO", "SMR", "NNE", "CCJ", "LEU", "BWXT", "ETN", "VRT", "PWR", "URA", "XLU"]
QUANTUM = ["IONQ", "RGTI", "QBTS", "QUBT", "LAES", "ARQQ", "IBM", "QTUM"]
TIER2_DAYS = int(os.getenv("FLOW_TIER2_DAYS", "120"))
# 自动扩充的股票（不在上面任何名单里的）只补最近 FLOW_NEW_DAYS 天（用户 2026-12-06：“我需要每日的数据”——
# 先让更多股票有最近每天的暗池大单 / 主力资金，深历史以后再补）
NEW_DAYS = int(os.getenv("FLOW_NEW_DAYS", "60"))


NAMED = set(MAG7 + ETFS + HOT + POWER + QUANTUM + TIER2_ETF + BIG_ETF + TIER2)


def default_tickers() -> list[str]:
    wl = ROOT / "watchlist.txt"
    extra = [ln.strip().upper() for ln in wl.read_text(encoding="utf-8").splitlines()
             if ln.strip() and not ln.startswith("#")] if wl.is_file() else []
    NAMED.update(extra)
    base = list(dict.fromkeys(MAG7 + ETFS + HOT + POWER + QUANTUM + extra + TIER2_ETF + BIG_ETF + TIER2))  # 轮流补、新日期优先，预算用完下次接着补
    from quant_lab.auto_expand import next_batch  # 每次按成交额自动多补 FLOW_AUTO_ADD（默认 10）只（用户 2026-12-06：自动增加）

    add = next_batch(DEST, base, "FLOW_AUTO_ADD")
    if add:
        print(f"[主力资金] 自动扩充：{' '.join(add)}")
    # 以前自动扩充进来的股票也要每天更新（2026-12-15 发现：843 只建档、每天只有约 160 只在更新，
    # 因为只有 base + 当次新增的在名单里；之前加进来的从此没人管）
    kept = [p.stem for p in DEST.glob("*.csv") if not p.stem.startswith("_")]
    return by_size(base + add + kept)


def by_size(tickers: list[str]) -> list[str]:
    """大股票先采（用户 2026-12-15：“先采集大股票”）：七巨头和指数 ETF 固定最前，其余按 20 日成交额从大到小；
    轮流补时每一轮都按这个顺序，时间预算用完时没轮到的是小股票。"""
    src = ROOT / "data" / "universe_liquid.csv"
    pinned = [t for t in dict.fromkeys(MAG7 + ETFS + ["SOXX", "VOO", "IVV", "VTI", "QQQM"] + TIER2_ETF + BIG_ETF) if t in tickers]
    if not src.exists():
        return list(dict.fromkeys(pinned + tickers))
    rank = {str(t).upper().replace(".", "-"): i for i, t in enumerate(pd.read_csv(src).iloc[:, 0])}
    rest = sorted((t for t in tickers if t not in pinned), key=lambda t: rank.get(t.upper().replace(".", "-"), 10**6))
    return list(dict.fromkeys(pinned + rest))
DEST = Path(os.getenv("FLOW_DEST") or ROOT / "data" / "flow")      # 历史回补写进私库时由工作流指定
COLS = ["收盘", "VWAP", "成交额", "主动净流入", "大单净买", "特大单净买", "场外占比", "场外大宗", "大宗均价",
        "大单买额", "大单买股", "大单卖额", "大单卖股", "中单净买", "拆单净买", "拆单额",
        "收盘竞价额", *[f"条件剔除额_{code}" for code in sorted(ad.SKIP_CONDITIONS)],
        *[f"条件剔除占比_{code}" for code in sorted(ad.SKIP_CONDITIONS)]]


def load(tk: str) -> pd.DataFrame:
    p = DEST / f"{tk}.csv"
    if p.exists():
        d = pd.read_csv(p, index_col=0, parse_dates=True)
        return d[~d.index.duplicated()]
    return pd.DataFrame(columns=COLS, index=pd.DatetimeIndex([], name="日期"))


def too_many_failures(done: int, failed: int) -> bool:
    """失败又多又占比高就把任务标红。2026-12-19 至 12-22 每轮几千条失败、只补几百条，却一直显示成功。"""
    return failed >= 50 and failed > 0.2 * (done + failed)


def main(tickers: list[str]):
    import main_force_report as mf

    if not ad.has_keys():
        raise SystemExit("需要 Alpaca 钥匙")
    DEST.mkdir(parents=True, exist_ok=True)
    budget = float(os.getenv("FLOW_BUDGET_MIN", "320")) * 60
    start = pd.Timestamp(os.getenv("FLOW_START", (pd.Timestamp.today() - pd.Timedelta(days=365)).strftime("%Y-%m-%d")))
    today = pd.Timestamp.now(tz=ad.NY).date()
    end = pd.Timestamp(os.getenv("FLOW_END") or today)
    if start > end:
        raise SystemExit("FLOW_START 必须早于或等于 FLOW_END")
    t0 = time.monotonic()
    wait_for_alpaca_capacity()
    schedule = sip.session_schedule(start, end)
    ready = sip.completed_sessions(schedule)
    deferred = sorted(set(schedule) - set(ready))
    if deferred:
        print("尚未可取的交易日 " + "、".join(str(day.date()) for day in deferred), flush=True)
    if not schedule:
        if start == end:
            raise SystemExit("目标日期没有常规交易时段")
        print("该日期范围没有常规交易时段。", flush=True)
        return
    if not ready:
        if start == end:
            raise SystemExit("目标交易日尚不可完整采集")
        return
    explicit = bool(os.getenv("FLOW_START") or os.getenv("FLOW_END"))
    todo, missing = {}, []
    for tk in tickers:
        # One-time schema/data repair: explicit date ranges can be recalculated
        # without deleting unrelated dates. Only the matching rows are replaced.
        have = set() if os.getenv("FLOW_REBUILD") == "1" else set(load(tk).index.normalize())
        if start == end:
            days = [start]
        else:
            try:
                wait_for_alpaca_capacity()
                daily = ad.daily(tk, str(start.date()))
            except Exception as exc:
                missing.append(f"{tk} 日线缺数据（{sip.fetch_error(exc)}）")
                todo[tk] = []
                continue
            days = [d for d in daily.index if d in ready]
            if not days:
                missing.append(f"{tk} 没有可用 SIP 日线")
        if explicit:                                                         # 指定了日期区间：全部要，不受最近 N 天限制
            days = [d for d in days if start <= d <= end]
        elif (tk in TIER2 or tk in TIER2_ETF or tk in BIG_ETF) and tk not in POWER + QUANTUM:  # 第二层只要最近 TIER2_DAYS 天
            cut = pd.Timestamp(today) - pd.Timedelta(days=TIER2_DAYS)
            days = [d for d in days if d >= cut]
        elif tk not in NAMED:                                               # 自动扩充：只要最近 NEW_DAYS 天
            cut = pd.Timestamp(today) - pd.Timedelta(days=NEW_DAYS)
            days = [d for d in days if d >= cut]
        todo[tk] = [d for d in sorted(days, reverse=True) if d not in have]  # 新的先补
        print(f"{tk}：已有 {len(have)} 天，待补 {len(todo[tk])} 天", flush=True)
    done = 0
    while any(todo.values()) and time.monotonic() - t0 < budget:
        for tk in tickers:  # 轮流补，保证每只都在增长
            if not todo[tk] or time.monotonic() - t0 >= budget:
                continue
            d = todo[tk].pop(0)
            try:
                wait_for_alpaca_capacity()
                r = mf.day_stats(tk, d, step=1.0, bounds=ready[d])
            except Exception as e:  # noqa: BLE001
                missing.append(f"{tk} {d.date()} 缺数据（{sip.fetch_error(e)}）")
                continue
            if r is None:
                missing.append(f"{tk} {d.date()} 没有可用逐笔")
                continue
            row = pd.DataFrame([r[0]]).set_index("日期")
            row.index = pd.to_datetime(row.index)
            cur = pd.concat([load(tk), row[COLS]]).sort_index()
            path = DEST / f"{tk}.csv"
            temporary = path.with_suffix(".tmp")
            cur[~cur.index.duplicated(keep="last")].to_csv(temporary)
            temporary.replace(path)
            done += 1
            if done % 20 == 0:
                print(f"  已补 {done} 天，用时 {(time.monotonic()-t0)/60:.0f} 分钟", flush=True)
    left = sum(len(v) for v in todo.values())
    for item in missing:
        print(item, flush=True)
    print(f"新增 {done} 个股票交易日，预算内未运行 {left} 个，失败或无数据项 {len(missing)} 个。")
    # 指定日期区间时（手动补某几天）：有缺失就报错。定时接力回补：预算用完、个别日期缺数据是正常的，有进展就算成功（绿色）。
    # FLOW_RELAY=1：长历史分多轮接力，预算用完或个别日期缺数据不算失败
    if (explicit and os.getenv("FLOW_RELAY") != "1" and (left or missing)) or (done == 0 and (left or missing)) or too_many_failures(done, len(missing)):
        raise SystemExit(1)


if __name__ == "__main__":
    _args = [a.upper() for a in sys.argv[1:]]
    NAMED.update(_args)            # 手动点名的股票不受 60 天限制
    main(_args or default_tickers())

