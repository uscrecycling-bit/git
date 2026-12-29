"""期权大单逐笔明细存进私库 sqrc-data/option_trades/<日期>.csv（用户 2026-12-23：先把期权数据放进去）。

- 名单 = 盘中监控的期权名单 + focus.txt；单笔 ≥ 20 万美元，一行一笔。
- 名单以外的全市场：个股单笔 ≥ 25 万美元、指数 / ETF ≥ 100 万美元，另存 option_market/<日期>.csv。合约由盘中录制记下，没录到的不在里面。
- 盘中录下的买卖价与报价时间（option-sides.yml，2026-12-24 起 ≥20 万都录，只保留 1 天）一起存下来：过后补不回来。没录到就空着，方向写“不明”。
- 方向是推断的：看多 = 主动买看涨或主动卖看跌；组合单每条腿单独判断，不代表整个组合。
- 合约清单来自当日快照，所以只能存最近一个交易日，不能往前补。
- 开盘后即可写入；同一天重跑会按成交合并去重，后来的残缺结果不会丢掉已经存下的报价和逐笔。
只读行情，不碰账户；日志公开，只写笔数。python scripts/option_trades_store.py <私库目录>
"""
from __future__ import annotations

import gc
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import live_monitor as lm  # noqa: E402
from quant_lab import option_combo_names as cn  # noqa: E402
from quant_lab import option_flow as of  # noqa: E402
from quant_lab import option_sides as sides  # noqa: E402
from quant_lab import sip_sessions as ss  # noqa: E402
from quant_lab.cloud_snapshot_db import merge_trade_rows  # noqa: E402
from quant_lab.live_record_io import load_day_records  # noqa: E402
from quant_lab.nbbo_archive import quotes_from_trade_rows, write_quote_archive  # noqa: E402
from quant_lab.ocim_v3.archive import matches_from_trades, quote_windows, write_archive  # noqa: E402
from quant_lab.ocim_v3.recording import build_record  # noqa: E402

MARKET, CURB = 1_000_000, pd.Timedelta(hours=1)  # MARKET 仍是指数 / ETF 档；个股用 option_large_order_threshold
WORD = {"bull": "看多", "bear": "看空", "mid": "中间", "unk": "不明"}
COLS = ["日期", "时间", "代码", "合约", "到期", "类型", "行权价", "价格", "张数", "成交额", "组合单", "条件码", "买价", "卖价", "推断方向", "当日总量", "成交方式", "报价时间", "报价延迟ms"]
README = """# 期权大单逐笔明细（自动更新，只读）

`<日期>.csv`：当天单笔 ≥ 20 万美元的期权成交，一行一笔。来源：Alpaca（OPRA）。
- 买价 / 卖价 / 报价时间 / 报价延迟ms：成交那一刻录下的买卖价及报价时间（美东毫秒，正数表示报价晚于成交，负数表示早于成交），盘中录到的才有（2026-12-24 起 ≥20 万都录）。
- 推断方向：看多 = 主动买看涨或主动卖看跌；看空相反；没有报价就是“不明”。
- 当日总量 = 这个合约全天成交张数（收盘后取的）。成交方式：FLOOR 场内、SWEEP 扫单、CROSS 交叉、AUCTION 拍卖、STOCK-TIED 和股票一起做的；空 = 普通电子成交。
- 组合单每条腿单独判断，不代表整个组合；大单也可能是对冲或调仓。
- 未剔除深度价内的单子（多是替代持股或换仓）。时间是美东。
- 不是买卖信号；不能公开或转发。
"""


MARKET_README = """# 全市场期权大单（自动更新，只读）

`<日期>.csv`：监控名单以外的成交。个股单笔 ≥ 25 万美元，指数 / ETF ≥ 100 万美元，一行一笔；格式和 option_trades/ 一样。
- 代码是期权代码，例如 BRKB = BRK.B。组合里不到该标的门槛的腿不在这里，所以组合可能不完整。
- 买卖是推断，不是买卖信号；不能公开或转发。
"""


def names() -> list[str]:
    focus = [x.strip() for x in (ROOT / "focus.txt").read_text(encoding="utf-8").splitlines()] if (ROOT / "focus.txt").is_file() else []
    return list(dict.fromkeys(lm.OPTIONS + [x for x in focus if x and not x.startswith("#")]))


def rows(ticker: str, day: str, bounds, multi: set[str], void: set[str], quotes: dict, meta: dict[str, str] | None = None) -> list[dict]:
    contracts = {}
    for root in lm.ROOTS.get(ticker, (ticker,)):
        contracts |= of.chain(root, day, lm.session(), feed="opra")
    if ticker == "SPX":  # 收盘后还有一段到 17:00
        bounds = (bounds[0], bounds[1] + CURB - of.LATE)
    return lines(contracts, of.BIG, day, bounds, multi, void, quotes, meta, ticker)


def volumes(symbols: list[str], day: str) -> dict[str, dict]:
    out = {}
    for i in range(0, len(symbols), 100):
        got = ad._get(f"{of.BASE}/snapshots", {"symbols": ",".join(symbols[i:i + 100]), "feed": "opra", "limit": 100}, lm.session()).get("snapshots") or {}
        for c in symbols[i:i + 100]:
            bar = (got.get(c) or {}).get("dailyBar") or {}
            same = bar.get("t") and str(pd.Timestamp(bar["t"]).tz_convert(ad.NY).date()) == day
            out[c] = {"volume": bar["v"] if same else None, "premium": MARKET}  # 盘中见过大单，一定要查；没有当天总量就空着
    return out


def market_rows(symbols: list[str], day: str, bounds, multi: set[str], void: set[str], quotes: dict, meta: dict[str, str] | None = None) -> list[dict]:
    mine = {r for t in names() for r in lm.ROOTS.get(t, (t,))}
    want = [c for c in symbols if (m := of.OCC.match(c)) and m[1] not in mine]
    least = min(lm.OPT_MIN_STOCK, MARKET)
    got = lines(volumes(want, day), least, day, bounds, multi, void, quotes, meta) if want else []
    return [x for x in got if x["成交额"] >= lm.option_large_order_threshold(x["代码"])]


def lines(contracts: dict[str, dict], least: float, day: str, bounds, multi: set[str], void: set[str], quotes: dict, meta, ticker: str | None = None) -> list[dict]:
    s, out = lm.session(), []
    hot = [c for c, v in contracts.items() if v["premium"] >= least]
    for t in of.big_trades(hot, bounds, multi, void, s) if hot else []:
        k, ns = of.parse(t["symbol"]), sides.trade_ns(t["time"])
        q = quotes.get(sides.key(t["symbol"], ns, t["price"], t["size"]))
        causal = q if q and sides.causal_quote_reason(ns, q) is None else None
        q_ns = int(causal[2]) if causal and len(causal) >= 3 and causal[2] else None
        q_time = pd.Timestamp(q_ns, tz="UTC").tz_convert(ad.NY).strftime("%H:%M:%S.%f")[:-3] if q_ns else ""
        q_delay = round((q_ns - ns) / 1_000_000, 1) if q_ns else None
        out.append(dict(zip(COLS, [day, pd.Timestamp(t["time"]).tz_convert(ad.NY).strftime("%H:%M:%S.%f")[:-3], ticker or of.OCC.match(t["symbol"])[1], t["symbol"], k["expiration"],
                                   "看涨" if k["right"] == "C" else "看跌", k["strike"], t["price"], t["size"], round(t["premium"]),
                                   "是" if t["multi"] else "", t["codes"], causal[0] if causal else None, causal[1] if causal else None,
                                   WORD[sides.direction(k["right"], t["price"], ns, causal)], contracts[t["symbol"]]["volume"],
                                   cn.how(" ".join(str((meta or {}).get(c, "")) for c in str(t["codes"]))), q_time, q_delay], strict=True)))
    return out


TRADE_KEY = ["日期", "时间", "合约", "价格", "张数"]
QUOTE_COLS = ["买价", "卖价", "推断方向", "报价时间", "报价延迟ms"]


def _trade_key(row) -> tuple:
    out = []
    for col in TRADE_KEY:
        value = row.get(col)
        if pd.isna(value):
            out.append(None)
        elif isinstance(value, float) and value == int(value):
            out.append(int(value))
        else:
            out.append(value)
    return tuple(out)


def merge_day(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """同一天的逐笔并成一份：旧行全留，新行按成交键补上；缺报价的旧行可被后来录到的报价补全。"""
    old = old.reindex(columns=COLS)
    new = new.reindex(columns=COLS)
    rows = old.to_dict("records")
    slots: dict[tuple, list[int]] = {}
    for i, row in enumerate(rows):
        slots.setdefault(_trade_key(row), []).append(i)
    extras = []
    for row in new.to_dict("records"):
        bucket = slots.get(_trade_key(row))
        if bucket:
            cur = rows[bucket.pop(0)]
            if pd.isna(cur.get("买价")) and pd.notna(row.get("买价")):
                for col in QUOTE_COLS:
                    cur[col] = row.get(col)
            if pd.notna(row.get("当日总量")):
                cur["当日总量"] = row.get("当日总量")
        else:
            extras.append(row)
    merged = pd.DataFrame(rows + extras, columns=COLS)
    return merged.sort_values(["代码", "时间", "合约"], kind="mergesort").reset_index(drop=True)


def store(folder: Path, day: str, d: pd.DataFrame, name: str = "option_trades", readme: str = README) -> bool:
    """重跑时合并当天已有明细；不丢已录报价，也不让后来的残缺结果盖掉先前逐笔。"""
    box = folder / name
    box.mkdir(parents=True, exist_ok=True)
    (box / "README.md").write_text(readme, encoding="utf-8")
    p = box / f"{day}.csv"
    d = d.reindex(columns=COLS)
    if p.is_file():
        old = pd.read_csv(p).reindex(columns=COLS)
        merged = merge_day(old, d)
        incoming_worse = len(d) < 0.9 * len(old) or d["买价"].notna().sum() < old["买价"].notna().sum()
        unchanged = len(merged) == len(old) and int(merged["买价"].notna().sum()) == int(old["买价"].notna().sum())
        if incoming_worse and unchanged:
            return False
        merged.to_csv(p, index=False)
        return True
    d.to_csv(p, index=False)
    return True


def main(argv: list[str]) -> int:
    now = pd.Timestamp.now(tz=ad.NY)
    day = str(now.date())
    bounds = next(iter(ss.session_schedule(day, day).values()), None)
    if bounds is None:
        print("今天休市")
        return 0
    if now < bounds[0]:
        print("还没开盘")
        return 0
    meta = ad._get(f"{of.BASE}/meta/conditions/trade", {}, lm.session())
    multi, void = of.condition_sets(meta)
    seen = {"quotes": {}, "market": [], "meta": {}, "ocim01": [], "quote_events": [], "coverage": {}}
    try:
        seen = sides.load(day)
        quotes, market = seen["quotes"], seen.get("market", [])
    except Exception as exc:  # noqa: BLE001  报价读不到，明细照存
        quotes, market = {}, []
        print("::warning::盘中报价没读到：", ss.fetch_error(exc))
    seen = union_live_window(Path(argv[0]), day, seen)
    quotes = seen.get("quotes") or quotes
    market = seen.get("market") or market
    got, bad = lm._each(lambda t: rows(t, day, bounds, multi, void, quotes, meta), names())
    d = pd.DataFrame([r for part in got for r in part], columns=COLS).sort_values(["代码", "时间", "合约"])
    existing = Path(argv[0]) / "option_trades" / f"{day}.csv"
    if d.empty:
        if existing.is_file():
            print("这次没有新的期权大单，保留已有明细")
            d = pd.read_csv(existing).reindex(columns=COLS)
        elif now < bounds[1] + of.LATE:
            print("盘中还没有期权大单")
        else:
            print("::error::没有取到任何期权大单")
            return 1
    if not d.empty:
        ok = store(Path(argv[0]), day, d)
        print(f"期权明细：{d['代码'].nunique()} 只，{len(d)} 笔，有报价 {int(d['买价'].notna().sum())} 笔，失败 {len(bad)} 只；{'已写入' if ok else '不如已有的完整，没有覆盖'}")
    del d
    gc.collect()
    try:
        m = pd.DataFrame(market_rows(market, day, bounds, multi, void, quotes, meta), columns=COLS).sort_values(["代码", "时间", "合约"])
        if len(m):
            ok = store(Path(argv[0]), day, m, "option_market", MARKET_README)
            print(f"全市场大单：{m['代码'].nunique()} 只，{len(m)} 笔，有报价 {int(m['买价'].notna().sum())} 笔；{'已写入' if ok else '没有覆盖'}")
        else:
            print("全市场大单：盘中没有录到名单以外的")
        del m
    except Exception as exc:  # noqa: BLE001  名单内的已经存好
        print("::error::全市场大单没有存成：", ss.fetch_error(exc))
        return 1
    quotes = None
    market = None
    if seen.get("ocim01"):
        seen["quotes"] = {}
        seen["market"] = []
        seen.pop("spans", None)
    gc.collect()
    try:
        persist_ocim01_archive(Path(argv[0]), day, bounds, multi, void, seen)
    except Exception as exc:  # noqa: BLE001  旧 CSV 已写好；OCIM 归档失败单独报
        print("::error::OCIM-01 归档没有存成：", ss.fetch_error(exc))
        return 1
    return 0


def union_live_window(folder: Path, day: str, seen: dict) -> dict:
    """Union cloud/PC hourly shards already in sqrc-data. Known quotes stay."""
    root = Path(folder) / "live_window"
    if not root.is_dir():
        return seen
    out = dict(seen)
    try:
        extra = load_day_records(root / "ocim01", day)
    except Exception as exc:  # noqa: BLE001
        print("::warning::私库小时 OCIM 没读到：", type(exc).__name__)
        extra = []
    if extra:
        out["ocim01"] = merge_trade_rows(list(out.get("ocim01") or []), extra)
        quotes = dict(out.get("quotes") or {})
        meta = dict(out.get("meta") or {})
        for row in extra:
            try:
                k = sides.key(row["symbol"], int(row.get("execution_ts") or row.get("ns")), row["price"], row["size"])
            except (KeyError, TypeError, ValueError):
                continue
            if row.get("bid") is not None and row.get("ask") is not None and k not in quotes:
                quotes[k] = [row.get("bid"), row.get("ask"), row.get("quote_ts")]
            if k not in meta:
                meta[k] = {
                    "bid": row.get("bid"),
                    "ask": row.get("ask"),
                    "quote_ns": row.get("quote_ts"),
                    "quote_lag_ms": row.get("quote_lag_ms"),
                    "quote_source": row.get("quote_source"),
                    "nbbo_lean": {"BULL": "bull", "BEAR": "bear", "NEUT": "mid"}.get(row.get("direction"), ""),
                }
        out["quotes"] = quotes
        out["meta"] = meta
        print(f"私库小时分片并入 {len(extra)} 笔 OCIM")
    try:
        nbbo = load_day_records(root / "nbbo", day)
    except Exception as exc:  # noqa: BLE001
        print("::warning::私库小时 NBBO 没读到：", type(exc).__name__)
        nbbo = []
    if nbbo:
        quotes = dict(out.get("quotes") or {})
        for row in nbbo:
            try:
                k = sides.key(row["symbol"], int(row["ns"]), row["price"], row["size"])
            except (KeyError, TypeError, ValueError):
                continue
            if row.get("bid") is not None and row.get("ask") is not None and k not in quotes:
                quotes[k] = [row.get("bid"), row.get("ask"), row.get("quote_ts")]
        out["quotes"] = quotes
        print(f"私库小时分片并入 {len(nbbo)} 笔 NBBO")
    return out


def persist_ocim01_archive(folder: Path, day: str, bounds, multi, void, seen: dict) -> dict:
    """Write versioned OCIM-01 tables beside the unchanged 19-col CSV. Nanoseconds and meta are kept."""
    trades = seen.get("ocim01") or []
    quotes = seen.get("quote_events") or []
    meta = seen.get("meta") or {}
    if not trades:
        # Rebuild from REST without the single-leg display filter for watched multi-leg legs.
        for ticker in names():
            contracts = {}
            for root in lm.ROOTS.get(ticker, (ticker,)):
                try:
                    contracts |= of.chain(root, day, lm.session(), feed="opra")
                except Exception:
                    continue
            hot = list(contracts)
            try:
                raw = of.option_trades(hot, bounds, multi, void, lm.session(), min_premium=0.0, keep_void=True)
            except Exception:
                raw = []
            for t in raw:
                flags_multi = bool(t.get("multi"))
                if t["premium"] < of.BIG and not flags_multi:
                    continue
                ns = sides.trade_ns(t["time"])
                k = sides.key(t["symbol"], ns, t["price"], t["size"])
                q = (seen.get("quotes") or {}).get(k)
                m = meta.get(k) or {}
                rec = build_record(
                    source="option_trades_store",
                    symbol=t["symbol"],
                    price=t["price"],
                    size=t["size"],
                    execution_ts=ns,
                    received_at=m.get("received_at") or ns,
                    condition=t.get("codes"),
                    exchange=t.get("exchange") or m.get("exchange"),
                    trade_id=t.get("trade_id") or m.get("trade_id"),
                    report_ts=t.get("report_ts"),
                    bid=(q[0] if q else m.get("bid")),
                    ask=(q[1] if q else m.get("ask")),
                    bid_size=m.get("bid_size"),
                    ask_size=m.get("ask_size"),
                    quote_ts=(q[2] if q else m.get("quote_ns")),
                    underlying=ticker,
                    oi=m.get("prev_oi"),
                    post_trade_quote=m.get("post_trade_quote"),
                    ewma_quote=None if m.get("ewma_bid") is None else {"bid": m.get("ewma_bid"), "ask": m.get("ewma_ask"), "quote_ts": m.get("ewma_quote_ns")},
                    display_min=of.BIG,
                    record_status="final",
                )
                trades.append(rec)
    raw_quotes = quotes
    windowed = quote_windows(raw_quotes, trades, large_only=True) if raw_quotes else []
    archive_quotes = windowed if windowed else raw_quotes
    seen["quote_events"] = []
    quotes = None
    gc.collect()
    matches = matches_from_trades(trades)
    combos = []
    by_under: dict[tuple, list] = {}
    for t in trades:
        if (t.get("condition_flags") or {}).get("multi_leg") or (t.get("condition_flags") or {}).get("stock_tied"):
            key = (t.get("underlying"), (t.get("execution_ts") or 0) // 1_000_000)
            by_under.setdefault(key, []).append(t.get("event_key"))
    for (underlying, ms), keys in by_under.items():
        combos.append({
            "schema_version": "sqrc-ocim-01-archive-v1",
            "underlying": underlying,
            "ms": ms,
            "leg_event_keys": keys,
            "leg_count": len(keys),
            "complete": len(keys) >= 2,
            "note": "candidate only; native complex id unavailable",
        })
    coverage = dict(seen.get("coverage") or {})
    coverage["meta_rows"] = len(meta)
    coverage["archive_trades"] = len(trades)
    result = write_archive(folder, day, trades=trades, quotes=archive_quotes, matches=matches, combos=combos, coverage=coverage)
    try:
        tape_quotes = list(raw_quotes or [])
        tape_quotes.extend(quotes_from_trade_rows(trades))
        write_quote_archive(folder, day, tape_quotes, trades)
    except Exception as exc:  # noqa: BLE001  quote archive failure must not drop OCIM trades
        print("::warning::NBBO quote archive skipped:", type(exc).__name__)
    del trades, windowed, matches, combos, coverage, archive_quotes, raw_quotes
    seen["ocim01"] = []
    seen["meta"] = {}
    gc.collect()
    return result


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
