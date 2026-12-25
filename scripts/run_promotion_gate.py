#!/usr/bin/env python3
"""SQRC V3.1 晋级门禁命令行（scripts/run_promotion_gate.py）。

读取候选 / SPY / 正式模型（baseline）的日收益序列，运行 quant_lab.promotion_gate.evaluate_promotion_gate，
打印简明报告，可选写出 SKB 归档 JSON。只读输入，不改任何权重，PRODUCTION_WEIGHT 恒为 0.0。

输入格式（CSV）：
  - 含 date 列（date / Date / 日期 / session_date）时按日期对齐；
  - 收益列：return / ret / daily_return / pnl，或 close / Close / 收盘（自动换算成日收益）；
  - 也可直接给一列数字（无表头或单列）。
JSON 输入：
  {"candidate_id": "...", "candidate_returns": [...], "spy_returns": [...],
   "production_returns": [...], "trade_count": 40, "oos_days": 120,
   "n_trials": 5, "no_lookahead": true, "costs_included": true}
  或日期对齐形式 {"dates": [...], "candidate": [...], "spy": [...], "production": [...]}

示例：
  python scripts/run_promotion_gate.py --candidate cand.csv --spy spy.csv --baseline prod.csv \
      --trades 45 --n-trials 8 --no-lookahead --costs-included --skb-out skb_record.json
  python scripts/run_promotion_gate.py --input gate_input.json --skb-out skb_record.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant_lab.promotion_gate import (  # noqa: E402
    DEFAULT_REDLINES,
    PRODUCTION_WEIGHT,
    PromotionRedlines,
    evaluate_promotion_gate,
)

DATE_COLS = ("date", "Date", "日期", "session_date", "DATE")
RET_COLS = ("return", "ret", "daily_return", "returns", "pnl", "Return")
CLOSE_COLS = ("close", "Close", "收盘", "adj_close", "Adj Close")


def _f(x):
    try:
        v = float(str(x).strip())
    except (TypeError, ValueError):
        return None
    return v


def load_series(path: str | Path) -> dict:
    """返回 {"by_date": {date: ret} | None, "returns": [...]}"""
    p = Path(path)
    text = p.read_text(encoding="utf-8-sig")
    if p.suffix.lower() == ".json":
        obj = json.loads(text)
        if isinstance(obj, list):
            return {"by_date": None, "returns": [float(x) for x in obj]}
        raise ValueError(f"{p}: JSON 序列须为数组")
    rows = list(csv.reader(text.splitlines()))
    rows = [r for r in rows if any(c.strip() for c in r)]
    if not rows:
        raise ValueError(f"{p}: 空文件")
    header = [h.strip() for h in rows[0]]
    has_header = any(_f(h) is None for h in header)
    if not has_header:
        vals = [_f(r[0]) for r in rows]
        return {"by_date": None, "returns": [v for v in vals if v is not None]}
    date_col = next((c for c in DATE_COLS if c in header), None)
    ret_col = next((c for c in RET_COLS if c in header), None)
    close_col = next((c for c in CLOSE_COLS if c in header), None)
    if ret_col is None and close_col is None:
        numeric = [c for c in header if c != date_col]
        if len(numeric) == 1:
            ret_col = numeric[0]
        else:
            raise ValueError(f"{p}: 找不到收益列或收盘价列，表头 {header}")
    body = [dict(zip(header, r)) for r in rows[1:]]
    if ret_col is not None:
        pairs = []
        for r in body:
            v = _f(r.get(ret_col))
            if v is None:
                continue
            pairs.append(((r.get(date_col) or "").strip()[:10] if date_col else None, v))
    else:
        pairs, prev = [], None
        for r in body:
            c = _f(r.get(close_col))
            if c is None or c <= 0:
                continue
            if prev is not None:
                pairs.append(((r.get(date_col) or "").strip()[:10] if date_col else None, c / prev - 1.0))
            prev = c
    if date_col:
        return {"by_date": {d: v for d, v in pairs if d}, "returns": [v for _, v in pairs]}
    return {"by_date": None, "returns": [v for _, v in pairs]}


def align(series: dict[str, dict | None]) -> dict[str, list[float]]:
    present = {k: v for k, v in series.items() if v is not None}
    if all(v["by_date"] is not None for v in present.values()):
        common = None
        for v in present.values():
            ks = set(v["by_date"])
            common = ks if common is None else common & ks
        dates = sorted(common or [])
        return {k: [v["by_date"][d] for d in dates] for k, v in present.items()} | {"_dates": dates}
    n = min(len(v["returns"]) for v in present.values())
    return {k: v["returns"][-n:] for k, v in present.items()}


def fmt(v, pct=False):
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v * 100:.2f}%" if pct else f"{v:.4f}"
    return str(v)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SQRC V3.1 独立验证与晋级门禁（权重恒为 0.0）")
    ap.add_argument("--input", help="JSON 输入文件")
    ap.add_argument("--candidate", help="候选日收益 / 收盘价 CSV")
    ap.add_argument("--spy", help="SPY 日收益 / 收盘价 CSV")
    ap.add_argument("--baseline", help="现有正式模型收益流 CSV（可选，但缺失会被判 REJECT）")
    ap.add_argument("--candidate-id", default=None)
    ap.add_argument("--trades", type=int, default=None, help="独立交易 / 信号笔数")
    ap.add_argument("--oos-days", type=int, default=None, help="样本外交易日（默认取对齐后的样本数）")
    ap.add_argument("--n-trials", type=int, default=None, help="试验次数（含失败与参数变体）")
    ap.add_argument("--no-lookahead", action="store_true", help="声明已通过未来数据泄漏审计")
    ap.add_argument("--costs-included", action="store_true", help="声明收益已扣除佣金与滑点")
    ap.add_argument("--skb-out", default=None, help="可选：写出 SKB 归档 JSON")
    ap.add_argument("--json", action="store_true", help="以 JSON 输出完整结论")
    args = ap.parse_args(argv)

    meta: dict = {}
    if args.input:
        obj = json.loads(Path(args.input).read_text(encoding="utf-8-sig"))
        meta = obj
        if "dates" in obj and "candidate" in obj:
            dates = [str(d)[:10] for d in obj["dates"]]
            cand = {"by_date": dict(zip(dates, map(float, obj["candidate"]))), "returns": []}
            spy = {"by_date": dict(zip(dates, map(float, obj["spy"]))), "returns": []}
            prod = ({"by_date": dict(zip(dates, map(float, obj["production"]))), "returns": []}
                    if obj.get("production") is not None else None)
        else:
            cand = {"by_date": None, "returns": [float(x) for x in obj["candidate_returns"]]}
            spy = {"by_date": None, "returns": [float(x) for x in obj["spy_returns"]]}
            prod = ({"by_date": None, "returns": [float(x) for x in obj["production_returns"]]}
                    if obj.get("production_returns") is not None else None)
    else:
        if not args.candidate or not args.spy:
            ap.error("需要 --input，或同时提供 --candidate 与 --spy")
        cand = load_series(args.candidate)
        spy = load_series(args.spy)
        prod = load_series(args.baseline) if args.baseline else None

    aligned = align({"cand": cand, "spy": spy, "prod": prod})
    pick = lambda flag, key, default=None: flag if flag is not None else meta.get(key, default)
    verdict = evaluate_promotion_gate(
        aligned["cand"], aligned["spy"], aligned.get("prod"),
        trade_count=pick(args.trades, "trade_count"),
        oos_days=pick(args.oos_days, "oos_days"),
        n_trials=pick(args.n_trials, "n_trials"),
        no_lookahead=bool(args.no_lookahead or meta.get("no_lookahead", False)),
        costs_included=bool(args.costs_included or meta.get("costs_included", False)),
        candidate_id=args.candidate_id or meta.get("candidate_id", "unnamed_candidate"),
        redlines=DEFAULT_REDLINES,
    )
    if args.json:
        print(json.dumps(verdict.as_dict(), ensure_ascii=False, indent=2))
    else:
        m = verdict.metrics
        print("SQRC V3.1 独立验证与晋级门禁 / Promotion Gate")
        print(f"candidate: {verdict.skb_record['candidate_id']}   对齐样本 aligned: {m.get('oos_observations')}")
        print(f"结论 status: {verdict.status}   production_weight: {verdict.production_weight}   需人工批准 human approval: yes")
        print(f"  样本外交易日 oos_days        : {m.get('oos_days')}")
        print(f"  独立交易/信号 trades         : {m.get('trade_count')}")
        print(f"  候选累计收益 candidate cum   : {fmt(m.get('candidate_cumulative_return'), True)}")
        print(f"  SPY 累计收益 SPY cum         : {fmt(m.get('spy_cumulative_return'), True)}")
        print(f"  超额收益 excess_return       : {fmt(m.get('excess_return'), True)}")
        print(f"  候选最大回撤 candidate MDD   : {fmt(m.get('candidate_max_drawdown'), True)}")
        print(f"  SPY 最大回撤 SPY MDD         : {fmt(m.get('spy_max_drawdown'), True)}")
        print(f"  回撤规则 drawdown rule       : {m.get('drawdown_rule')}")
        print(f"  年化 Sharpe                  : {fmt(m.get('candidate_sharpe'))}")
        print(f"  Deflated Sharpe (n_trials={m.get('n_trials')}): {fmt(m.get('deflated_sharpe_ratio'))}")
        print(f"  与正式收益流相关性 corr      : {fmt(m.get('correlation_with_production'))}")
        print(f"  no_lookahead={m.get('no_lookahead')}  costs_included={m.get('costs_included')}")
        if verdict.failed_rules:
            print("未通过规则 / failed rules:")
            for r, why in zip(verdict.failed_rules, verdict.skb_record["failure_reasons"]):
                print(f"  - {r}: {why}")
    if args.skb_out:
        out = Path(args.skb_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(verdict.skb_record, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if verdict.status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
