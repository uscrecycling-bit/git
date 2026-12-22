"""V3.0 P0：统一合同的只读审计。核对现有各个输出是不是同一天、同一价格、同一结论，以及模型之间重复多少。

python scripts/sqm_contract_audit.py [--tickers TSLA,NVDA,SPY,QQQ,SPCX] [--strict]
只读现有文件，不下载、不改信号 / 权重 / 登记表；只写 shared/研究/V3-P0-统一审计.md。
--strict：有“必须修”的问题时返回 1（以后接进工作流时用；现在没有接）。不构成投资建议。"""
from __future__ import annotations

import argparse
import json
import re
import sys
from itertools import combinations
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import signals as sg  # noqa: E402
from quant_lab.unified_model.scoring import DEFAULT_WEIGHTS  # noqa: E402

REPORT_MAX_AGE = 5    # 完整报告比基准日早超过几个自然日算过期
OUT = ROOT / "shared" / "研究" / "V3-P0-统一审计.md"
FOCUS = ["TSLA", "NVDA", "SPY", "QQQ", "SPCX"]
SHORT_HISTORY = 200


def overlap(sig: pd.DataFrame, min_names: int = 10) -> pd.DataFrame:
    """同一天各模型的看多名单重复多少：重合率 = 共同看多 ÷ 较短名单。"""
    g = {m: set(x.loc[x["方向"] == "多", "代码"]) for m, x in sig.groupby("模型")}
    g = {m: v for m, v in g.items() if len(v) >= min_names}
    rows = []
    for a, b in combinations(g, 2):
        if len(g[a]) > len(g[b]):
            a, b = b, a
        rows.append({"较短名单": a, "只数": len(g[a]), "较长名单": b, "较长只数": len(g[b]), "共同看多": len(g[a] & g[b]),
                     "重合率": len(g[a] & g[b]) / len(g[a])})
    cols = ["较短名单", "只数", "较长名单", "较长只数", "共同看多", "重合率"]
    return pd.DataFrame(rows, columns=cols).sort_values(["重合率", "共同看多"], ascending=False)


def price_check(prices: dict[str, dict], tol: float = 0.002) -> list[str]:
    """prices：{来源: {"date": 日期或 None, "close": 收盘}}，以 kline 为准。返回不一致的说明。"""
    base, bad = prices.get("kline"), []
    if not base:
        return ["没有 kline 基准"]
    for s, v in prices.items():
        if s == "kline":
            continue
        if v.get("date") and str(v["date"])[:10] != base["date"]:
            bad.append(f"{s} 日期 {str(v['date'])[:10]} ≠ {base['date']}")
        elif v.get("close") is not None and abs(float(v["close"]) / base["close"] - 1) > tol:
            bad.append(f"{s} 收盘 {float(v['close']):.2f} ≠ {base['close']:.2f}")
    return bad


def isolation(board: pd.DataFrame, value: set[str]) -> list[str]:
    """正式选股只能来自已验证的价值因子：选股分 > 0 或结论为买的股票必须都在价值名单里。"""
    bad = []
    if set(DEFAULT_WEIGHTS) != {"价值因子"}:
        bad.append(f"正式权重里有价值因子以外的项：{sorted(DEFAULT_WEIGHTS)}")
    picked = set(board.loc[(pd.to_numeric(board["选股分"], errors="coerce") > 0) | board["统一结论"].astype(str).str.startswith("✅"), "代码"])
    if picked - value:
        bad.append(f"不在价值名单却进入正式选股：{sorted(picked - value)[:10]}")
    return bad


def stale(last: dict[str, str], ref: str) -> pd.Series:
    """每个文件最后日期落后基准日的分布。"""
    return pd.Series(last).where(lambda s: s < ref).dropna()


def last_date(p: Path, col: int = 0) -> str:
    return str(pd.read_csv(p, usecols=[col]).iloc[-1, 0])[:10]


def report_age(ref: str, folder: Path | None = None) -> pd.DataFrame:
    """完整报告标题里的收盘日期（# TSLA 完整分析报告 · 2026-12-04 收盘 …）离基准日几天。读不到日期的不猜。"""
    rows = []
    for p in sorted((folder or ROOT / "shared" / "分析报告").glob("*.md")):
        head = p.read_text(encoding="utf-8").split("\n", 1)[0]
        m = re.search(r"20\d\d-\d\d-\d\d", head)
        if m:
            rows.append({"代码": p.stem, "日期": m.group(), "天数": (pd.Timestamp(ref) - pd.Timestamp(m.group())).days})
    return pd.DataFrame(rows, columns=["代码", "日期", "天数"])


def collect(t: str, board: pd.DataFrame, card: dict, ew: pd.DataFrame, tt: pd.DataFrame, tc: pd.DataFrame) -> tuple[dict, dict]:
    k = pd.read_csv(ROOT / "data" / "kline" / f"{t}.csv", index_col=0)
    px = {"kline": {"date": str(k.index[-1])[:10], "close": float(k["Close"].iloc[-1])}}
    b = board[board["代码"] == t]
    say = {"历史天数": len(k)}
    if len(b):
        x = b.iloc[0]
        px["共振榜"] = {"date": None, "close": x["收盘"]}
        say |= {"SQM 正式": x["统一结论"], "大道至简": x["结论"], "三合一": x["最终结论"], "趋势总分": x["趋势分"]}
    c = next((r for r in card.get("rows", []) if r.get("ticker") == t), None)
    if c:
        px["评分卡"] = {"date": card.get("data_date"), "close": c.get("price")}
        say |= {"评分卡总分": c.get("total"), "评分卡权重%": c.get("weight")}
    for name, d in (("波浪", ew), ("趋势卡", tc), ("海龟", tt)):
        r = d[d["代码"] == t]
        if len(r):
            px[name] = {"date": r["日期"].iloc[0], "close": r["收盘"].iloc[0]}
    if len(tt[tt["代码"] == t]):
        say["海龟持仓"] = "、".join(f"{r['系统']} {int(r['持仓Unit'])}单位" for _, r in tt[tt["代码"] == t].iterrows())
    return px, say


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", default=",".join(FOCUS))
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args()
    board = pd.read_csv(ROOT / "data" / "resonance_board.csv")
    card = json.loads((ROOT / "docs" / "scorecard.json").read_text(encoding="utf-8"))
    ew, tt, tc = (pd.read_csv(ROOT / "data" / f) for f in ("elliott_scan.csv", "turtle_scan.csv", "trend_cards.csv"))
    ref = last_date(ROOT / "data" / "kline" / "SPY.csv")
    must, L = [], [f"# V3.0 P0 · 统一审计（数据日 {ref}）", "",
                   "只读检查，由 `scripts/sqm_contract_audit.py` 生成；没有改任何信号、权重或正式结论。不构成投资建议。", ""]

    L += ["## 1. 同一只股票，各处的日期和价格", "", "| 代码 | 核对的来源 | 结果 |", "|---|---|---|"]
    says = {}
    for t in [x.strip().upper() for x in a.tickers.split(",") if x.strip()]:
        px, says[t] = collect(t, board, card, ew, tt, tc)
        bad = price_check(px)
        must += [f"{t}：{x}" for x in bad]
        note = f"（历史只有 {says[t]['历史天数']} 天，长周期指标不可用）" if says[t]["历史天数"] < SHORT_HISTORY else ""
        L.append(f"| {t} | {'、'.join(px)} | {'；'.join(bad) if bad else '一致'}{note} |")

    keys = ["SQM 正式", "大道至简", "三合一", "趋势总分", "评分卡总分", "评分卡权重%", "海龟持仓"]
    f = lambda v: "—" if v is None or v != v else f"{v:g}" if isinstance(v, (int, float)) else str(v).replace("|", "/")  # noqa: E731
    L += ["", "## 2. 同一只股票，各套模型怎么说", "", "只有“SQM 正式”是正式结论，其余都是观察。", "",
          "| 代码 | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    L += [f"| {t} | " + " | ".join(f(s.get(k)) for k in keys) + " |" for t, s in says.items()]

    sig = sg.load_all()
    day = sig["日期"].max()
    today = sig[sig["日期"] == day]
    ov = overlap(today)
    L += ["", f"## 3. 模型重复（{day} 的看多名单，每个模型 ≥10 只）", "",
          f"当天 {today['模型'].nunique()} 个模型发了信号。重合率 = 共同看多 ÷ 较短名单；≥80% 的不能当作独立的两票。", "",
          "| 较短名单 | 只数 | 较长名单 | 只数 | 重合率 |", "|---|---:|---|---:|---:|"]
    L += [f"| {r.较短名单} | {r.只数} | {r.较长名单} | {r.较长只数} | {r.重合率:.0%} |" for r in ov[ov["重合率"] >= 0.8].itertuples()]
    c = [x for x in ("技术", "情绪", "趋势分", "多信号分", "大师_大师综合", "资金", "选股分") if x in board]
    cr = board[c].apply(pd.to_numeric, errors="coerce").corr("spearman")
    hi = [(x, y, cr.loc[x, y]) for x, y in combinations(c, 2) if abs(cr.loc[x, y]) >= 0.7]
    L += ["", "打分之间的相关（全市场截面，Spearman ≥0.7）：" + "；".join(f"{x}–{y} {v:.2f}" for x, y, v in sorted(hi, key=lambda z: -z[2])) + "。"]

    val = today.loc[today["模型"] == "价值因子", "代码"]
    iso = isolation(board, set(val)) if len(val) else ["当天没有价值因子名单，无法核对"]
    must += iso
    L += ["", "## 4. 正式和观察有没有混在一起", "", "- 正式选股：" + ("；".join(iso) if iso else f"通过。选股分只来自价值因子（{len(val)} 只）。")]
    try:
        reg = json.loads((ROOT / "data" / "model_registry.json").read_text(encoding="utf-8"))
        miss = sorted(set(sig["模型"]) - set(reg))
        L.append("- 登记表：" + (f"有信号但没登记：{'、'.join(miss)}" if miss else "所有发信号的模型都已登记。"))
    except (OSError, ValueError):
        must.append("模型登记表读不了")

    kl = stale({p.stem: last_date(p) for p in (ROOT / "data" / "kline").glob("*.csv")}, ref)
    fl_all = {p.stem: last_date(p) for p in (ROOT / "data" / "flow").glob("*.csv")}
    fl = stale(fl_all, ref)
    L += ["", "## 5. 数据有没有过期", "", "| 数据 | 文件数 | 落后于基准日 | 最旧 |", "|---|---:|---:|---|",
          f"| 日线 | {len(list((ROOT / 'data' / 'kline').glob('*.csv')))} | {len(kl)} | {kl.min() if len(kl) else '—'} |",
          f"| 主力资金 | {len(fl_all)} | {len(fl)} | {fl.min() if len(fl) else '—'} |", "",
          "落后的数据和最新价放在一起排名，会把不同日期混算；统一合同要求标“过期”，不能当成当天。"]

    old = sorted(set(board.loc[board["统一结论"].astype(str).str.startswith("✅"), "代码"]) & set(kl.index))
    if old:
        must.append(f"正式名单里有 {len(old)} 只的日线没更新到 {ref}：{'、'.join(old)}")
    rep = report_age(ref)
    exp = rep[rep["天数"] > REPORT_MAX_AGE].sort_values("天数", ascending=False)
    if len(exp):
        must.append(f"{len(exp)} / {len(rep)} 份完整报告过期超过 {REPORT_MAX_AGE} 天，不能当最新报告读（最旧 {exp['日期'].iloc[0]}）")
    six = json.loads((ROOT / "docs" / "sixa.json").read_text(encoding="utf-8"))
    miss = [t for t in says if t not in six.get("instruments", {})]
    if miss:
        must.append(f"统一入口 docs/sixa.json 缺少：{'、'.join(miss)}")
    votes = sorted(set(today["模型"]) & sg.retired())
    L += ["", "## 6. 旧模型退役", "", f"- 退役 {len(sg.retired())} 个（`data/retired_models.json`），不再计票；当天数据里仍有它们旧信号的：{len(votes)} 个（退役前写入，历史保留）。"]

    L += ["", "## 7. 必须修", ""] + ([f"- {x}" for x in must] if must else ["- 本次核对没有发现日期、价格或正式名单不一致。"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 1 if a.strict and must else 0


if __name__ == "__main__":
    raise SystemExit(main())
