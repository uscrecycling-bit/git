"""聪明钱报告 → shared/聪明钱.md：知名基金 13F 季度变动 + 七大科技股内部人 Form 4 公开市场买卖。
数据来自 SEC EDGAR（免费官方）。13F 延迟约 45 天，只看方向。不构成投资建议。"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import sec_smart_money as sm  # noqa: E402

MAG7 = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA"]


def names(df, col="nameOfIssuer", extra=None, n=6):
    if df is None or len(df) == 0:
        return "—"
    out = []
    for _, r in df.head(n).iterrows():
        s = str(r[col]).title()
        if extra == "chg" and pd.notna(r.get("股数变化%")):
            s += f"（{r['股数变化%']:+.0f}%）"
        out.append(s)
    return "、".join(out)


def consensus(funds: list[tuple[str, dict]]) -> tuple[str, list[dict], list[str]]:
    """（季度, 共识行, 没计入的基金）。只比同一季度（基金家数最多的一季）；按 CUSIP + 证券类型分开，同一家基金对同一证券只算一票。"""
    seen = pd.Series([c["季度"] for _, c in funds], dtype=object).value_counts()
    quarter = max((q for q in seen.index if seen[q] == seen.max()), default="")      # 披露季里先报的只有一两家，用家数最多的那一季
    rows: dict[tuple, dict] = {}
    for label, c in funds:
        if c["季度"] != quarter:
            continue
        for key, side in (("新建仓", "买"), ("加仓", "买"), ("减仓", "卖"), ("清仓", "卖")):
            for _, r in c["全部"][key].iterrows():
                v = rows.setdefault((r["cusip"], r["kind"]), {"名称": str(r["nameOfIssuer"]).title(), "类别": r["title"], "买": [], "卖": []})
                if label not in v["买"] + v["卖"]:
                    v[side].append(label)
    same = pd.Series([v["名称"] for v in rows.values()], dtype=object).value_counts()
    for v in rows.values():
        if same[v["名称"]] > 1:
            v["名称"] += f"（{v['类别']}）"          # 同一公司多个股类分开列，不合并计票
        if v["买"] and v["卖"]:
            v["名称"] += " ⚖️分歧"
    out = sorted(rows.values(), key=lambda v: (len(v["买"]) - len(v["卖"]), len(v["买"])), reverse=True)
    return quarter, out, [f"{n}（{c['季度']}）" for n, c in funds if c["季度"] != quarter]


def main():
    L = [f"# 聪明钱 · {pd.Timestamp.today():%Y-%m-%d}", "",
         "> SEC 官方数据。13F 是季度末持仓、约 45 天后才公布，只能看大方向；内部人买入比卖出更有信息量（卖出常因个人原因）。不构成投资建议。", "",
         "## 一、知名基金 13F：上季度在买什么、卖什么", ""]
    funds: list[tuple[str, dict]] = []
    detail: list[str] = []
    for cik, label in sm.FUNDS.items():
        try:
            c = sm.fund_changes(cik)
        except Exception as e:  # noqa: BLE001
            detail += [f"#### {label}", f"取数失败：{str(e)[:120]}", ""]
            continue
        if "错误" in c:
            detail += [f"#### {label}（{c['名称']}）", c["错误"], ""]
            continue
        top = "、".join(f"{str(n).title()} {p:.0f}%" for n, p in c["前五大"])
        size = f"{c['总市值'] / 1e9:,.1f} 十亿美元"
        more = lambda k: f"（共 {c['只数'][k]} 只，列前 6）" if c["只数"][k] > 6 else ""  # noqa: E731
        funds.append((label.split("（")[0], c))
        detail += [f"#### {label}（{c['名称']}）· {c['季度']}（{c['申报日']} 公布）",
              f"- 总持仓 {size}；前五大：{top}",
              f"- 🆕 新建仓：{names(c['新建仓'])}{more('新建仓')}",
              f"- ➕ 加仓 ≥20%：{names(c['加仓'], extra='chg')}{more('加仓')}",
              f"- ➖ 减仓 ≥20%：{names(c['减仓'], extra='chg')}{more('减仓')}",
              f"- ❌ 清仓：{names(c['清仓'])}{more('清仓')}"]
        if len(c["待核"]):
            detail.append(f"- ⚠️ 待核（像拆并股，不算加减仓）：{names(c['待核'], n=20)}")
        detail.append("")
    quarter, rank, skipped = consensus(funds)
    L += [f"### 🧭 聪明钱共识（{quarter or '无可用季度'}：新建仓/加仓 ≥20% 记买，减仓 ≥20%/清仓 记卖）", "",
          "| 股票 | 买入家数 | 卖出家数 | 谁在买 | 谁在卖 |", "|---|---:|---:|---|---|"]
    for v in [v for v in rank if len(v["买"]) >= 2][:12] + [v for v in rank[::-1] if len(v["卖"]) >= 2 and len(v["买"]) < 2][:8]:
        L.append(f"| {v['名称']} | {len(v['买'])} | {len(v['卖'])} | {'、'.join(v['买']) or '—'} | {'、'.join(v['卖']) or '—'} |")
    if skipped:
        L += ["", f"季度不同、没有计入：{'、'.join(skipped)}。"]
    L += ["", "上面是至少两家同向操作的股票（先列净买入最多的，再列净卖出最多的）。", "", "### 各基金明细", ""] + detail
    L += ["## 二、七大科技股内部人（近 90 天，公开市场）", "", "| 代码 | 买入笔数 | 买入金额 | 卖出笔数 | 卖出金额 | 最近一笔 |", "|---|---:|---:|---:|---:|---|"]
    try:
        tc = sm.ticker_cik()
    except Exception as e:  # noqa: BLE001
        tc = {}
        L.append(f"| 取数失败 | {e} | | | | |")
    for t in MAG7:
        if t not in tc:
            continue
        try:
            d = sm.insider_form4(tc[t])
        except Exception as e:  # noqa: BLE001
            L.append(f"| {t} | 失败：{str(e)[:60]} | | | | |")
            continue
        if d.empty:
            L.append(f"| {t} | 0 | — | 0 | — | — |")
            continue
        b, s = d[d["类型"] == "买入"], d[d["类型"] == "卖出"]
        last = d.sort_values("日期").iloc[-1]
        L.append(f"| {t} | {len(b)} | {b['金额'].sum() / 1e6:,.1f}M | {len(s)} | {s['金额'].sum() / 1e6:,.1f}M | "
                 f"{last['日期']} {last['人']}（{last['职位'] or '董事/股东'}）{last['类型']} {last['股数']:,.0f} 股 @ {last['价格']:.2f} |")
    L += ["", "内部人公开市场**买入**（尤其多位高管同时买）历来是比较可靠的偏多信号；卖出多为计划减持（10b5-1），参考价值低。"]
    text = "\n".join(L) + "\n"
    (ROOT / "shared" / "聪明钱.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
