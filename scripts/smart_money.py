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


def main():
    L = [f"# 聪明钱 · {pd.Timestamp.today():%Y-%m-%d}", "",
         "> SEC 官方数据。13F 是季度末持仓、约 45 天后才公布，只能看大方向；内部人买入比卖出更有信息量（卖出常因个人原因）。不构成投资建议。", "",
         "## 一、知名基金 13F：上季度在买什么、卖什么", ""]
    for cik, label in sm.FUNDS.items():
        try:
            c = sm.fund_changes(cik)
        except Exception as e:  # noqa: BLE001
            L += [f"### {label}", f"取数失败：{str(e)[:120]}", ""]
            continue
        if "错误" in c:
            L += [f"### {label}（{c['名称']}）", c["错误"], ""]
            continue
        top = "、".join(f"{str(n).title()} {p:.0f}%" for n, p in c["前五大"])
        L += [f"### {label}（{c['名称']}）· {c['季度']}（{c['申报日']} 公布）",
              f"- 总持仓 {c['总市值'] / 1e9:,.1f} 十亿美元；前五大：{top}",
              f"- 🆕 新建仓：{names(c['新建仓'])}",
              f"- ➕ 加仓 ≥20%：{names(c['加仓'], extra='chg')}",
              f"- ➖ 减仓 ≥20%：{names(c['减仓'], extra='chg')}",
              f"- ❌ 清仓：{names(c['清仓'])}", ""]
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
