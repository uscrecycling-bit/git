"""把估值结果写成中文报告（Markdown）。只排版，不改数字。"""
from __future__ import annotations

from . import params as P
from .facts import Facts

NAME = {"rev": "营收", "ebit": "营业利润", "ni": "净利润", "cash": "现金", "debt": "有息负债", "da": "折旧摊销", "gross": "毛利", "eps_fwd": "预期每股收益", "equity": "净资产", "rev_yoy": "营收增长"}
RISK = {
    "暂时亏损": "利润率可能回不到历史水平；亏损期间现金消耗会稀释价值。",
    "IPO 高成长": "营收增长一旦放慢，或成熟期利润率达不到假设，价值会大幅下降；限售股解禁和股权激励会稀释。",
    "亏损成长": "公司可能需要再融资；利润率转正的时间不确定。", "周期": "景气回落时营收和利润会同时下降；历史利润率区间也可能因行业格局改变而失效。",
    "高成长盈利": "增长放慢和利润率回落会同时压低价值。", "薄利转型": "利润率能否恢复是最大的变量；新业务没有收入，本模型没有计入。",
    "银行": "信贷损失上升、利率变化和监管资本要求会影响 ROE。", "REIT": "利率上升会推高折现率和融资成本；租户违约会影响 AFFO。",
    "发电公用": "电价、燃料价格和负债水平影响很大；高负债会放大股价波动。", "多元化": "分部利润率假设和资本开支回报决定结果。", "稳定盈利": "增长和利润率低于假设。"}


def u(x):
    return "—" if x is None else f"${x:,.2f}" if abs(x) < 100 else f"${x:,.0f}"


def pct(x, d=1):
    return "—" if x is None else f"{x * 100:.{d}f}%"


def val(k, v) -> str:
    if v is None:
        return "—"
    if isinstance(v, dict):
        return "见下表"
    if isinstance(v, (tuple, list)):
        return " / ".join(val(k, x) for x in v)
    if isinstance(v, str):
        return v
    if any(w in k for w in ("率WACC", "增长", "利润率", "回报", "成本", "ROE", "派息率", "资本化率")) and "PEG" not in k:
        return pct(v)
    if any(w in k for w in ("营收", "EBITDA", "NOI")) and "倍数" not in k and "EV/" not in k:
        return f"{v:,.1f} 十亿美元"
    if any(w in k for w in ("EPS", "每股")):
        return f"${v:,.2f}"
    return f"{v:.2f}"


def hist_lines(h: dict | None, symbol: str) -> list[str]:
    """历史估值一节。h：{"表": history.table(), "起": 日期, "价值": [...]}。"""
    if not h:
        return []
    x = lambda k, v: "—" if v is None else pct(v) if k == "FCF Yield" else f"{v:.2f}" if k == "PEG" else f"{v:.1f}"  # noqa: E731
    L = ["", "## 6. 历史估值", "", f"![历史估值](history/{symbol}.svg)", "", "| 指标 | 当前 | 3 年低位 / 中位 / 高位 | 3 年分位 | 5 年低位 / 中位 / 高位 | 5 年分位 |", "|---|---:|---|---:|---|---:|"]
    for z in h["表"]:
        c = [f"| {z['指标']} | {x(z['指标'], z['当前'])} "]
        for y in ("3年", "5年"):
            q = z[y]
            c.append("| 历史不够 | — " if not q else "| " + " / ".join(x(z["指标"], q[k]) for k in ("低20%", "中位", "高80%")) + f" | {'—' if q['分位'] is None else pct(q['分位'], 0)} ")
        L.append("".join(c) + "|")
    L += ["", "低位、高位是 20% 和 80% 分位。分位越高越贵（FCF Yield 已换算成同一方向）。每一天只用当天已经可用的财报。PEG 用每股收益同比，增长不在 8%–100% 时留空；亏损时 PE 留空。有效天数不足七成时写“历史不够”。"]
    v = h.get("价值") or []
    if len(v) > 1:
        a = next((q for q in reversed(v[:-1]) if q["日期"] <= h["一年前"]), None)
        L += ["", "| 时点 | 收盘 | 基准价值 | 价格偏离 | 类型 / 方法 |", "|---|---:|---:|---:|---|"]
        L += [f"| {q['日期']} | {u(q['收盘'])} | {u(q['基准'])} | {pct(q['价格偏离'], 0)} | {q['类型']} / {q['方法']} |" for q in (h["年末"] + [v[-1]])]
        if a and a["基准"] > 0 and v[-1]["基准"] > 0:
            L += ["", f"基准价值一年变化 {v[-1]['基准'] / a['基准'] - 1:+.0%}，同期股价 {v[-1]['收盘'] / a['收盘'] - 1:+.0%}。" + ("一年里企业类型变过，方法不同，两个数不完全可比。" if a["类型"] != v[-1]["类型"] else "")]
        b = [q["基准"] for q in h["年末"] + [v[-1]]]
        if len(b) >= 3 and (min(b) <= 0 or max(b) / min(b) > 6):
            L += ["", "⚠️ 基准价值在这几年之间变化超过 6 倍，或曾经归零：对这家公司，模型结果很不稳定，不要把单个数字当真。"]
        L += ["", "历史价值只用 SEC 数据，不含分部、预期利润等只有当前值的补充，所以最后一行可能和第 1 节不同。"]
    return L


def render(f: Facts, r: dict, history: dict | None = None) -> str:
    v = r["区间"]
    L = [f"# {f.symbol} {f.name} · 智能估值报告", "",
         f"价格日 {f.price_as_of}（收盘 {u(f.price)}）｜财报截至 {f.period_end}，{f.available_from} 起可用｜引擎 {P.VERSION}｜💭 **观察，0 票，不进入正式模型**", "",
         "## 1. 结论", ""]
    if v is None:
        return "\n".join(L + ["数据不足，无法估值。原因见方法表。", ""] + [f"- {n}：{m['原因']}" for n, m in r["方法"].items()] + ["", "不构成投资建议。"]) + "\n"
    L += [f"**{r['结论']}。** 基准价值 {u(v[1])}，现价比它{'高' if f.price > v[1] else '低'} {abs(f.price / v[1] - 1):.0%}。可信度：**{r['可信度']}**。", "",
          "| 悲观 | 基准 | 乐观 | 现价 | 安全边际（按基准） |", "|---:|---:|---:|---:|---:|", f"| {u(v[0])} | {u(v[1])} | {u(v[2])} | {u(f.price)} | {pct(r['安全边际'], 0)} |", "",
          "安全边际 = 1 − 现价 ÷ 基准价值；负数表示现价高于基准价值。三个情景不是概率。", ""]
    if r["扣分"]:
        L += ["可信度扣分：" + "；".join(r["扣分"]) + "。", ""]
    L += ["## 2. 为什么用这个方法", "", f"企业类型：**{r['类型']}**。{r['分类理由']}主方法是 **{r['主方法']}**。", "",
          "| 方法 | 作用 | 悲观 / 基准 / 乐观 | 说明 |", "|---|---|---|---|"]
    order = {"主方法": 0, "参考": 1, "未采用": 2}
    for n, m in sorted(r["方法"].items(), key=lambda x: order[x[1]["作用"]]):
        x = " / ".join(u(z) for z in m["每股"]) if m["每股"] and m["作用"] != "未采用" else "—"
        why = m["原因"]
        for a, b in NAME.items():
            why = why.replace(f"：{a}", f"：{b}").replace(f"、{a}", f"、{b}")
        L.append(f"| {n} | {m['作用']} | {x} | {why or '—'} |")
    L += ["", "参考方法只用来对照，不和主方法取平均。" + ("P/AFFO、P/FFO 和 DDM 用的是同一组股息和折现假设，数学上等价，不是三份独立证据；NAV 才是独立对照。" if f.business == "reit" else ""), "",
          "## 3. 核心财务（过去 12 个月，十亿美元）", "", "| 项目 | 数值 | 项目 | 数值 |", "|---|---:|---|---:|"]
    n1 = lambda x: "—" if x is None else f"{x:,.2f}"  # noqa: E731
    L += [f"| 市值 | {n1(f.mcap)} | 股数（十亿，{f.shares_basis}） | {n1(f.shares)} |", f"| 营收 | {n1(f.rev)} | 营收同比 | {pct(f.rev_yoy)} |",
          f"| 营业利润 | {n1(f.ebit)} | 营业利润率 | {pct(f.ebit / f.rev) if f.ebit is not None and f.rev else '—'} |", f"| 净利润 | {n1(f.ni)} | 每股收益 | {u(f.eps)} |",
          f"| 现金及短期投资 | {n1(f.cash)} | 有息负债 | {n1(f.debt)} |"]
    if f.business == "bank":
        L.append(f"| 普通股净资产 | {n1(f.equity)} | ROE | {pct(f.ni / f.equity)} |")
    if f.business == "reit":
        L.append(f"| 每股 AFFO | {u(f.affo_ps)} | 每股股息 | {u(f.dps)} |")
    m = r["方法"][r["主方法"]]
    L += ["", "## 4. 关键假设", "", "| 假设 | 悲观 / 基准 / 乐观，或基准值 |", "|---|---|"]
    L += [f"| {k} | {val(k, x)} |" for k, x in m["输入"].items() if k != "分部"]
    L.append(f"| 无风险利率 / 股权风险溢价 | {pct(f.rf, 2)} / {pct(P.ERP)} |")
    if "分部" in m["输入"]:
        L += ["", "| 分部 | 年化营收 | 当前利润率 | 起始增长 | 企业价值（悲观 / 基准 / 乐观，十亿美元） |", "|---|---:|---:|---:|---|"]
        L += [f"| {n} | {x['年化营收']:,.1f} | {pct(x['当前利润率'])} | {pct(x['起始增长'])} | {' / '.join(f'{z:,.0f}' for z in x['企业价值'])} |" for n, x in m["输入"]["分部"].items()]
    s = r["敏感性"]
    if s:
        a, b = s["折现率步长"], s["增长步长"]
        L += ["", "## 5. 敏感性（基准价值，每股）", "", f"| 折现率 \\ 增长 | −{b:.1%} | 不变 | +{b:.1%} |", "|---|---:|---:|---:|"]
        L += [f"| {'−' if i == 0 else '+' if i == 2 else ''}{'不变' if i == 1 else f'{a:.1%}'} | " + " | ".join(u(z) for z in row) + " |" for i, row in enumerate(s["表"])]
    else:
        L += ["", "## 5. 敏感性", "", "主方法是倍数法，折现率和增长的影响已经体现在三情景里。"]
    L += hist_lines(history, f.symbol)
    L += ["", "## 7. 市场在预期什么", ""]
    if r["反推起始增长"] is not None:
        L.append(f"在基准利润率和折现率下，现价相当于要求营收未来 10 年平均每年增长约 **{pct(r['反推10年复合增长'])}**（起始 {pct(r['反推起始增长'])}，逐年降到永续水平）。本模型对这种规模企业的起始增长上限是 {pct(r['规模增长上限'], 0)}。")
    elif f.business in ("bank", "reit"):
        L.append("银行和 REIT 不做营收反推。")
    else:
        L.append("在基准利润率下，即使营收起始增长假设到 150%，也得不到现价。说明市场还计入了更高的利润率，或者现有业务以外的价值；本模型没有计入这些。")
    L += ["", "## 8. 主要风险", "", f"- {RISK[r['类型']]}", f"- 结果对假设很敏感：乐观价值是悲观价值的 {v[2] / v[0]:.1f} 倍。" if v[0] > 0 else "- 悲观情景下股权价值接近零。"]
    L += ["", "## 9. 数据来源与完整性", ""] + [f"- {k}：{x}" for k, x in f.sources.items()] + [f"- ⚠️ {x}" for x in f.notes]
    gone = [n for n, x in r["方法"].items() if x["状态"] == "缺数据"]
    L += [f"- 缺数据、没有计算的方法：{'、'.join(gone)}" if gone else "- 没有因缺数据而跳过的方法"]
    L += ["", "## 10. 什么时候重新评估", "", "发布新财报；发生重大融资、并购或拆股；10 年期美债变动超过 0.5 个百分点；股价变动超过 25%。", "",
          "本报告由规则自动生成，没有人工改动数字。独立样本检验没有证明它能预测涨跌，仅供研究，不构成投资建议。"]
    return "\n".join(L) + "\n"
