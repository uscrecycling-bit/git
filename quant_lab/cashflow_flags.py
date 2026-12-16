"""财务质量警示：便宜但经营现金流为负的股票标 ⚠️（只显示，0 票，不改任何评分或结论）。

数据：fundamentals_pit（SEC companyfacts，按申报日）。只用 asof 当天及以前已申报的数字。
规则：
  ⚠️ 现金流为负   最近申报的 12 个月（多为财年）经营现金流 < 0，且不是金融股
  不适用          金融股（银行、券商的经营现金流随存贷款和交易头寸大幅波动，负数不代表经营差）
  缺数据          没有数字、申报超过 MAX_AGE 天、或同一天申报了多期而分不清是哪一期 → 留空，不猜
F 分数为皮奥特洛斯基 9 项，可算项数 < 7 的不出分（由 fundamentals_pit 保证），金融股不适用。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MAX_AGE = 460  # 天：一个财年 + 申报时间
FIELDS = ["经营现金流", "净利润", "F分数", "F项数"]
FINANCIAL_ETF = "XLF"
EXTRA_FINANCIAL = {"SOFI", "COIN", "HOOD"}  # 不一定在标普行业表里的金融股
COLUMNS = ["代码", "状态", "经营现金流", "净利润", "F分数", "F项数", "申报日"]
WARN, OK, NA, MISSING = "⚠️ 现金流为负", "正常", "不适用（金融）", "缺数据"


def latest(facts: pd.DataFrame, asof) -> pd.DataFrame:
    """每只股票每个字段取 asof 前最近一次申报的值；过旧或同日多值的留空。"""
    asof = pd.Timestamp(asof)
    d = facts[facts["field"].isin(FIELDS) & (facts["filed"] <= asof)].drop_duplicates(["ticker", "field", "filed", "value"])
    d = d[d["filed"] == d.groupby(["ticker", "field"])["filed"].transform("max")]
    d = d[~d.duplicated(["ticker", "field"], keep=False)]
    return d[d["filed"] >= asof - pd.Timedelta(days=MAX_AGE)]


def build(facts: pd.DataFrame, tickers, sectors: dict, asof) -> pd.DataFrame:
    d = latest(facts, asof)
    val = d.pivot(index="ticker", columns="field", values="value").reindex(columns=FIELDS)
    filed = d.pivot(index="ticker", columns="field", values="filed").reindex(columns=FIELDS)
    rows = []
    for t in tickers:
        v = val.loc[t] if t in val.index else pd.Series(np.nan, index=FIELDS)
        f = filed.loc[t] if t in filed.index else pd.Series(pd.NaT, index=FIELDS)
        ocf, ni, fs, fn = (v[k] for k in FIELDS)
        # 净利润要和现金流是同一次申报，否则期间可能不同，不放在一起比
        if f["净利润"] != f["经营现金流"]:
            ni = np.nan
        if f["F分数"] != f["F项数"]:
            fs = fn = np.nan
        if sectors.get(t) == FINANCIAL_ETF or t in EXTRA_FINANCIAL:
            status, fs, fn = NA, np.nan, np.nan
        elif pd.isna(ocf):
            status = MISSING
        else:
            status = WARN if ocf < 0 else OK
        rows.append([t, status, ocf, ni, fs, fn, "" if pd.isna(f["经营现金流"]) else str(f["经营现金流"].date())])
    return pd.DataFrame(rows, columns=COLUMNS)


def yi(x) -> str:
    return "—" if pd.isna(x) else f"{x / 1e8:,.1f}"


def board_note(flags: pd.DataFrame | None, buys) -> str:
    """共振榜的一行提示。flags 缺失时明说没检查，不当成没有问题。"""
    buys = list(buys)
    if not buys:
        return ""
    if flags is None or flags.empty:
        return "**⚠️ 现金流警示**：数据未生成，✅ 名单没有检查现金流。"
    f = flags.set_index("代码")
    bad = [t for t in buys if t in f.index and f.at[t, "状态"] == WARN]
    miss = [t for t in buys if t not in f.index or f.at[t, "状态"] == MISSING]
    s = "**⚠️ 现金流警示**（✅ 名单里经营现金流为负，先查原因；只提醒，不改结论）：" + (
        "、".join(f"{t}（近一年 {yi(f.at[t, '经营现金流'])} 亿美元，{f.at[t, '申报日']} 申报）" for t in bad) or "无")
    return s + (f"；缺数据 {len(miss)} 只：{'、'.join(miss[:8])}{' 等' if len(miss) > 8 else ''}" if miss else "") + "。金融股不适用。"
