"""方向层两个经典模型（月频，每月最后一个交易日调仓，下个月持有）：

A 行业轮动（Faber / 欧奈尔"跟着强势行业走"）：
  SPDR 行业 ETF 中，按 3/6/12 个月平均涨幅排名，持有最强 3 个（等权）；
  加趋势过滤版：所选行业自身低于 10 个月均线的那一份改拿国债。
B 双动量（Antonacci GEM）：
  SPY 12 个月涨幅 > 国债 12 个月收益 → 持有 SPY 和 EFA（海外）中 12 个月更强的那个；否则持有 AGG（债券）。
对照：SPY 买入持有、行业等权。发现期到 2014 年，验证期 2015 起；每次换仓按 10bp 计成本。不构成投资建议。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import pro_model as pm  # noqa: E402
from quant_lab.data import load_fred  # noqa: E402

SECTORS = {"XLK": "科技", "XLF": "金融", "XLV": "医疗", "XLY": "可选消费", "XLP": "必需消费", "XLE": "能源",
           "XLI": "工业", "XLB": "材料", "XLU": "公用事业", "XLRE": "房地产", "XLC": "通信"}
THEMES = {"SMH": "半导体", "IGV": "软件", "XBI": "生物科技", "ITA": "军工", "URA": "铀/核能", "GDX": "金矿",
          "KRE": "地区银行", "XHB": "住房建筑", "TAN": "太阳能", "COPX": "铜矿"}
SPLIT = pd.Timestamp("2015-01-01")
COST = 0.001


def perf(r: pd.Series) -> str:
    r = r.dropna()
    if len(r) < 24:
        return "样本不足"
    eq = (1 + r).cumprod()
    cagr = eq.iloc[-1] ** (12 / len(r)) - 1
    sh = r.mean() / r.std() * np.sqrt(12)
    dd = (eq / eq.cummax() - 1).min()
    return f"年化 {cagr:+6.1%}  夏普 {sh:4.2f}  最大回撤 {dd:+6.1%}"


def mom(m: pd.DataFrame) -> pd.DataFrame:
    return (m / m.shift(3) - 1 + m / m.shift(6) - 1 + m / m.shift(12) - 1) / 3


def turnover_cost(w: pd.DataFrame) -> pd.Series:
    return w.diff().abs().sum(axis=1).fillna(0) * COST


def main():
    tick = list(SECTORS) + list(THEMES) + ["SPY", "EFA", "AGG"]
    px = pm.download_prices(tick, "1999-01-01")["Close"]
    m = px.resample("ME").last()
    ret = m.pct_change()
    bill = (load_fred("DTB3", "1999-01-01") / 100).resample("ME").last().ffill()
    bill_m = bill / 12

    L = ["===== 方向层：行业轮动 + 双动量（月频）=====", ""]
    # ---------- A 行业轮动 ----------
    sec = [s for s in SECTORS if s in m]
    ms = mom(m[sec])
    ma10 = m[sec].rolling(10).mean()
    rank = ms.rank(axis=1, ascending=False)
    pick = (rank <= 3) & ms.notna()
    w_plain = pick.div(pick.sum(axis=1), axis=0).fillna(0)
    above = m[sec] > ma10
    w_filt = (pick & above).div(pick.sum(axis=1), axis=0).fillna(0)
    nxt = ret[sec].shift(-1)
    r_plain = (w_plain * nxt).sum(axis=1) - turnover_cost(w_plain)
    cash_f = 1 - w_filt.sum(axis=1)
    r_filt = (w_filt * nxt).sum(axis=1) + cash_f * bill_m.reindex(m.index).ffill().shift(-1).fillna(0) - turnover_cost(w_filt)
    r_ew = nxt.mean(axis=1)
    r_spy = ret["SPY"].shift(-1)
    start = ms.dropna(how="all").index[12]
    L.append("A. 行业轮动（最强 3 个行业）")
    for name, a, b in (("发现期 ~2014", start, SPLIT), ("验证期 2015 起", SPLIT, None)):
        L.append(f"  【{name}】")
        for n, r in (("强势 3 行业", r_plain), ("强势 3 行业＋趋势过滤", r_filt), ("行业等权", r_ew), ("SPY 买入持有", r_spy)):
            L.append(f"    {n:<16} {perf(r.loc[a:b].iloc[:-1])}")
    # ---------- B 双动量 ----------
    r12 = m / m.shift(12) - 1
    b12 = bill.reindex(m.index).ffill()  # 年化利率近似 12 个月国债收益
    gem = pd.Series(index=m.index, dtype=object)
    for d in m.index:
        if pd.isna(r12.at[d, "SPY"]) or pd.isna(r12.at[d, "EFA"]) or pd.isna(b12.get(d)):
            continue
        gem[d] = ("SPY" if r12.at[d, "SPY"] >= r12.at[d, "EFA"] else "EFA") if r12.at[d, "SPY"] > b12[d] else "AGG"
    gem = gem.dropna()
    gem = gem[gem.index >= ret["AGG"].first_valid_index()]
    r_gem = pd.Series({d: ret[a].shift(-1).get(d, np.nan) for d, a in gem.items()})
    r_gem -= (gem != gem.shift()).astype(float) * 2 * COST
    L += ["", "B. 双动量（SPY / EFA / AGG）"]
    for name, a, b in (("发现期 ~2014", None, SPLIT), ("验证期 2015 起", SPLIT, None)):
        L.append(f"  【{name}】")
        L.append(f"    {'双动量':<16} {perf(r_gem.loc[a:b].iloc[:-1])}  换仓 {int((gem.loc[a:b] != gem.loc[a:b].shift()).sum())} 次")
        L.append(f"    {'SPY 买入持有':<16} {perf(r_spy.loc[gem.index[0]:].loc[a:b].iloc[:-1])}")
    # ---------- 当前方向 ----------
    d = m.index[-1]
    L += ["", f"===== 当前方向（{d:%Y-%m-%d}，按 3/6/12 个月平均涨幅）=====", "", "行业（★ = 轮动模型本月持有；✓ = 在 10 个月均线上方）："]
    cur = ms.loc[d].sort_values(ascending=False)
    for i, (t, v) in enumerate(cur.items()):
        L.append(f"  {'★' if i < 3 else ' '} {SECTORS[t]}({t})  动量 {v:+.1%}  {'✓' if m.at[d, t] > ma10.at[d, t] else '✗ 跌破 10 月线'}")
    th = [t for t in THEMES if t in m]
    tm = mom(m[th]).loc[d].dropna().sort_values(ascending=False)
    L += ["", "主题 ETF（仅供参考，未回测）："]
    for t, v in tm.items():
        L.append(f"    {THEMES[t]}({t})  动量 {v:+.1%}  {'✓' if m.at[d, t] > m[t].rolling(10).mean().at[d] else '✗'}")
    L.append(f"\n双动量本月信号：持有 **{gem.iloc[-1]}**（SPY 12 月 {r12.at[d, 'SPY']:+.1%}，EFA {r12.at[d, 'EFA']:+.1%}，国债利率 {b12.iloc[-1]:.1%}）")
    L += ["", "怎么读：模型在两个时期都比 SPY 回撤小、夏普不低，才说明它能帮助判断方向。主题 ETF 历史短，只看当前强弱。不构成投资建议。"]
    print("\n".join(L))


if __name__ == "__main__":
    main()
