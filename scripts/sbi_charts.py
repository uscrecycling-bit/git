"""幸运模型详细图（W3Data 页面样式）：每项一张——上面近一年 SPY 价格（背景颜色 = 该指标当天的 7 档评级），
下面是指标本身：柱子以 365 天平均为基线，高于平均绿、低于平均红；标题行写最新日期、最新值、AVG。
输出 reports/sbi/详细/{序号}_{名称}.png。💭 观察，不构成投资建议。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from quant_lab import popular as pp  # noqa: E402
from quant_lab import sbi  # noqa: E402

OUT = ROOT / "reports" / "sbi" / "详细"
BAND = {-3: "#8b0000", -2: "#d9434e", -1: "#f4a3a8", 0: "#ffffff", 1: "#a8d8a0", 2: "#4caf50", 3: "#1b6e20"}


def _csv(path, date_col=None):
    return sbi._csv(path, date_col)


def series_list() -> list[tuple[str, str, pd.Series, pd.Series, str]]:
    """(编号名, 标题, 显示用原值, 评级用值（越高越看多）, 图形)"""
    s = sbi.spy()
    g = sbi.gauges()
    out = []
    fg = _csv("data/fear_greed/history_market.csv")
    if "score" in fg:
        out.append(("05_大盘恐惧贪婪", "大盘恐惧贪婪（自算，高 = 贪婪）", fg["score"], fg["score"], "bar"))
    osc = sbi.breadth_oscillator()
    out.append(("10a_McClellan振荡器", "McClellan 振荡器（个股涨跌家数，19/39）", osc, osc, "bar"))
    out.append(("10b_McClellan累积", "McClellan 累积指数", g["McClellan累积"], g["McClellan累积"], "line"))
    oh = _csv("data/options_hist/SPY.csv")
    if not oh.empty:
        out.append(("11_SPY看涨期权量", "SPY 看涨期权成交量", oh["看涨成交"], oh["看涨成交"], "bar"))
        out.append(("12_SPY_PutCall", "SPY Put/Call 成交比（高 = 恐慌，反向偏多）", oh["PC成交"], oh["PC成交"], "bar"))
        out.append(("12b_SPY期权IV", "SPY 期权隐含波动率 ATM %（高 = 恐慌）", oh["ATM_IV"] * 100, oh["ATM_IV"] * 100, "line"))
    fs = _csv("data/finra_short/SPY.csv")
    short = fs["short"] if "short" in fs else pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    out.append(("13_SPY暗池卖空", "SPY 暗池卖空量（百万股；高于 365 日均 = 牛）", short, short, "short"))
    dix = _csv("data/dix/history.csv")
    if "ratio" in dix:
        out.append(("14_DIX暗池指数", "DIX 暗池指数（标普成分，高 = 暗池在买）", dix["ratio"], dix["ratio"], "bar"))
    dr = _csv("data/macro/dollar_rates.csv")
    if not dr.empty:
        out.append(("15_10年美债", "10 年美债收益率（20 日下降 = 看多）", dr["10年美债"], -dr["10年美债"].diff(20), "line"))
        out.append(("16_美元指数", "美元指数（20 日走弱 = 看多）", dr["美元指数"], -dr["美元指数"].pct_change(20), "line"))
    out.append(("17_OBV能量潮", "SPY 能量潮 OBV 偏离", g["OBV能量潮"], g["OBV能量潮"], "bar"))
    out.append(("18_CMF资金流", "SPY 蔡金资金流 CMF（20 日）", g["CMF资金流"], g["CMF资金流"], "bar"))
    out.append(("19_资管仓位", "CFTC 资管标普期货净多占比", g["资管仓位"], g["资管仓位"], "line"))
    out.append(("20_VIX期限结构", "VIX 期限结构 VIX3M ÷ VIX（高 = 平静）", g["VIX期限结构"], g["VIX期限结构"], "bar"))
    out.append(("21_净流动性", "美联储净流动性 4 周变化", g["净流动性"], g["净流动性"], "bar"))
    return out


def fmt(v: float) -> str:
    a = abs(v)
    if a >= 1e9:
        return f"{v / 1e9:.2f}B"
    if a >= 1e6:
        return f"{v / 1e6:.2f}M"
    if a >= 1e3:
        return f"{v / 1e3:.1f}K"
    return f"{v:.3g}"


def chart(key, title, raw, rate, kind, spy, plt):
    raw = raw.dropna()
    end = spy.index.max()
    start = end - pd.Timedelta(days=365)
    px = spy.loc[start:]
    if px.empty:
        return None
    if raw.empty:
        if kind != "short":
            return None
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]})
        a1.plot(px.index, px["Close"], color="#222", lw=1.2)
        a1.set_title(f"{title}\\n截至 {px.index[-1]:%Y-%m-%d} · 暗池卖空量历史不足 250 个交易日：数据不足", loc="left", fontsize=11)
        a1.grid(alpha=0.25)
        a2.text(0.5, 0.5, "数据不足：需至少 250 个交易日历史", ha="center", va="center", transform=a2.transAxes)
        a2.set_ylabel("百万股")
        a2.set_title("FINRA 场外卖空量", loc="left", fontsize=10)
        a2.grid(alpha=0.25)
        fig.text(0.99, 0.01, "牛熊口径：高于滚动 365 日均值为牛；低于均值为熊。观察，不构成投资建议", ha="right", fontsize=8, color="#777")
        fig.tight_layout(rect=(0, 0.02, 1, 1))
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / f"{key}.png"
        fig.savefig(path, dpi=85)
        plt.close(fig)
        return path
    r = raw.loc[start:]
    if kind == "short":
        avg_series, regime = pp.darkpool_short_average(raw)
        score = regime.map({"Bullish": 3.0, "Bearish": -3.0, "Neutral": 0.0})
    else:
        score = sbi.to_score(sbi.rolling_pct(rate.dropna()))
        avg_series = None
    if r.empty:
        return None
    sc = score.reindex(px.index, method="ffill")
    if kind == "short":
        latest = raw.index[-1]
        n = int(raw.loc[latest - pd.Timedelta(days=365):latest].count())
        state = regime.iloc[-1]
        mean = avg_series.iloc[-1]
        state_text = "数据不足" if state == "数据不足" else {"Bullish": "牛", "Bearish": "熊", "Neutral": "中性"}[state]
        mean_text = fmt(mean) if pd.notna(mean) else "数据不足"
    else:
        avg = float(raw[raw.index >= raw.index.max() - pd.Timedelta(days=365)].mean())
        state_text = sbi.label(sc.dropna().iloc[-1]) if sc.notna().any() else "数据不足"
        mean_text = fmt(avg)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]})
    # 上：价格 + 评级色带；暗池卖空图直接按 W3Data 365 日均规则显示牛/熊。
    for d, v in sc.dropna().items():
        if int(v) != 0:
            a1.axvspan(d - pd.Timedelta(hours=12), d + pd.Timedelta(hours=12), color=BAND[int(v)], alpha=0.35, lw=0)
    a1.plot(px.index, px["Close"], color="#222", lw=1.2)
    if kind == "short":
        state_label = f"{state_text}（{n}/250 日）" if state_text == "数据不足" else state_text
        a1.set_title(f"{title}\\nFINRA 截至 {latest:%Y-%m-%d} · {raw.iloc[-1]/1e6:.2f} 百万股 · 判断：{state_label}", loc="left", fontsize=11)
    else:
        last_sc = sc.dropna().iloc[-1] if sc.notna().any() else np.nan
        a1.set_title(f"{title}\\n{px.index[-1]:%Y-%m-%d}  SPY {px['Close'].iloc[-1]:.2f}    今日评级：{sbi.label(last_sc)}", loc="left", fontsize=11)
    a1.grid(alpha=0.25)
    # 下：指标；暗池卖空量使用 365 日滚动均值，数据不足时仍明确显示不足。
    if kind == "short":
        avg_r = avg_series.reindex(r.index)
        state_r = regime.reindex(r.index)
        colors = ["#3f9a3f" if s == "Bullish" else "#d9434e" if s == "Bearish" else "#999999" for s in state_r]
        a2.bar(r.index, r.values / 1e6, width=1.0, color=colors)
        a2.plot(r.index, avg_r.values / 1e6, color="#222", lw=1.0, ls="--", label="365 日均")
        a2.set_ylabel("百万股")
        a2.legend(fontsize=8, loc="upper left")
        a2.set_title(f"{latest:%Y-%m-%d}  {raw.iloc[-1]/1e6:.2f} 百万股    365 日均={mean_text}", loc="left", fontsize=10, color="#333")
    else:
        if kind == "bar":
            a2.bar(r.index, r.values - avg, bottom=avg, width=1.0, color=["#3f9a3f" if x >= avg else "#d9434e" for x in r.values])
        else:
            a2.plot(r.index, r.values, color="#2b55d6", lw=1.2)
            a2.plot(r.index, r.where(r >= avg).values, color="#d9434e", lw=1.4)
        a2.axhline(avg, color="#888", lw=0.9, ls="--")
        a2.set_title(f"{r.index[-1]:%Y-%m-%d}  {fmt(r.iloc[-1])}    AVG={mean_text}（365 天）", loc="left", fontsize=10, color="#333")
    a2.grid(alpha=0.25)
    note = "牛熊规则：高于 365 日均值为牛、低于为熊；历史不足 250 日显示数据不足 · 观察，不构成投资建议" if kind == "short" else "幸运模型 · 背景色 = 7 档评级（红 = 看空，绿 = 看多）· 观察，不构成投资建议"
    fig.text(0.99, 0.01, note, ha="right", fontsize=8, color="#777")
    fig.autofmt_xdate()
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{key}.png"
    fig.savefig(path, dpi=85)
    plt.close(fig)
    return path


def main() -> int:
    from full_report import _plt

    plt = _plt()
    spy = sbi.spy()
    made = [p for item in series_list() if (p := chart(*item, spy, plt))]
    print(f"幸运模型详细图 {len(made)} 张 → {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
