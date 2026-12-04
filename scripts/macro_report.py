"""方向层 + 环境层的免费官方数据日报 → shared/宏观环境.md；暗池每周汇总 → data/darkpool/{代码}.csv。

FRED 流动性 / 信用 / 利率 · CBOE 波动率家族 · FINRA 暗池（七大科技股 + SPY/QQQ）。
所有判断都是"观察"级别，尚未回测验证。不构成投资建议。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import free_data as fd  # noqa: E402

MAG7 = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "SPY", "QQQ"]


def chg(s: pd.Series, n: int) -> float:
    s = s.dropna()
    return float(s.iloc[-1] - s.iloc[-1 - n]) if len(s) > n else np.nan


def section_liquidity(L):
    try:
        d = fd.liquidity()
    except Exception as e:  # noqa: BLE001
        L += [f"FRED 流动性取数失败：{e}", ""]
        return
    n = d["净流动性"]
    c4, c13 = chg(n, 4), chg(n, 13)
    trend = "扩张（钱在流入市场，偏利多）" if c13 > 0 else "收缩（钱在流出市场，偏利空）"
    L += ["## 一、流动性（方向层：钱在流入还是流出）", "",
          f"- 净流动性 = 美联储总资产 − 逆回购 − 财政部账户 = **{n.iloc[-1]:,.0f} 十亿美元**（{n.index[-1]:%m-%d}）",
          f"- 近 4 周 {c4:+,.0f}，近 13 周 {c13:+,.0f} → **{trend}**",
          f"- 美联储总资产 {d['美联储总资产'].iloc[-1]:,.0f}（13 周 {chg(d['美联储总资产'], 13):+,.0f}）；"
          f"逆回购 {d['逆回购'].iloc[-1]:,.0f}；财政部账户 {d['财政部账户'].iloc[-1]:,.0f}（13 周 {chg(d['财政部账户'], 13):+,.0f}）", ""]


def section_credit(L):
    try:
        d = fd.credit_rates()
    except Exception as e:  # noqa: BLE001
        L += [f"FRED 信用/利率取数失败：{e}", ""]
        return
    hy = d["高收益债利差"].dropna()
    pct = (hy.rank(pct=True).iloc[-1]) * 100
    L += ["## 二、信用与利率", "",
          f"- 高收益债利差 **{hy.iloc[-1]:.2f}%**（20 天 {chg(hy, 20):+.2f}，2015 年来分位 {pct:.0f}%）"
          f"→ {'信用紧张，风险偏好低' if chg(hy, 20) > 0.3 else '信用平稳' if abs(chg(hy, 20)) <= 0.3 else '信用改善，风险偏好回升'}",
          f"- 10 年期 {d['10年期'].dropna().iloc[-1]:.2f}%，2 年期 {d['2年期'].dropna().iloc[-1]:.2f}%，"
          f"10年−2年 {d['10年-2年'].dropna().iloc[-1]:+.2f}%（{'倒挂' if d['10年-2年'].dropna().iloc[-1] < 0 else '正常'}）", ""]


def section_vol(L):
    v = fd.vol_family()
    if v.empty:
        L += ["CBOE 数据取不到。", ""]
        return
    x = v.ffill().iloc[-1]
    L += ["## 三、波动率家族（环境层，CBOE 官方）", "", f"数据日 {v.dropna(how='all').index[-1]:%Y-%m-%d}", ""]
    if {"VIX9D", "VIX"} <= set(v):
        r = x["VIX9D"] / x["VIX"]
        L.append(f"- VIX9D / VIX = **{r:.2f}**（>1 = 短期恐慌高于一个月，眼前有事件或在恐慌中）")
    if {"VIX", "VIX3M"} <= set(v):
        r = x["VIX"] / x["VIX3M"]
        L.append(f"- VIX / VIX3M = **{r:.2f}**（>1 倒挂 = 恐慌；倒挂刚结束 = 恐慌退潮，我们唯一验证过的信号）")
    if "VIX" in v:
        pv = v["VIX"].dropna()
        L.append(f"- VIX {x['VIX']:.1f}（1 年分位 {(pv.tail(252).rank(pct=True).iloc[-1]) * 100:.0f}%）")
    if "VVIX" in v:
        L.append(f"- VVIX {x['VVIX']:.0f}（VIX 自身的波动；>110 说明市场在抢购波动保护）")
    if "SKEW" in v:
        sk = v["SKEW"].dropna()
        L.append(f"- SKEW {x['SKEW']:.0f}（1 年分位 {(sk.tail(252).rank(pct=True).iloc[-1]) * 100:.0f}%；高 = 机构在买深度虚值看跌，防黑天鹅）")
    L.append("")
    p = ROOT / "data" / "macro"
    p.mkdir(parents=True, exist_ok=True)
    v.tail(800).round(3).to_csv(p / "vol_family.csv")  # 指数收盘价是公开数据，留档供日后检验


def section_darkpool(L):
    L += ["## 四、暗池（FINRA ATS 官方每周数据，延迟 2–4 周）", "",
          "| 代码 | 最新一周 | 暗池股数(百万) | 相比前 8 周均值 | 平均每笔股数 |", "|---|---|---:|---:|---:|"]
    p = ROOT / "data" / "darkpool"
    p.mkdir(parents=True, exist_ok=True)
    for t in MAG7:
        try:
            d = fd.finra_ats_weekly(t)
        except Exception as e:  # noqa: BLE001
            L.append(f"| {t} | 取数失败：{str(e)[:80]} | | | |")
            continue
        if d.empty:
            L.append(f"| {t} | 无数据 | | | |")
            continue
        d.round(1).to_csv(p / f"{t}.csv")
        last, base = d["暗池股数"].iloc[-1], d["暗池股数"].iloc[-9:-1].mean()
        L.append(f"| {t} | {d.index[-1]:%m-%d} | {last / 1e6:,.1f} | {last / base - 1:+.0%} | {d['平均每笔股数'].iloc[-1]:,.0f} |")
        time.sleep(1.5)
    L += ["", "暗池股数明显高于平时 = 机构在场外大量换手（方向要结合价格看）；平均每笔股数上升 = 大单比例升高。", ""]


def section_surveys(L):
    L += ["## 五、情绪调查", "",
          "- NAAIM 经理人仓位：官网现在只免费提供延迟 3 个月的数据，实时数据要付费会员，暂不接入。",
          "- AAII 散户情绪：官网数据文件需要会员登录（403），每周四我会通过网页搜索更新到开盘简报。", ""]


def section_direction(L):
    """方向层两个模型的今日状态：德鲁肯米勒式 流动性×趋势（已验证）＋ 行业轮动（趋势过滤版，降回撤）。"""
    from quant_lab import pro_model as pm
    from quant_lab.data import load_fred

    sec = {"XLK": "科技", "XLF": "金融", "XLV": "医疗", "XLY": "可选消费", "XLP": "必需消费", "XLE": "能源",
           "XLI": "工业", "XLB": "材料", "XLU": "公用事业", "XLRE": "房地产", "XLC": "通信"}
    L += ["## 六、方向层模型（今日状态）", ""]
    try:
        px = pm.download_prices(list(sec) + ["SPY"], (pd.Timestamp.today() - pd.Timedelta(days=500)).strftime("%Y-%m-%d"))["Close"]
        from quant_lab import allocation as al

        st = al.stance(px["SPY"].dropna(), fd.liquidity("2024-01-01")["净流动性"],
                       load_fred("VIXCLS", "2024-01-01").dropna(), load_fred("VXVCLS", "2024-01-01").dropna())
        try:
            from quant_lab import signals as sg
            sg.write("总仓位", [{"代码": "SPY", "方向": {"进攻": "多", "中性": "中性", "防守": "空"}[st["档位"]],
                               "强度": int(st["股票仓位上限"] * 100), "止损": "", "状态": "观察"}], pd.Timestamp.today())
        except Exception as e:  # noqa: BLE001
            print(f"写信号失败：{e}")
        try:
            al.log_today(ROOT / "data" / "allocation_log.csv")  # 纸面跟踪
        except Exception as e:  # noqa: BLE001
            print(f"纸面跟踪记录失败：{e}")
        L += [al.line(st), "",
              "（纸面跟踪中：流动性 × 趋势定档位；恐慌退潮只提示、VIX 倒挂列为风控候选，都不改仓位。2015 年起扣成本后没有明确跑赢固定 75% SPY，不用于实盘。）", ""]
        m = px[list(sec)].resample("ME").last()
        mom = ((m / m.shift(3) - 1) + (m / m.shift(6) - 1) + (m / m.shift(12) - 1)) / 3
        cur = mom.iloc[-1].dropna().sort_values(ascending=False)
        ma10 = m.rolling(10).mean().iloc[-1]
        L.append("**行业轮动**（最强 3 个＋跌破 10 月线的不持有；回测主要价值是降低回撤）：")
        for i, (t, v) in enumerate(cur.items()):
            ok = m[t].iloc[-1] > ma10[t]
            L.append(f"- {'★' if i < 3 and ok else '  '} {sec[t]}({t}) 动量 {v:+.1%} {'✓' if ok else '✗ 跌破 10 月线'}")
    except Exception as e:  # noqa: BLE001
        L.append(f"方向层计算失败：{str(e)[:120]}")
    L.append("")


def main():
    L = [f"# 宏观环境与资金方向 · {pd.Timestamp.today():%Y-%m-%d}", "",
         "> 免费官方数据：FRED（美联储）、CBOE、FINRA；聪明钱见 shared/聪明钱.md。都是观察指标，尚未回测验证。不构成投资建议。", ""]
    section_liquidity(L)
    section_credit(L)
    section_vol(L)
    section_darkpool(L)
    section_surveys(L)
    section_direction(L)
    text = "\n".join(L) + "\n"
    (ROOT / "shared" / "宏观环境.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
