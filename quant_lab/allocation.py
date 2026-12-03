"""总仓位判断（纸面跟踪中，未升级实盘）：给出"进攻 / 中性 / 防守"和股票仓位上限。

状态说明（2026-12-03 独立复测后修订）：
  - 100/60/20 三档是未单独回测的参数；扣成本、次日开盘执行后，2015 年起没有明确跑赢"固定 75% SPY"这个同等风险基准。
  - 恐慌退潮不再加仓，只作观察提示；VIX 倒挂减仓列为风控候选（减回撤但牺牲收益、多交易），不改仓位。
  - 规则先锁定做纸面跟踪（data/allocation_log.csv），不直接用于实盘。

  ① 流动性 × 趋势（德鲁肯米勒式，已验证）：净流动性 13 周扩张（晚一周用）且 SPY 在 200 日线上方
  ② VIX 倒挂结束 = 恐慌退潮（已验证，样本少）：近 10 天 VIX/VIX3M 最高 > 1.05、现在 < 0.95
  ③ VIX 期限倒挂中（> 1）：恐慌还在，上限降一档
规则（简单、可解释）：
  ①两项都满足 → 进攻，股票仓位上限 100%；只满足一项 → 中性 60%；都不满足 → 防守 20%
  ②触发 → 上限 +20%（不超过 100%）；③倒挂中 → 上限 −20%
这是仓位纪律，不是买卖建议。不构成投资建议。
"""
from __future__ import annotations

import pandas as pd


def stance(spy: pd.Series, net_liq: pd.Series, vix: pd.Series, vix3m: pd.Series) -> dict:
    spy = spy.dropna()
    ma200 = spy.rolling(200, min_periods=150).mean()
    trend = bool(spy.iloc[-1] > ma200.iloc[-1])
    d13 = net_liq.dropna().diff(13)
    liq = bool(d13.iloc[-2] > 0) if len(d13.dropna()) >= 2 else False
    r = (vix / vix3m.reindex(vix.index).ffill()).dropna()
    inverted = bool(r.iloc[-1] > 1) if len(r) else False
    receding = bool(len(r) >= 10 and r.iloc[-1] < 0.95 and r.iloc[-10:].max() > 1.05)
    n = int(trend) + int(liq)
    cap = {2: 1.0, 1: 0.6, 0: 0.2}[n]
    why = [f"流动性{'扩张' if liq else '收缩'}（净流动性 13 周 {d13.iloc[-2]:+,.0f} 十亿美元）",
           f"SPY {'在' if trend else '跌破'} 200 日线（{spy.iloc[-1]:.2f} vs {ma200.iloc[-1]:.2f}）"]
    if receding:
        why.append(f"观察：恐慌退潮（近 10 天 VIX/VIX3M 最高 {r.iloc[-10:].max():.2f}，现在 {r.iloc[-1]:.2f}），不加仓")
    if inverted:
        why.append(f"风控候选：VIX 期限倒挂中（{r.iloc[-1]:.2f}），历史上减仓能降回撤但牺牲收益，暂不自动减")
    level = "进攻" if cap >= 0.9 else "中性" if cap >= 0.5 else "防守"
    return {"档位": level, "股票仓位上限": cap, "趋势": trend, "流动性": liq, "恐慌退潮": receding, "倒挂中": inverted, "理由": why}


def load_inputs(days: int = 500):
    """从 FRED（净流动性、VIX、VIX3M）和 Alpaca/雅虎（SPY）取数。"""
    from quant_lab import free_data as fd
    from quant_lab import pro_model as pm
    from quant_lab.data import load_fred

    st = (pd.Timestamp.today() - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    spy = pm.download_prices(["SPY"], st)["Close"]["SPY"]
    nl = fd.liquidity((pd.Timestamp.today() - pd.Timedelta(days=days)).strftime("%Y-%m-%d"))["净流动性"]
    return spy, nl, load_fred("VIXCLS", st).dropna(), load_fred("VXVCLS", st).dropna()


def today() -> dict:
    return stance(*load_inputs())


def line(s: dict) -> str:
    return (f"**总仓位（纸面跟踪，未升级实盘）：{s['档位']}（上限 {s['股票仓位上限']:.0%}）** — " + "；".join(s["理由"])
            + "。注意：扣成本后 2015 年起没有明确跑赢固定 75% SPY。")


def log_today(path) -> dict:
    """纸面跟踪：每天记一行（日期、档位、上限、SPY 收盘），日后和固定 75% 基准对比真实结果。"""
    import os

    spy, nl, vix, v3 = load_inputs()
    s = stance(spy, nl, vix, v3)
    row = pd.DataFrame([{"日期": spy.index[-1].strftime("%Y-%m-%d"), "档位": s["档位"], "上限": s["股票仓位上限"],
                         "趋势": s["趋势"], "流动性": s["流动性"], "恐慌退潮": s["恐慌退潮"], "倒挂中": s["倒挂中"],
                         "SPY收盘": round(float(spy.iloc[-1]), 2)}])
    if os.path.exists(path):
        old = pd.read_csv(path)
        row = pd.concat([old[old["日期"] != row["日期"].iloc[0]], row], ignore_index=True)
    row.to_csv(path, index=False)
    return s
