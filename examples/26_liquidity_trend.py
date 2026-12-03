"""德鲁肯米勒式大盘择时：流动性（美联储净流动性方向）＋ 趋势（SPY vs 200 日线）。

净流动性 = 美联储总资产 − 逆回购 − 财政部账户（FRED，周频，周三数据次日公布 → 信号延后一周用，避免偷看）。
流动性扩张 = 净流动性 13 周变化 > 0。
策略比较（每周五收盘调仓，空仓时拿 3 个月国债利率）：
  买入持有 / 只看 200 日线 / 只看流动性 / 两者都满足才持有 / 两者任一满足就持有
并按"流动性 × 趋势"四种组合统计之后 4 周、13 周 SPY 收益。发现期 2003–2014，验证期 2015 起。不构成投资建议。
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

SPLIT = pd.Timestamp("2015-01-01")


def net_liquidity() -> pd.Series:
    def b(s):
        s = s.dropna()
        return s / 1000 if s.median() > 1e5 else s
    walcl = b(load_fred("WALCL", "2002-01-01"))
    tga = b(load_fred("WTREGEN", "2002-01-01"))
    rrp = b(load_fred("RRPONTSYD", "2002-01-01"))
    idx = walcl.index
    rrp = rrp.resample("W-WED").mean().reindex(idx).fillna(0)
    return (walcl - tga.reindex(idx).ffill() - rrp).dropna()


def stats(r: pd.Series) -> dict:
    r = r.dropna()
    if len(r) < 20:
        return {}
    eq = (1 + r).cumprod()
    yrs = len(r) / 52
    return {"年化": eq.iloc[-1] ** (1 / yrs) - 1, "波动": r.std() * np.sqrt(52),
            "夏普": r.mean() / r.std() * np.sqrt(52) if r.std() > 0 else np.nan,
            "最大回撤": (eq / eq.cummax() - 1).min(), "持仓时间": np.nan}


def main():
    spy_d = pm.download_prices(["SPY"], "2002-01-01")["Close"]["SPY"].dropna()
    ma200 = spy_d.rolling(200, min_periods=150).mean()
    spy = spy_d.resample("W-FRI").last()
    trend = (spy_d > ma200).resample("W-FRI").last()
    nl = net_liquidity()
    liq = (nl.diff(13) > 0).resample("W-FRI").last().ffill().shift(1)  # 公布延迟 → 晚一周用
    bill = (load_fred("DTB3", "2002-01-01") / 100).resample("W-FRI").last().ffill() / 52
    df = pd.concat({"spy": spy, "trend": trend, "liq": liq, "bill": bill}, axis=1).dropna()
    df = df.loc["2003-06-01":]
    ret = df["spy"].pct_change().shift(-1)  # 本周五的信号 → 下一周收益
    rules = {"买入持有": pd.Series(True, index=df.index), "只看 200 日线": df["trend"].astype(bool),
             "只看流动性": df["liq"].astype(bool), "两者都满足": df["trend"].astype(bool) & df["liq"].astype(bool),
             "任一满足": df["trend"].astype(bool) | df["liq"].astype(bool)}
    L = ["===== 德鲁肯米勒式择时：流动性 × 趋势（SPY，周频，2003 年起）=====",
         f"最新：净流动性 {nl.iloc[-1]:,.0f} 十亿美元，13 周变化 {nl.diff(13).iloc[-1]:+,.0f} → {'扩张' if nl.diff(13).iloc[-1] > 0 else '收缩'}；"
         f"SPY {'在' if spy_d.iloc[-1] > ma200.iloc[-1] else '不在'} 200 日线上方", ""]
    for name, a, b in (("发现期 2003–2014", None, SPLIT), ("验证期 2015 起", SPLIT, None), ("全期", None, None)):
        L.append(f"【{name}】  策略            年化     波动    夏普   最大回撤   持仓时间")
        for rn, pos in rules.items():
            r = np.where(pos, ret, df["bill"])
            r = pd.Series(r, index=df.index).loc[a:b]
            s = stats(r)
            if s:
                L.append(f"  {rn:<14} {s['年化']:+7.1%}  {s['波动']:6.1%}  {s['夏普']:5.2f}  {s['最大回撤']:+7.1%}   {pos.loc[a:b].mean():.0%}")
        L.append("")
    L.append("四种组合下之后的 SPY 收益（全期，每 4 周取一个样本减少重叠）")
    f4, f13 = df["spy"].shift(-4) / df["spy"] - 1, df["spy"].shift(-13) / df["spy"] - 1
    for t in (True, False):
        for q in (True, False):
            m = (df["trend"].astype(bool) == t) & (df["liq"].astype(bool) == q)
            ii = df.index[m][::4]
            if len(ii) < 5:
                continue
            L.append(f"  趋势{'上' if t else '下'}·流动性{'扩张' if q else '收缩'}  样本 {len(ii):3d}  "
                     f"4 周 {f4.loc[ii].mean():+.2%}（胜率 {(f4.loc[ii] > 0).mean():.0%}）  13 周 {f13.loc[ii].mean():+.2%}（胜率 {(f13.loc[ii] > 0).mean():.0%}）")
    L += ["", "怎么读：如果「两者都满足」在两个时期都比「只看 200 日线」回撤更小或夏普更高，流动性就有增量价值。",
          "空仓期拿 3 个月国债利率；没扣交易成本（每年调仓次数少，影响小）。不构成投资建议。"]
    print("\n".join(L))


if __name__ == "__main__":
    main()
