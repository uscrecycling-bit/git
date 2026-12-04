"""#62 用特斯拉多年数据验证 W3Data 式指标（用户要求：“拿特斯拉多年数据去回测”）。

指标（都只用当天收盘及以前的数据，信号日之后的下一个开盘入场）：
  1 个股恐慌贪婪（quant_lab/popular.fear_greed 的逐日版本）：≤10 极度恐惧 / ≥90 极度贪婪
  2 暗池代理（FINRA 场外卖空占比，W3Data 口径）：相对过去 365 天均值的 z ≥ +1.5 偏多 / ≤ −1.5 偏空
     FINRA 文件当天晚上公布 → 下一个交易日开盘才用
  3 大盘多信号共振（quant_lab/resonance）：看多 ≥4 且风险 ≤1 / 风险 ≥3
检验：TSLA 之后 5 / 20 / 60 个交易日收益（开盘到开盘，双边各 0.10%）对比同期全部交易日；
      发现期 2021 年以前、验证期 2021 起（按入场日与退出日切分）；Newey-West t；另报不重叠事件数。
注意：单只股票、波动极大，结论只能算个案佐证，不能代替全市场检验。不构成投资建议。
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import backtest_utils as bu  # noqa: E402
from quant_lab import pro_model as pm  # noqa: E402

SPLIT = pd.Timestamp("2021-01-01")
FEE = 0.001
TK = os.getenv("W3_TICKER", "TSLA")


def fg_series(d: pd.DataFrame) -> pd.Series:
    """popular.fear_greed 的逐日版本：五项各自在过去 252 天里的分位（只用当天及以前），平均 ×100。"""
    c, v = d["Close"], d["Volume"]
    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    comps = [rsi, c / c.rolling(252).max(), c / c.rolling(125).mean(), c.pct_change(20),
             (v.where(delta > 0, 0)).rolling(20).sum() / v.rolling(20).sum()]
    pct = [s.rolling(252, min_periods=51).apply(lambda w: (w[:-1] < w[-1]).mean(), raw=True) for s in comps]
    return pd.concat(pct, axis=1).mean(axis=1, skipna=False) * 100


def finra_ratio(sym: str, start: str) -> pd.Series:
    from quant_lab.popular import finra_day

    days = [d for d in pd.bdate_range(start, pd.Timestamp.today()) if d.weekday() < 5]

    def one(d):
        x = finra_day(d)
        if x is None:
            return None
        r = x[x["Symbol"] == sym]
        return (d, float(r["ShortVolume"].iloc[0] / r["TotalVolume"].iloc[0])) if len(r) and r["TotalVolume"].iloc[0] > 0 else None

    with ThreadPoolExecutor(8) as ex:
        got = [g for g in ex.map(one, days) if g]
    return pd.Series(dict(got)).sort_index()


def evaluate(name, sig: pd.Series, o: pd.Series, L: list):
    days = o.index
    L.append(f"【{name}】")
    for H in (5, 20, 60):
        entry, exit_ = o.shift(-1), o.shift(-(H + 1))
        ret = (exit_ / entry * (1 - FEE) / (1 + FEE) - 1)
        ent_d, ex_d = days.to_series().shift(-1), days.to_series().shift(-(H + 1))
        s = sig.reindex(days).fillna(False).astype(bool)
        parts = []
        for lab, per in (("发现", ex_d < SPLIT), ("验证", ent_d >= SPLIT)):
            base = ret[per & ret.notna()]
            hit = ret[per & s & ret.notna()]
            idx = np.flatnonzero((per & s).values)
            n_ind, last = 0, -10**9
            for i in idx:
                if i - last >= H:
                    n_ind, last = n_ind + 1, i
            if len(hit) < 3:
                parts.append(f"{lab} 事件 {len(hit)} 天（太少）")
                continue
            ex = (ret - base.mean()).where(per & s & ret.notna(), 0.0)[per & ret.notna()]
            t = bu.newey_west_t(ex.values * len(ex) / max(len(hit), 1), H) if len(hit) > 5 else np.nan
            parts.append(f"{lab} {len(hit)} 天（不重叠 {n_ind} 次）均值 {hit.mean():+.1%} vs 全部 {base.mean():+.1%}，"
                         f"胜率 {(hit > 0).mean():.0%} vs {(base > 0).mean():.0%}，t={t:+.2f}")
        L.append(f"  {H} 日：" + "；".join(parts))
    L.append("")


def main():
    px = pm.download_prices([TK, "SPY"], "2011-01-01")
    o, c, v = px["Open"][TK].dropna(), px["Close"][TK].dropna(), px["Volume"][TK].dropna()
    hi = px["High"][TK] if "High" in px else c
    d = pd.DataFrame({"Close": c, "Volume": v}).dropna()
    L = [f"# #62 {TK} 多年数据验证 W3Data 式指标（{o.index.min():%Y-%m-%d} 至 {o.index.max():%Y-%m-%d}）", "",
         "发现期：退出日 < 2021-01-01；验证期：入场日 ≥ 2021-01-01。信号日收盘后计算，下一开盘入场，双边各 0.10%。", ""]

    fg = fg_series(d)
    L.append(f"当前恐慌贪婪 {fg.iloc[-1]:.0f}；历史上 ≤10 的天数 {(fg <= 10).sum()}，≥90 的天数 {(fg >= 90).sum()}")
    evaluate("个股恐慌贪婪 ≤10（极度恐惧，逆向买）", fg <= 10, o, L)
    evaluate("个股恐慌贪婪 ≤20（恐惧）", fg <= 20, o, L)
    evaluate("个股恐慌贪婪 ≥90（极度贪婪，逆向卖）", fg >= 90, o, L)

    try:
        r = finra_ratio(TK, os.getenv("FINRA_START", "2018-08-01"))
        m, s = r.rolling(250, min_periods=120).mean(), r.rolling(250, min_periods=120).std()
        z = ((r - m) / s).shift(1)  # 当晚公布 → 下一交易日才可用；这里信号挂在“可用日”上，evaluate 再从下一开盘入场（保守多等一天）
        z = z.reindex(o.index)
        L.append(f"FINRA 场外卖空占比：{len(r)} 天，{r.index.min():%Y-%m-%d} 起；当前 z {z.dropna().iloc[-1]:+.2f}")
        evaluate("暗池偏多（卖空占比 z ≥ +1.5，W3Data 口径）", z >= 1.5, o, L)
        evaluate("暗池偏空（卖空占比 z ≤ −1.5）", z <= -1.5, o, L)
    except Exception as e:  # noqa: BLE001
        L.append(f"FINRA 数据失败：{e}")

    try:
        from quant_lab import free_data as fd
        from quant_lab import resonance
        from quant_lab.data import load_fred

        ms = "2009-01-01"
        rs = resonance.signals(px["Close"]["SPY"].dropna(), load_fred("VIXCLS", ms), load_fred("VXVCLS", ms),
                               fd.cot_tff("ES", "2006-01-01"), fd.liquidity(ms)["净流动性"], fd.credit_rates(ms)["高收益债利差"])
        evaluate("大盘共振偏多（看多 ≥4 且风险 ≤1）→ TSLA", (rs["看多共振"] >= 4) & (rs["风险共振"] <= 1), o, L)
        evaluate("大盘风险共振（风险 ≥3）→ TSLA", rs["风险共振"] >= 3, o, L)
    except Exception as e:  # noqa: BLE001
        L.append(f"共振计算失败：{e}")

    L += ["怎么读：有效 = 发现期和验证期方向一致、验证期 t ≥ 2，且不重叠事件够多（≥10 次）。",
          "单只股票的结论只算佐证；W3Data 指标是否有效以全市场检验（#59、#60、广度、共振）为准。不构成投资建议。"]
    txt = "\n".join(L)
    print(txt)


if __name__ == "__main__":
    main()
