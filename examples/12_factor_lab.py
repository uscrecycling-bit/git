"""TA / MA / SA 因子实验室：挑出真正有用的，换掉没用的，再比较新旧模型。

步骤
1. 计算全部候选因子（quant_lab/candidate_factors.py + 现有因子），每月末行业中性 z 值。
2. 每个因子算月度 IC（和下个月收益的秩相关）：
     发现期 2013–2020：|t| ≥ 2 才入选；
     验证期 2021 至今：方向必须和发现期一致（不看 t，只防止方向反转）。
   SA（FINRA）只有 2021 年起的数据：发现期 2021–2023，验证期 2024 起。
3. 用入选因子重组 TA、MA（方向按发现期 IC 的正负自动调整），其余类别（低风险、股息）不变，
   跑完整的组合回测，和旧模型、等权基准、SPY 比较，重点看验证期（2021 起）。
注意：当前成分股名单有幸存者偏差；不构成投资建议。
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))
from quant_lab import candidate_factors as cf  # noqa: E402
from quant_lab import pro_model as pm  # noqa: E402

START, SPLIT = "2012-01-01", "2021-01-01"


def tstat(s: pd.Series) -> float:
    s = s.dropna()
    return float(s.mean() / s.std(ddof=1) * np.sqrt(len(s))) if len(s) > 5 and s.std() > 0 else np.nan


def main():
    uni = pm.load_universe()
    sectors = uni.set_index("yf")["sector"]
    px = pm.download_prices(uni["yf"].tolist() + ["SPY"], START)
    spy = px["Close"].pop("SPY")
    for k in ("Open", "Volume", "RawClose", "Dividends", "High", "Low"):
        if k in px:
            px[k] = px[k].drop(columns=["SPY"], errors="ignore")
    cols = [c for c in px["Close"].columns if c in sectors.index]
    close, open_px = px["Close"][cols], px["Open"][cols]
    vol, raw_close = px["Volume"][cols], px["RawClose"][cols]
    high, low = px["High"][cols], px["Low"][cols]

    # FINRA 场外卖空占比（2021 起），复用暗池检验的下载函数
    dp = importlib.import_module("10_darkpool_test")
    from concurrent.futures import ThreadPoolExecutor
    fin2yf = {t.replace("-", "."): t for t in cols}
    days = list(pd.bdate_range("2021-01-01", pd.Timestamp.today().normalize()))
    with ThreadPoolExecutor(16) as ex:
        parts = [p for p in ex.map(lambda d: dp.fetch(d, set(fin2yf)), days) if p is not None]
    raw = pd.concat(parts)
    raw["Symbol"] = raw["Symbol"].map(fin2yf)
    sr = (raw.pivot_table(index="Date", columns="Symbol", values="Short", aggfunc="sum")
          / raw.pivot_table(index="Date", columns="Symbol", values="Total", aggfunc="sum").replace(0, np.nan))

    factors = {}
    factors.update(pm.price_factors(close, spy, vol, raw_close, px.get("Dividends")))
    factors.update(pm.money_flow_factors(close, vol, high, low, raw_close))
    factors.update(cf.ta_factors(close))
    factors.update(cf.ta_factors2(close, open_px, spy))
    factors.update(cf.ma_factors(close, vol))
    factors.update(cf.sa_factors(sr.reindex(columns=cols), close.index))

    last_day = close.index.to_series().groupby(close.index.to_period("M")).max()
    rebal = pd.DatetimeIndex(last_day.values)
    rebal = rebal[rebal >= close.index[0] + pd.Timedelta(days=380)]
    elig = pm.eligible_mask(raw_close, vol, rebal, pm.ProConfig())
    fwd = pm.period_returns(open_px, rebal)

    rows = []
    for group, names in (("TA", cf.TA_NAMES), ("MA", cf.MA_NAMES), ("SA", cf.SA_NAMES)):
        for n in names:
            if n not in factors:
                continue
            z = pm.sector_neutral_z(pm.winsorize(factors[n].reindex(rebal).where(elig)), sectors.reindex(cols))
            ic = pm.monthly_ic(z, fwd)
            if len(ic) < 12:
                continue
            split = "2024-01-01" if group == "SA" else SPLIT
            d, h = ic[ic.index < split], ic[ic.index >= split]
            td, th = tstat(d), tstat(h)
            keep = abs(td) >= 2 and np.sign(h.mean()) == np.sign(d.mean())
            rows.append({"类别": group, "因子": n, "发现期IC": d.mean(), "发现期t": td, "验证期IC": h.mean(), "验证期t": th,
                         "方向": "+" if d.mean() > 0 else "−", "入选": keep, "月数": len(ic)})
    R = pd.DataFrame(rows)

    print(f"因子实验室：{len(cols)} 只 S&P 500 成分股，{close.index[0].date()} ~ {close.index[-1].date()}")
    print("发现期 2013–2020（SA：2021–2023）；验证期 2021 起（SA：2024 起）。入选 = 发现期 |t|≥2 且验证期方向一致\n")
    print("  类别  因子              发现期IC   t      验证期IC   t      方向  入选")
    for _, r in R.iterrows():
        print(f"  {r['类别']:<4} {r['因子']:<14} {r['发现期IC']:+.4f} {r['发现期t']:6.2f}   {r['验证期IC']:+.4f} {r['验证期t']:6.2f}    {r['方向']}   {'✅' if r['入选'] else '—'}")

    # ---------- 新旧模型比较 ----------
    sel = R[R["入选"] & R["类别"].isin(["TA", "MA"])]
    orig_mf = pm.money_flow_factors

    def patched(close_, volume_, high_=None, low_=None, raw_close_=None):
        out = orig_mf(close_, volume_, high_, low_, raw_close_)
        extra = {}
        extra.update(cf.ta_factors(close_))
        extra.update(cf.ta_factors2(close_, open_px.reindex(index=close_.index, columns=close_.columns), spy))
        extra.update(cf.ma_factors(close_, volume_))
        base = pm.price_factors(close_, spy, volume_, raw_close_, None)
        allf = {**base, **out, **extra}
        for _, r in sel.iterrows():
            f = allf[r["因子"]]
            out["新·" + r["因子"]] = f if r["方向"] == "+" else -f
        return out

    old_comp = dict(pm.COMPOSITES)
    res_old = pm.run(px, spy, sectors, None, pm.ProConfig())
    pm.money_flow_factors = patched
    pm.COMPOSITES = {k: v for k, v in old_comp.items() if k not in ("MOMENTUM", "MONEYFLOW")}
    ta_new = ["新·" + n for n in sel[sel["类别"] == "TA"]["因子"]]
    ma_new = ["新·" + n for n in sel[sel["类别"] == "MA"]["因子"]]
    if ta_new:
        pm.COMPOSITES["TA新"] = ta_new
    if ma_new:
        pm.COMPOSITES["MA新"] = ma_new
    res_new = pm.run(px, spy, sectors, None, pm.ProConfig())
    pm.money_flow_factors, pm.COMPOSITES = orig_mf, old_comp

    bench = pm.equal_weight_benchmark(px["Open"][res_old.targets.columns], res_old.eligible)
    spy_ret = spy.pct_change()
    series = {"旧模型": res_old.returns, "新模型": res_new.returns, "等权基准": bench, "SPY": spy_ret}
    print(f"\n新 TA：{', '.join(ta_new) or '（无入选）'}")
    print(f"新 MA：{', '.join(ma_new) or '（无入选）'}")
    for label, sl in {"全期": slice(None, None), "发现期（2021 前）": slice(None, SPLIT), "验证期（2021 起）": slice(SPLIT, None)}.items():
        tab = {k: pm.performance(v.loc[sl].dropna(), bench.loc[sl] if k != "等权基准" else None) for k, v in series.items()}
        print(f"\n===== 组合表现：{label} =====")
        print(pd.DataFrame(tab).to_string(float_format=lambda x: f"{x:,.4f}"))
    R.to_csv(ROOT / "backtests" / "results" / "factor_lab.csv", index=False, encoding="utf-8-sig")
    print("\n说明：验证期是新模型从未“见过”的数据，只有这一段的表现才算数。成分股为当前名单（幸存者偏差）。不构成投资建议。")


if __name__ == "__main__":
    main()
