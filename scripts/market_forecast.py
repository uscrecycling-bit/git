"""大盘预测（SPY）：每天收盘后给出未来 20 个交易日的概率预测，并附上模型的历史样本外成绩。
输出 shared/大盘预测.md、data/forecast/spy_oos.csv（逐日样本外预测，供复查）、统一信号“大盘预测”（观察）。
成绩达标（样本外 Brier 技能分 > 0 且置信区间下限 > 0、AUC > 0.55）之前，状态一律“观察”。不构成投资建议。"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from quant_lab import forecast as fc
from quant_lab import free_data as fd
from quant_lab import resonance
from quant_lab import signals as sg
from quant_lab.data import load_fred
from quant_lab.pro_model import download_prices

os.environ.setdefault("PRICE_SOURCE", "alpaca_spliced")  # SPY 是 ETF，2016 年前用雅虎衔接以获得足够历史
MS = "2007-01-01"


def skill_ci(p, b, y, idx, reps=500, seed=0):
    """Brier 技能分 = 1 − 模型 Brier / 基准 Brier；按月分块自助法给 90% 区间（重叠标签导致样本不独立）。"""
    d = pd.DataFrame({"p": p, "b": b, "y": y}, index=idx).dropna()
    sk = 1 - fc.brier(d.p, d.y) / fc.brier(d.b, d.y)
    months = d.index.to_period("M")
    groups = [g.index for _, g in d.groupby(months)]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        pick = rng.integers(0, len(groups), len(groups))
        s = d.loc[np.concatenate([groups[i] for i in pick])]
        vals.append(1 - fc.brier(s.p, s.y) / fc.brier(s.b, s.y))
    return sk, np.percentile(vals, 5), np.percentile(vals, 95)


def main():
    px = download_prices(["SPY"], MS)
    spy = pd.DataFrame({k: px[k]["SPY"] for k in ("Open", "High", "Low", "Close") if k in px}).dropna()
    now = pd.Timestamp.now(tz="America/New_York")
    cut = now.normalize().tz_localize(None) + (pd.Timedelta(days=1) if now.hour * 60 + now.minute >= 975 else pd.Timedelta(0))
    spy = spy.loc[spy.index < cut]
    vix, vix3m = load_fred("VIXCLS", MS), load_fred("VXVCLS", MS)
    cr = fd.credit_rates(MS)
    liq = fd.liquidity(MS)["净流动性"]
    try:
        cot = fd.cot_tff("ES", "2006-01-01")
    except Exception as e:  # noqa: BLE001
        print("COT 失败：", e)
        cot = None
    res = resonance.signals(spy["Close"], vix, vix3m, cot, liq, cr["高收益债利差"])
    f = fc.features(spy, vix, vix3m, cr["高收益债利差"], cr["10年-2年"], liq, cot, res)
    y = fc.labels(spy)

    oos, cols = fc.walk_forward(f, y, start="2012-01-01")
    od = ROOT / "data" / "forecast"
    od.mkdir(parents=True, exist_ok=True)
    oos.round(5).to_csv(od / "spy_oos.csv", encoding="utf-8")

    L = [f"# 大盘预测（SPY，{spy.index[-1]:%Y-%m-%d} 收盘）", ""]
    # ---- 今天的预测：用所有已到期标签训练 ----
    data = f[cols].join(y)
    i_last = len(f) - 1
    tr = data.iloc[: max(0, i_last - (fc.H + 1))].dropna()
    xt = f[cols].iloc[[-1]]
    today = {}
    if xt.notna().all(axis=1).iloc[0]:
        for tgt, kind in (("上涨20", "prob"), ("大跌20", "prob"), ("波动20", "reg")):
            p, _ = fc._fit_predict(tr[cols].values, tr[tgt].values, xt.values, kind)
            today[tgt] = float(p[0])
        base_up, base_dd = tr["上涨20"].mean(), tr["大跌20"].mean()
    # ---- 历史成绩 ----
    ok = oos.dropna(subset=["上涨20"])
    hold = ok.loc["2022-01-01":]
    grade = {}
    rows = []
    for tgt in ("上涨20", "大跌20"):
        for lab, d in (("2012 起", ok), ("2022 起（近年）", hold)):
            sk, lo, hi = skill_ci(d[f"预测{tgt}"], d[f"基准{tgt}"], d[tgt], d.index)
            a = fc.auc(d[f"预测{tgt}"], d[tgt])
            rows.append(f"| {tgt} | {lab} | {len(d)} | {d[tgt].mean():.0%} | {sk:+.3f}（{lo:+.3f} ~ {hi:+.3f}） | {a:.3f} |")
            if lab.startswith("2012"):
                grade[tgt] = (sk, lo, a)
    q = pd.qcut(ok["预测上涨20"], 5, labels=False, duplicates="drop")
    qt = ok.groupby(q).agg(预测=("预测上涨20", "mean"), 实际上涨=("上涨20", "mean"), 平均收益=("收益20", "mean"), 天数=("收益20", "size"))
    qd = pd.qcut(ok["预测大跌20"], 5, labels=False, duplicates="drop")
    qdt = ok.groupby(qd).agg(预测=("预测大跌20", "mean"), 实际大跌=("大跌20", "mean"), 天数=("大跌20", "size"))
    vv = ok.dropna(subset=["波动20"])
    naive = f["过去波动20"].reindex(vv.index)
    r2m = 1 - ((np.log(vv["预测波动20"]) - np.log(vv["波动20"])) ** 2).mean() / ((np.log(vv["波动20"]) - np.log(vv["波动20"]).mean()) ** 2).mean()
    r2n = 1 - ((np.log(naive) - np.log(vv["波动20"])) ** 2).mean() / ((np.log(vv["波动20"]) - np.log(vv["波动20"]).mean()) ** 2).mean()

    def status(t):
        sk, lo, a = grade[t]
        return "✅ 有效" if lo > 0 and a > 0.55 else "🟡 部分有效" if sk > 0 and a > 0.52 else "⚪ 无效（不比基准好）"

    if today:
        L += ["## 今天的预测（未来 20 个交易日，从下一个开盘起）", "",
              f"- **上涨概率 {today['上涨20']:.0%}**（历史平均 {base_up:.0%}）—— 模型成绩：{status('上涨20')}",
              f"- **跌幅超过 5% 的概率 {today['大跌20']:.0%}**（历史平均 {base_dd:.0%}）—— 模型成绩：{status('大跌20')}",
              f"- **预期年化波动 {today['波动20']:.0%}**（当前 20 日实际 {f['过去波动20'].iloc[-1]:.0%}；预测 R² {r2m:.2f}，简单沿用过去波动 R² {r2n:.2f}）",
              "", "怎么用：概率高于历史平均 = 比平常更有利；“大跌概率”用来定仓位和是否买保护。成绩没到“✅ 有效”的那一项，只当参考。", ""]
        d_up = today["上涨20"] - base_up
        sg.write("大盘预测", [{"代码": "SPY", "方向": "多" if d_up > 0.05 else "空" if d_up < -0.05 else "中性",
                              "强度": int(round(today["上涨20"] * 100)), "止损": "", "状态": "观察"}], spy.index[-1])
    L += ["## 模型的历史成绩（全部是样本外：每季度只用当时已到期的数据重训）", "",
          "| 目标 | 区间 | 天数 | 实际发生率 | Brier 技能分（90% 区间） | AUC |", "|---|---|---|---|---|---|", *rows, "",
          "Brier 技能分 > 0 = 比“永远报历史平均”更准；区间下限 > 0 才算稳。AUC 0.5 = 抛硬币，0.6 以上算有区分力。", "",
          "### 按预测上涨概率分 5 档（2012 起）", "", "| 档 | 预测 | 实际上涨率 | 平均 20 日收益 | 天数 |", "|---|---|---|---|---|"]
    for k, r in qt.iterrows():
        L.append(f"| {int(k) + 1} | {r['预测']:.0%} | {r['实际上涨']:.0%} | {r['平均收益']:+.2%} | {int(r['天数'])} |")
    L += ["", "### 按预测大跌概率分 5 档", "", "| 档 | 预测 | 实际大跌率 | 天数 |", "|---|---|---|---|"]
    for k, r in qdt.iterrows():
        L.append(f"| {int(k) + 1} | {r['预测']:.0%} | {r['实际大跌']:.0%} | {int(r['天数'])} |")
    L += ["", f"特征（{len(cols)} 个）：{'、'.join(cols)}", "",
          "口径：信号日收盘后计算，下一个开盘起算；宏观数据按公布时间对齐；逻辑回归（强正则）；每季度前推重训，训练标签与预测日之间隔离 21 个交易日。",
          "不构成投资建议。"]
    (ROOT / "shared" / "大盘预测.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
