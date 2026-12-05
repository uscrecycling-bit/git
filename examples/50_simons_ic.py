"""西蒙斯模型训练第一步：用 data/kline 补出历史信号，算每个信号的预测力（IC = 信号排名与未来 20 日超额收益排名的相关）。
只用价格 / 成交量能补的信号（资金、情绪要等数据攒够）。每 5 个交易日取一次截面，避免重叠。
标签：信号日收盘后，次日开盘买、20 日后开盘卖的收益，减去当天全名单平均（超额）。
注意：名单是当前 157 只（有幸存者偏差）、只有约 400 个交易日，结论是 💭 初步参考，不是正式回测。"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from resonance_board import load  # noqa: E402

ETF = {"SPY", "QQQ", "IWM", "DIA", "VOO", "VTI", "TQQQ", "SOXL", "SQQQ", "SH", "SDS", "DOG", "GLD", "SLV", "TLT", "FXI", "XBI", "SMH", "IBIT"}
P = {}
for f in glob.glob(os.path.join(ROOT, "data/kline/*.csv")):
    t = os.path.basename(f)[:-4]
    if t in ETF or t.startswith("XL"):
        continue
    d = load(f)
    if d is not None:
        P[t] = d
O = pd.DataFrame({t: d["Open"] for t, d in P.items()})
H = pd.DataFrame({t: d["High"] for t, d in P.items()})
L = pd.DataFrame({t: d["Low"] for t, d in P.items()})
C = pd.DataFrame({t: d["Close"] for t, d in P.items()})
V = pd.DataFrame({t: d["Volume"] for t, d in P.items()})
spy = load(os.path.join(ROOT, "data/kline/SPY.csv"))["Close"].reindex(C.index)

m50, m150, m200 = (C.rolling(n).mean() for n in (50, 150, 200))
w30 = C.rolling(150).mean()  # 30 周线近似
sig = {
    "相对20": C.pct_change(20).sub(spy.pct_change(20), axis=0),
    "相对60": C.pct_change(60).sub(spy.pct_change(60), axis=0),
    "RS原始": 0.4 * C.pct_change(63) + 0.2 * C.pct_change(126) + 0.2 * C.pct_change(189),
    "离52周高": C / H.rolling(252, min_periods=200).max() - 1,
    "趋势模板": ((C > m50) & (m50 > m150) & (m150 > m200) & (m200 > m200.shift(21))).astype(float).where(m200.notna()),
    "阶段分": np.sign(C - w30) * 0.5 + np.sign(w30 - w30.shift(10)) * 0.5,
    "站上200日": (C > m200).astype(float).where(m200.notna()),
    "量价比": np.log2((V.where(C.diff() > 0, 0).rolling(20).sum() / V.where(C.diff() < 0, 0).rolling(20).sum()).clip(0.1, 10)),
    "派发日": ((C.pct_change() <= -0.002) & (V > V.shift())).rolling(25).sum(),
    "短期反转5日": -C.pct_change(5),
    "波动(低更好)": -C.pct_change().rolling(60).std(),
    "区间位置": (C - L.rolling(60).min()) / (H.rolling(60).max() - L.rolling(60).min()),
}
fwd = O.shift(-21) / O.shift(-1) - 1
ex = fwd.sub(fwd.mean(axis=1), axis=0)
dates = C.index[260::5]
dates = [d for d in dates if ex.loc[d].notna().sum() > 50]
SPLIT = pd.Timestamp("2021-01-01")  # 发现期 / 验证期
out = []


def stat(ics):
    ics = pd.Series(ics, dtype=float)
    t = ics.mean() / ics.std(ddof=1) * np.sqrt(len(ics)) if len(ics) > 2 else np.nan
    return round(ics.mean(), 3), round(t, 2), round((ics > 0).mean(), 2), len(ics)


for k, s in sig.items():
    ic = {}
    for d in dates:
        a, b = s.loc[d], ex.loc[d]
        ok = a.notna() & b.notna()
        if ok.sum() > 40 and a[ok].nunique() > 1:
            ic[d] = a[ok].rank().corr(b[ok].rank())
    ic = pd.Series(ic)
    m_all, t_all, p_all, n_all = stat(ic)
    m1, t1, _, n1 = stat(ic[ic.index < SPLIT])
    m2, t2, _, n2 = stat(ic[ic.index >= SPLIT])
    ok_ = bool(np.sign(m1) == np.sign(m2) and abs(t2) > 2) if n1 > 2 and n2 > 2 else False
    out.append({"信号": k, "截面数": n_all, "平均IC": m_all, "t": t_all, "IC>0比例": p_all,
                "发现期IC": m1, "发现期t": t1, "验证期IC": m2, "验证期t": t2, "两期有效": ok_})
res = pd.DataFrame(out).sort_values("平均IC", ascending=False)
print(f"股票 {C.shape[1]} 只，截面 {len(dates)} 个（{dates[0].date()} 至 {dates[-1].date()}），持有 20 日超额")
print(res.to_string(index=False))
w = res.set_index("信号").apply(lambda x: x["验证期IC"] if x["两期有效"] and x["验证期IC"] > 0 else 0.0, axis=1)
w = (w / w.sum()).round(3) if w.sum() > 0 else w
os.makedirs(os.path.join(ROOT, "data/simons"), exist_ok=True)
json.dump({"说明": "西蒙斯模型 IC（💭）：价格 / 成交量信号；发现期 2016–2020、验证期 2021 起，两期同向且验证期 |t|>2 才给权重（按验证期 IC）。", "区间": [str(dates[0].date()), str(dates[-1].date())],
           "截面数": len(dates), "结果": res.to_dict("records"), "建议权重": w.to_dict()},
          open(os.path.join(ROOT, f"data/simons/ic_v{os.getenv('IC_VERSION', '2')}.json"), "w"), ensure_ascii=False, indent=1)
