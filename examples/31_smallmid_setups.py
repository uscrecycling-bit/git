"""形态在"对口"股票池里的检验：全美普通股（NYSE/NASDAQ/AMEX），每天只保留 股价 ≥ 5 美元、
50 日平均成交额 ≥ 2000 万美元 的股票，分"当时的 S&P 500 成分"和"中小盘（当时非成分）"两组。VCP 和同款止损的基准比（Muse 复查 #51 后修正）。

形态（和每日扫描同一套规则）：Luk 突破、EP 跳空（财报等事件）、VCP 突破；基准 = 同一股票池里随机日买入（同样止损和出场）。
入场：信号日收盘后、次日开盘买；止损：Luk/EP 用信号日最低价，VCP 用近 5 天低点（最多 8%）；单边成本 0.10%。
出场：跌破 9EMA / 跌破 21EMA / 固定 20 天。发现期 2016–2020，验证期 2021 起。

⚠️ 股票池来自 Alpaca 现在仍在交易的股票，退市股不在里面 → 有幸存者偏差，所有形态都会偏乐观；
   所以重点看"形态 − 基准"的差（基准有同样的偏差），而不是绝对收益。不构成投资建议。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import pro_model as pm  # noqa: E402
from quant_lab import scanners as sc  # noqa: E402

spec = importlib.util.spec_from_file_location("e30", ROOT / "examples" / "30_fair_stock_and_exits.py")
e30 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e30)

SPLIT = pd.Timestamp("2021-01-01")


def run(sig, stops, arrays, c_index, mode, max_n=40000, seed=0):
    O, H, L_, C, E9, E21, M50, ATR = arrays
    ti, ji = np.nonzero(sig)
    if len(ti) > max_n:  # 太多（基准）就随机抽样
        k = np.random.default_rng(seed).choice(len(ti), max_n, replace=False)
        ti, ji = ti[k], ji[k]
    out = []
    for t, j in zip(ti, ji):
        r = e30.sim_exit(O, H, L_, C, E9, E21, M50, ATR, t, j, stops[t, j], mode)
        if r is not None:
            out.append((c_index[t], j, r))
    return pd.DataFrame(out, columns=["日期", "j", "R"])


def summ(d: pd.DataFrame) -> str:
    if len(d) < 20:
        return f"{len(d)} 笔（太少）"
    m = d.groupby(d["日期"].dt.to_period("M"))["R"].mean()
    t = m.mean() / m.std() * np.sqrt(len(m)) if m.std() > 0 else np.nan
    return f"{len(d):5d} 笔 胜率 {(d['R'] > 0).mean():.0%} 期望 {d['R'].mean():+.2f}R（月度 t {t:+.1f}）"


def main():
    a = ad.assets()
    syms = a["symbol"].tolist()
    print(f"股票清单：{len(syms)} 只普通股（现存）")
    px = pm.download_prices([s.replace(".", "-") for s in syms], "2016-01-04")
    P = {k: px[k] for k in ("Open", "High", "Low", "Close", "Volume")}
    c, v = P["Close"], P["Volume"]
    raw = px.get("RawClose", c)
    dv = (raw * v).rolling(50, min_periods=40).mean().shift(1)
    elig = (raw.shift(1) >= 5) & (dv >= 20e6)
    he = importlib.util.module_from_spec(importlib.util.spec_from_file_location("he", ROOT / "examples" / "18_honest_eval.py"))
    he.__spec__.loader.exec_module(he)
    members = he.load_members()
    pos = members.index.searchsorted(c.index, side="right") - 1
    sets, cache, mrows = members["set"].tolist(), {}, []
    for p_ in pos:  # 当时的 S&P 500 成分（按日期），不再用今天的名单（Muse 复查 #51）
        if p_ not in cache:
            cache[p_] = np.array([x in sets[p_] for x in c.columns]) if p_ >= 0 else np.zeros(len(c.columns), bool)
        mrows.append(cache[p_])
    sp_mask = np.vstack(mrows)
    print(f"有数据 {c.shape[1]} 只；平均每天合格 {int(elig.sum(axis=1).mean())} 只（其中当时 S&P 成分约 {int((elig.values & sp_mask).sum(axis=1).mean())}）")

    S = sc.luk_signals(P, adr_min=0.05)
    V = sc.vcp_signals(P)
    h, l = P["High"], P["Low"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()]).groupby(level=0).max()
    arrays = (P["Open"].values, h.values, l.values, c.values, sc.ema(c, 9).values, sc.ema(c, 21).values,
              c.rolling(50, min_periods=40).mean().values, tr.rolling(14).mean().reindex(c.index).values)
    rng = np.random.default_rng(1)
    base = elig & pd.DataFrame(rng.random(elig.shape) < 0.01, index=elig.index, columns=elig.columns)
    setups = [("Luk 突破", S["突破"] & elig, l.values, ("ema9", "ema21", "fixed20")),
              ("EP 跳空", S["EP跳空"] & elig, l.values, ("ema9", "ema21", "fixed20")),
              ("VCP 突破", V["VCP突破"] & elig, V["stop"].values, ("ema21", "fixed20")),
              ("基准：随机日买入", base, l.values, ("ema9", "ema21", "fixed20")),
              ("基准（VCP 同款止损）", base, V["stop"].values, ("ema21", "fixed20"))]
    names = {"ema9": "跌破 9EMA", "ema21": "跌破 21EMA", "fixed20": "固定 20 天"}
    Lines = ["===== 形态在全美股（流动性过滤）里的检验 =====", "",
             "⚠️ 现存股票池有幸存者偏差：看「形态 − 基准」的差，不看绝对值。", ""]
    res = {}
    for name, sig, stops, modes in setups:
        sig = sig.loc["2016-03-01":].reindex(c.index).fillna(False).values
        Lines.append(f"【{name}】信号 {int(sig.sum())} 个")
        for mode in modes:
            d = run(sig, stops, arrays, c.index, mode)
            if d.empty:
                continue
            ti = c.index.get_indexer(d["日期"])
            d["S&P"] = sp_mask[ti, d["j"].values]
            res[(name, mode)] = d
            for grp, mask in (("中小盘", ~d["S&P"]), ("S&P 成分", d["S&P"])):
                g = d[mask]
                Lines.append(f"  {names[mode]:<10} {grp:<6} 发现期 {summ(g[g['日期'] < SPLIT])}；验证期 {summ(g[g['日期'] >= SPLIT])}")
        Lines.append("")
    Lines.append("━━ 形态 − 基准（同一出场、中小盘，期望 R 之差）━━")
    for name in ("Luk 突破", "EP 跳空", "VCP 突破"):
        bname = "基准（VCP 同款止损）" if name == "VCP 突破" else "基准：随机日买入"
        for mode in ("ema21", "fixed20"):
            if (name, mode) not in res or (bname, mode) not in res:
                continue
            s, b = res[(name, mode)], res[(bname, mode)]
            row = []
            for lab, f in (("发现", lambda x: x["日期"] < SPLIT), ("验证", lambda x: x["日期"] >= SPLIT)):
                ss, bb = s[f(s) & ~s["S&P"]], b[f(b) & ~b["S&P"]]
                if len(ss) > 20:
                    row.append(f"{lab} {ss['R'].mean() - bb['R'].mean():+.2f}R")
            Lines.append(f"  {name} · {names[mode]}：" + "；".join(row))
    Lines += ["", "怎么读：形态比基准高、并且发现期和验证期都高，才说明入场时机本身有价值。不构成投资建议。"]
    print("\n".join(Lines))


if __name__ == "__main__":
    main()
