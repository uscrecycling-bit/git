"""两个公平检验：

A 选股层（按外部复测建议）：ML v3 月末分数 → 下一个交易日开盘买入、下个月末后的下一个交易日开盘卖出；
  只做多分数最高 20%（等权）vs 同一股票池（当时的 S&P 500 成分股、有分数有价格）等权；按换手扣单边 0.10%。
B 出场规则：同样的入场（VCP 突破、Luk 回踩 ADR≥3%），次日开盘买、止损同回测，比较 6 种出场：
  9EMA、21EMA、50 日线、到 2R 卖一半＋剩下跟 21EMA、3×ATR 吊灯止损、固定持有 20 天。
发现期到 2020 年，验证期 2021 起。不构成投资建议。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import backtest_utils as bu  # noqa: E402
from quant_lab import pro_model as pm  # noqa: E402
from quant_lab import scanners as sc  # noqa: E402

SPLIT = pd.Timestamp("2021-01-01")
COST = 0.001


def load_he():
    spec = importlib.util.spec_from_file_location("he", ROOT / "examples" / "18_honest_eval.py")
    he = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(he)
    return he


# ---------------- A 选股层 ----------------

def part_a(P, members, L):
    s = pd.read_csv(ROOT / "backtests" / "results" / "ml_v3_scores.csv.gz", parse_dates=["date"]).set_index("date")
    o, c = P["Open"], P["Close"]
    idx = c.index
    rows = []
    prev = {"top": None, "ew": None}  # 上期期末（已按实际收益漂移）的持仓

    def turnover(key, w, r):
        """同一账本：上期持仓按实际收益漂移后，与本期目标权重之差 = 换手（Codex 审查：策略和基准成本同口径）。"""
        pw = prev[key]
        u = w.index.union(pw.index) if pw is not None else w.index
        to = 1.0 if pw is None else (w.reindex(u, fill_value=0) - pw.reindex(u, fill_value=0)).abs().sum()
        g = w * (1 + r.reindex(w.index).fillna(0))
        prev[key] = g / g.sum() if g.sum() > 0 else g
        return to

    for i, d in enumerate(s.index[:-1]):
        a = idx.searchsorted(d, side="right")
        b = idx.searchsorted(s.index[i + 1], side="right")
        if b >= len(idx):
            break
        mi = members.index.searchsorted(d, side="right") - 1
        mem = members["set"].iloc[mi] if mi >= 0 else set()
        sc_ = s.loc[d].dropna()
        cols = [t for t in sc_.index if t in mem and t in o.columns and np.isfinite(o.iloc[a].get(t, np.nan))]
        if len(cols) < 100:
            continue
        r = bu.exit_prices(o, c, a, b, cols) / o.iloc[a][cols] - 1  # 持有期内退市的按最后有效价计（不删）
        top = sc_[cols].rank(pct=True) >= 0.8
        w = pd.Series(0.0, index=cols)
        w[top] = 1 / top.sum()
        ew = pd.Series(1 / len(cols), index=cols)
        to_top, to_ew = turnover("top", w, r), turnover("ew", ew, r)
        rows.append({"date": d, "entry": idx[a], "exit": idx[b],
                     "top": (w * r).sum() - to_top * COST, "ew": r.mean() - to_ew * COST})
    df = pd.DataFrame(rows).set_index("date")
    L += ["A. 选股层公平检验（次日开盘成交、扣成本、同股票池等权基准）", ""]
    # 按实际成交日切分：发现期 = 退出在分界前，验证期 = 入场在分界及之后（Codex 审查）
    for lab, x in (("发现期 2013–2020", df[df["exit"] < SPLIT]), ("验证期 2021 起", df[df["entry"] >= SPLIT])):
        ex = x["top"] - x["ew"]
        ann = lambda r: (1 + r).prod() ** (12 / len(r)) - 1  # noqa: E731
        L.append(f"  【{lab}】{len(x)} 个月：前 20% 年化 {ann(x['top']):+.1%} vs 等权 {ann(x['ew']):+.1%}；"
                 f"月均超额 {ex.mean():+.2%}（t {ex.mean() / ex.std() * np.sqrt(len(ex)):+.2f}），跑赢月份 {(ex > 0).mean():.0%}")
    L.append("")


# ---------------- B 出场规则 ----------------

def sim_exit(O, H, L_, C, E9, E21, M50, ATR, t, j, stop, mode, max_hold=120):
    n = len(C)
    if t + 1 >= n:
        return None
    entry = O[t + 1, j]
    if not (np.isfinite(entry) and np.isfinite(stop)) or entry <= stop or (entry - stop) / entry > 0.15:
        return None
    R = entry - stop
    half_done, realized, size = False, 0.0, 1.0
    trail_stop = stop
    hi = entry
    for k in range(t + 1, min(n, t + 1 + max_hold)):
        if not np.isfinite(L_[k, j]):
            break
        # 1) 止损（含吊灯止损）
        if L_[k, j] <= trail_stop:
            px = min(O[k, j], trail_stop) if k > t + 1 else trail_stop
            return realized + size * (px - entry - COST * (entry + px)) / R
        # 2) 2R 先卖一半
        if mode == "half2R" and not half_done and H[k, j] >= entry + 2 * R:
            px = entry + 2 * R
            realized += 0.5 * (px - entry - COST * (entry + px)) / R
            size, half_done = 0.5, True
            trail_stop = max(trail_stop, entry)  # 剩下一半保本
        hi = max(hi, H[k, j])
        if mode == "atr3" and np.isfinite(ATR[k, j]):
            trail_stop = max(trail_stop, hi - 3 * ATR[k, j])
        line = {"ema9": E9, "ema21": E21, "half2R": E21, "sma50": M50}.get(mode)
        exit_next = False
        if line is not None and C[k, j] < line[k, j]:
            exit_next = True
        if mode == "fixed20" and k - t >= 20:
            exit_next = True
        if exit_next and k + 1 < n:
            px = O[k + 1, j]
            return realized + size * (px - entry - COST * (entry + px)) / R
    k = min(n - 1, t + max_hold)
    px = C[k, j]
    return realized + size * (px - entry - COST * (entry + px)) / R if np.isfinite(px) else None


def part_b(P, mem, L):
    o, h, l, c = (P[k] for k in ("Open", "High", "Low", "Close"))
    E9, E21 = sc.ema(c, 9).values, sc.ema(c, 21).values
    M50 = c.rolling(50, min_periods=40).mean().values
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()]).groupby(level=0).max()
    ATR = tr.rolling(14).mean().reindex(c.index).values
    O, H, L_, C = o.values, h.values, l.values, c.values
    V = sc.vcp_signals(P)
    S = sc.luk_signals(P, adr_min=0.03)
    setups = {"VCP 突破": ((V["VCP突破"] & mem).loc["2016-01-01":], V["stop"].values),
              "Luk 回踩（ADR≥3%）": ((S["回踩收回"] & mem).loc["2016-01-01":], l.values)}
    modes = [("ema9", "跌破 9EMA"), ("ema21", "跌破 21EMA"), ("sma50", "跌破 50 日线"), ("half2R", "2R 卖一半＋21EMA"),
             ("atr3", "3×ATR 吊灯止损"), ("fixed20", "固定 20 天")]
    L += ["B. 出场规则对比（同样入场；R = 每笔以止损距离为 1）", ""]
    for name, (sig, stops) in setups.items():
        sig = sig.reindex(c.index).fillna(False).values
        ti, ji = np.nonzero(sig)
        L.append(f"  【{name}】{len(ti)} 个信号")
        for mode, lab in modes:
            res = []
            for t, j in zip(ti, ji):
                r = sim_exit(O, H, L_, C, E9, E21, M50, ATR, t, j, stops[t, j], mode)
                if r is not None:
                    res.append((c.index[t], r))
            if not res:
                continue
            d = pd.DataFrame(res, columns=["日期", "R"])
            parts = []
            for plab, mask in (("发现", d["日期"] < SPLIT), ("验证", d["日期"] >= SPLIT)):
                x = d.loc[mask, "R"]
                if len(x) > 5:
                    m = d.loc[x.index].groupby(d.loc[x.index, "日期"].dt.to_period("M"))["R"].mean()
                    tt = m.mean() / m.std() * np.sqrt(len(m)) if m.std() > 0 else np.nan
                    parts.append(f"{plab} {len(x)} 笔 胜率 {(x > 0).mean():.0%} 期望 {x.mean():+.2f}R（t {tt:+.1f}）")
            L.append(f"    {lab:<14} " + "；".join(parts))
        L.append("")


def main():
    he = load_he()
    members = he.load_members()
    uni = sorted(set().union(*members["set"]))
    px = pm.download_prices(uni, "2012-06-01")
    P = {k: px[k] for k in ("Open", "High", "Low", "Close", "Volume")}
    c = P["Close"]
    pos = members.index.searchsorted(c.index, side="right") - 1
    sets = members["set"].tolist()
    cache, rows = {}, []
    for p in pos:
        if p not in cache:
            cache[p] = np.array([x in sets[p] for x in c.columns]) if p >= 0 else np.zeros(len(c.columns), bool)
        rows.append(cache[p])
    mem = pd.DataFrame(np.vstack(rows), index=c.index, columns=c.columns)
    L = ["===== 公平检验：选股层 + 出场规则 =====", ""]
    try:
        part_a(P, members, L)
    except Exception as e:  # noqa: BLE001
        L.append(f"A 部分出错：{e}")
    part_b(P, mem, L)
    L += ["怎么读：A 部分月均超额 t ≥ 2 且两期同向，选股才有价值；B 部分哪种出场两期期望都更高，就换成哪种。不构成投资建议。"]
    print("\n".join(L))


if __name__ == "__main__":
    main()
