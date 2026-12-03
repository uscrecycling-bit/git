"""Martin Luk 三种形态回测：胜率、盈亏比、期望值，按市场环境拆开看（多模型系统的第一块）。

股票池：每天当时的 S&P 500 成分股（历史名单，去幸存者偏差）；数据：Alpaca 日线（2016 起，更早雅虎补）。
交易规则（和每日扫描一致，收盘确认版）：
  信号日 t 收盘触发 → t+1 开盘买入；止损 = t 日最低价（跳空低开到止损下方就放弃）
  出场：盘中跌破止损按止损价（若开盘已低于止损按开盘价）；收盘跌破 9EMA → 次日开盘卖出；最多持有 60 天
  每笔收益用 R 表示（1R = 买入价 − 止损价）；每边扣 10bp 成本
发现期 2016–2020，验证期 2021 起；只有验证期才算真实成绩。不构成投资建议。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import pro_model as pm  # noqa: E402
from quant_lab import regime as rg  # noqa: E402
from quant_lab import scanners as sc  # noqa: E402
from quant_lab.data import load_fred  # noqa: E402

spec = importlib.util.spec_from_file_location("he", ROOT / "examples" / "18_honest_eval.py")
he = importlib.util.module_from_spec(spec)
spec.loader.exec_module(he)

COST = 0.001
MAX_HOLD = 60
SPLIT = pd.Timestamp("2021-01-01")


def daily_members(members: pd.DataFrame, idx: pd.DatetimeIndex, cols) -> pd.DataFrame:
    pos = members.index.searchsorted(idx, side="right") - 1
    sets = members["set"].tolist()
    colset = list(cols)
    rows, cache = [], {}
    for p in pos:
        if p not in cache:
            s = sets[p] if p >= 0 else set()
            cache[p] = np.array([c in s for c in colset])
        rows.append(cache[p])
    return pd.DataFrame(np.vstack(rows), index=idx, columns=colset)


def simulate(o, h, l, c, e9, sig: pd.DataFrame, max_risk=0.15, stop_px: pd.DataFrame | None = None) -> pd.DataFrame:
    """e9 = 移动出场线（Luk 用 9EMA，VCP 用 21EMA）；stop_px 不给就用信号日最低价。"""
    O, H, L, C, E = (x.values for x in (o, h, l, c, e9))
    SP = stop_px.reindex_like(c).values if stop_px is not None else L
    idx, cols = c.index, c.columns
    ti, ci = np.nonzero(sig.fillna(False).values)
    out = []
    n = len(idx)
    for t, j in zip(ti, ci):
        if t + 1 >= n:
            continue
        stop, entry = SP[t, j], O[t + 1, j]
        if not (np.isfinite(stop) and np.isfinite(entry)) or entry <= stop:
            continue
        risk = entry - stop
        if risk / entry > max_risk:
            continue
        exit_px, k = None, t + 1
        while k < n and k <= t + MAX_HOLD:
            if not np.isfinite(L[k, j]):
                break
            if L[k, j] <= stop:
                exit_px = min(O[k, j], stop) if k > t + 1 else stop
                break
            if C[k, j] < E[k, j] and k + 1 < n:
                exit_px = O[k + 1, j]
                k += 1
                break
            k += 1
        if exit_px is None or not np.isfinite(exit_px):
            k = min(k, n - 1)
            exit_px = C[k, j]
            if not np.isfinite(exit_px):
                continue
        pnl = exit_px - entry - COST * (entry + exit_px)
        out.append((idx[t], cols[j], entry, stop, exit_px, pnl / risk, pnl / entry, k - t, risk / entry))
    return pd.DataFrame(out, columns=["日期", "代码", "买入", "止损", "卖出", "R", "收益", "持有天", "止损幅度"])


def stats(tr: pd.DataFrame) -> dict:
    if len(tr) < 5:
        return {"笔数": len(tr)}
    w, ls = tr[tr["R"] > 0], tr[tr["R"] <= 0]
    aw, al = w["R"].mean() if len(w) else 0, -ls["R"].mean() if len(ls) else np.nan
    # 按月聚类算 t，避免同一天大量信号互相不独立
    m = tr.groupby(tr["日期"].dt.to_period("M"))["R"].mean()
    return {"笔数": len(tr), "胜率": len(w) / len(tr), "平均赢R": aw, "平均亏R": al,
            "盈亏比": aw / al if al and al > 0 else np.nan, "期望R": tr["R"].mean(),
            "月度t": he.tt(m), "平均收益": tr["收益"].mean(), "持有天": tr["持有天"].mean()}


def fmt(name, s):
    if s.get("笔数", 0) < 5:
        return f"  {name:<14} 笔数 {s.get('笔数', 0)}（太少）"
    return (f"  {name:<14} 笔数 {s['笔数']:>5}  胜率 {s['胜率']:.0%}  赢 {s['平均赢R']:+.2f}R / 亏 {s['平均亏R']:.2f}R"
            f"  盈亏比 {s['盈亏比']:.1f}  期望 {s['期望R']:+.2f}R（t {s['月度t']:+.1f}）  每笔 {s['平均收益']:+.1%}  持有 {s['持有天']:.0f} 天")


def main():
    members = he.load_members()
    uni = sorted(set().union(*members["set"])) if members is not None else pm.load_universe()["yf"].tolist()
    px = pm.download_prices(uni + ["SPY"], "2015-01-01")
    spy = px["Close"]["SPY"].dropna()
    P = {k: px[k].drop(columns=["SPY"], errors="ignore") for k in ("Open", "High", "Low", "Close", "Volume")}
    c = P["Close"]
    mem = daily_members(members, c.index, c.columns) if members is not None else pd.DataFrame(True, c.index, c.columns)
    vix, vix3m = load_fred("VIXCLS", "2014-01-01"), load_fred("VXVCLS", "2014-01-01")
    e9 = sc.ema(c, 9)

    lines = ["===== Martin Luk 形态回测（S&P 500 历史成分股，2016 起）=====", ""]
    allrows = []
    for adr_min, tag in ((0.05, "原版 ADR≥5%"), (0.03, "放宽 ADR≥3%")):
        S = sc.luk_signals(P, adr_min=adr_min)
        leaders = (S["leader"] & mem).sum(axis=1)
        R = rg.label(spy, vix, vix3m, leaders).reindex(c.index)
        lines.append(f"########## {tag} ##########")
        base = S["leader"] & mem
        rng = np.random.default_rng(0)
        base = base & pd.DataFrame(rng.random(base.shape) < 0.05, index=base.index, columns=base.columns)
        sets = {name: S[name] & mem for name in ("突破", "EP跳空", "回踩收回")}
        sets["基准：领涨股随机日买入"] = base
        for name, sig in sets.items():
            sig = sig.loc["2016-01-01":]
            tr = simulate(P["Open"], P["High"], P["Low"], c, e9, sig.reindex(c.index).fillna(False))
            if tr.empty:
                lines.append(f"【{name}】无交易")
                continue
            tr = tr.join(R, on="日期")
            tr["形态"], tr["版本"] = name, tag
            allrows.append(tr)
            lines.append(f"【{name}】")
            lines.append(fmt("发现期16–20", stats(tr[tr["日期"] < SPLIT])))
            lines.append(fmt("验证期21起", stats(tr[tr["日期"] >= SPLIT])))
            lines.append(fmt("止损≤5%", stats(tr[tr["止损幅度"] <= 0.05])))
            for dim in ("趋势", "波动", "期限", "广度"):
                if dim in tr:
                    for v, g in tr.groupby(dim):
                        lines.append(fmt(f"{dim}={v}", stats(g)))
            lines.append("")
    # ---- VCP 突破（Minervini）：止损 = 近 5 天低点（最多 8%），跟 21EMA 出场 ----
    V = sc.vcp_signals(P)
    S = sc.luk_signals(P, adr_min=0.03)
    R = rg.label(spy, vix, vix3m, (S["leader"] & mem).sum(axis=1)).reindex(c.index)
    lines.append("########## VCP 突破（Minervini 趋势模板 + 三段收缩 + 缩量后放量突破）##########")
    sig = (V["VCP突破"] & mem).loc["2016-01-01":].reindex(c.index).fillna(False)
    tr = simulate(P["Open"], P["High"], P["Low"], c, V["trail"], sig, stop_px=V["stop"])
    if len(tr):
        tr = tr.join(R, on="日期")
        tr["形态"], tr["版本"] = "VCP突破", "Minervini"
        allrows.append(tr)
        lines.append("【VCP突破】")
        lines.append(fmt("发现期16–20", stats(tr[tr["日期"] < SPLIT])))
        lines.append(fmt("验证期21起", stats(tr[tr["日期"] >= SPLIT])))
        for dim in ("趋势", "波动", "期限", "广度"):
            for v, g in tr.groupby(dim):
                lines.append(fmt(f"{dim}={v}", stats(g)))
    else:
        lines.append("【VCP突破】无交易")
    lines.append("")
    out = pd.concat(allrows, ignore_index=True)
    p = ROOT / "backtests" / "results"
    p.mkdir(parents=True, exist_ok=True)
    rows = []
    for (ver, name), g in out.groupby(["版本", "形态"]):
        rows.append({"版本": ver, "形态": name, "维度": "全部", "取值": "全部", **stats(g)})
        for dim in ("趋势", "波动", "期限", "广度"):
            if dim in g:
                for v, gg in g.groupby(dim):
                    rows.append({"版本": ver, "形态": name, "维度": dim, "取值": v, **stats(gg)})
    pd.DataFrame(rows).to_csv(p / "24_setups_summary.csv", index=False)  # 每日扫描用它给信号标"当前环境下的历史期望"
    lines += ["怎么读：", "  - 期望R > 0 且验证期月度 t ≥ 2 才算有效；胜率低不要紧，盈亏比高就能赚钱（Luk 本人胜率约 25%）。",
              "  - 和「基准：领涨股随机日买入」比：形态要明显好于基准，才说明入场时机本身有价值。",
              "  - 各环境下的期望R 就是多模型系统的依据：哪个环境期望R 最高，就在那个环境用这个形态。",
              "不构成投资建议。"]
    print("\n".join(lines))


if __name__ == "__main__":
    main()
