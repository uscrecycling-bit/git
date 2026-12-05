"""西蒙斯模型训练第 3 次：按学术口径重测价格 / 成交量信号的 IC（💭 研究，不改正式评分）。

和第 1、2 次（50_simons_ic.py，每 5 天一截面、持有 20 天，样本重叠、t 偏高）不同：
- 月度截面：每月最后一个交易日收盘算信号；次日开盘买，下个月最后一个交易日之后的开盘卖（持有约 1 个月，样本不重叠）。
- 标签：该持有期收益减去同一截面全部股票的等权平均（截面超额）；持有期内退市 / 停牌按 backtest_utils.exit_prices 处理。
- IC = 信号排名与超额收益排名的 Spearman 相关；t 用 Newey–West（滞后 3）。
- 发现期 / 验证期按实际退出日隔离（split_cohorts，sessions=交易日历）：退出在 2021-01-01 前 = 发现期，入场在之后 = 验证期。
- 判定（新想法统一标准 p<0.01）：两期同号，且验证期 |NW t| ≥ 2.58，才算“两期有效”。
- 另算五分位多空（Q5−Q1）月收益，按换手扣单边 0.10% 成本。
- 两个股票池：A = data/kline 全部个股（股价 ≥5 美元、成交额前 80%）；
  B = 当月时点标普 500 成分 ∩ data/kline（fja05680/sp500 历史名单），并报告覆盖率——data/kline 没有退市股票，B 只能去掉“成分选择”的未来信息，幸存者偏差仍在。
数据单源：data/kline（Alpaca 复权日 K）。环境变量 IC_VERSION 控制输出文件名（默认 3）。"""
import glob
import io
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from quant_lab.backtest_utils import exit_prices, newey_west_t, split_cohorts  # noqa: E402

SPLIT = pd.Timestamp("2021-01-01")
COST = 0.001  # 单边
P_BAR = 2.58  # p<0.01（双侧）
NW_LAGS = 3
MEMBERS_URL = "https://raw.githubusercontent.com/fja05680/sp500/master/S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv"
ETF = {"SPY", "QQQ", "IWM", "DIA", "VOO", "VTI", "TQQQ", "SOXL", "SQQQ", "SH", "SDS", "DOG", "GLD", "SLV", "TLT", "FXI", "XBI",
       "SMH", "IBIT", "UVXY", "VXX", "SPXL", "SPXS", "TNA", "TZA", "LABU", "LABD", "SOXS", "TSLL", "NVDL", "ARKK", "HYG", "LQD",
       "EEM", "EFA", "GDX", "GDXJ", "USO", "UNG", "KRE", "KWEB", "SCHD", "BITO", "MSTU", "CONL", "ETHA", "FBTC", "BITX"}


def load_panel():
    fr = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "data/kline/*.csv"))):
        t = os.path.basename(f)[:-4]
        d = pd.read_csv(f, index_col=0, parse_dates=True)
        if len(d) >= 260 and {"Open", "High", "Low", "Close", "Volume"} <= set(d.columns):
            fr[t] = d[~d.index.duplicated()]
    cols = {k: pd.DataFrame({t: d[k] for t, d in fr.items()}).sort_index() for k in ("Open", "High", "Low", "Close", "Volume")}
    spy = cols["Close"].pop("SPY") if "SPY" in cols["Close"] else None
    stocks = [t for t in cols["Close"].columns if t not in ETF and not t.startswith("XL")]
    return {k: v[stocks] for k, v in cols.items()}, spy


def load_members():
    cache = os.getenv("MEMBERS_CSV")
    try:
        if cache and os.path.exists(cache):
            txt = open(cache, encoding="utf-8").read()
        else:
            import requests
            r = requests.get(MEMBERS_URL, timeout=60)
            r.raise_for_status()
            txt = r.text
        d = pd.read_csv(io.StringIO(txt), parse_dates=["date"]).sort_values("date")
        d["set"] = d["tickers"].str.replace(".", "-", regex=False).str.split(",").apply(set)
        return d.set_index("date")["set"]
    except Exception as e:  # noqa: BLE001
        print(f"历史成分名单读取失败（{type(e).__name__}），只跑股票池 A")
        return None


def signals(O, H, L, C, V, spy):
    r = C.pct_change(fill_method=None)
    m50, m150, m200 = (C.rolling(n).mean() for n in (50, 150, 200))
    mret = spy.pct_change(fill_method=None)
    cov = r.rolling(252, min_periods=200).cov(mret)
    beta = cov.div(mret.rolling(252, min_periods=200).var(), axis=0)
    dv = (C * V)
    return {
        # 学术口径
        "动量12-1": C.shift(21) / C.shift(252) - 1,
        "动量6-1": C.shift(21) / C.shift(126) - 1,
        "短期反转1月": -(C / C.shift(21) - 1),
        "低波动(252日)": -r.rolling(252, min_periods=200).std(),
        "低波动(60日)": -r.rolling(60).std(),
        "低贝塔(BAB)": -beta,
        "彩票MAX(低更好)": -r.rolling(21).max(),
        "离52周高": C / H.rolling(252, min_periods=200).max() - 1,
        "非流动性Amihud": np.log((r.abs() / dv).rolling(252, min_periods=200).mean() * 1e9),
        # 共振榜里的价格 / 成交量信号（与第 1、2 次相同定义）
        "相对60": C.pct_change(60, fill_method=None).sub(spy.pct_change(60, fill_method=None), axis=0),
        "RS原始": 0.4 * C.pct_change(63, fill_method=None) + 0.2 * C.pct_change(126, fill_method=None) + 0.2 * C.pct_change(189, fill_method=None),
        "趋势模板": ((C > m50) & (m50 > m150) & (m150 > m200) & (m200 > m200.shift(21))).astype(float).where(m200.notna()),
        "阶段分": np.sign(C - m150) * 0.5 + np.sign(m150 - m150.shift(10)) * 0.5,
        "站上200日": (C > m200).astype(float).where(m200.notna()),
        "量价比": np.log2((V.where(C.diff() > 0, 0).rolling(20).sum() / V.where(C.diff() < 0, 0).rolling(20).sum()).clip(0.1, 10)),
        "派发日": ((r <= -0.002) & (V > V.shift())).astype(float).where(C.notna()).rolling(25).sum(),
        "区间位置": (C - L.rolling(60).min()) / (H.rolling(60).max() - L.rolling(60).min()),
    }


def main():
    (px, spy) = load_panel()
    O, H, L, C, V = (px[k] for k in ("Open", "High", "Low", "Close", "Volume"))
    sessions = C.index
    sig = signals(O, H, L, C, V, spy)
    dv20 = (C * V).rolling(20).median()
    members = load_members()

    # 月末截面：信号日 = 每月最后一个交易日；入场 = 下一交易日开盘；退出 = 下一个月末之后的开盘
    month_end = pd.Series(sessions, index=sessions).groupby(sessions.to_period("M")).max().values
    pos = sessions.get_indexer(month_end)
    rows = []
    for k in range(len(pos) - 1):
        i, j = pos[k], pos[k + 1]
        if i < 252 or j + 1 >= len(sessions):
            continue
        rows.append((sessions[i], i + 1, j + 1))
    dates = pd.DatetimeIndex([r[0] for r in rows])
    disc, val = split_cohorts(dates, 1, SPLIT, sessions=sessions)
    period = pd.Series(np.where(disc, "发现", np.where(val, "验证", "跨界")), index=dates)

    universes = {"A_kline全部": None}
    cover = []
    if members is not None:
        universes["B_时点标普500"] = members
    out = {}
    for uname, mem in universes.items():
        ics = {s: {} for s in sig}
        ls = {s: {} for s in sig}
        prev = {s: (set(), set()) for s in sig}
        nstock = {}
        for d, a, b in rows:
            ok = C.loc[d].notna() & (C.loc[d] >= 5) & O.iloc[a].notna()
            liq = dv20.loc[d][ok]
            ok &= dv20.loc[d] >= liq.quantile(0.2)
            if mem is not None:
                ii = mem.index.searchsorted(d, side="right") - 1
                s = mem.iloc[ii]
                inpanel = [t for t in s if t in C.columns]
                cover.append(sum(bool(ok.get(t, False)) for t in inpanel) / len(s))
                ok &= pd.Series(C.columns.isin(list(s)), index=C.columns)
            names = ok[ok].index
            if len(names) < 50:
                continue
            ex_px = exit_prices(O, C, a, b, names)
            ret = ex_px / O.iloc[a][names] - 1
            ex = (ret - ret.mean()).dropna()
            nstock[d] = len(ex)
            for sname, sv in sig.items():
                x = sv.loc[d, ex.index].replace([np.inf, -np.inf], np.nan).dropna()
                if len(x) < 40 or x.nunique() < 2:
                    continue
                y = ex[x.index]
                ics[sname][d] = x.rank().corr(y.rank())
                q = x.rank(pct=True, method="first")
                top, bot = set(q[q > 0.8].index), set(q[q <= 0.2].index)
                pt, pb = prev[sname]
                turn = (1 - len(top & pt) / max(len(top), 1)) + (1 - len(bot & pb) / max(len(bot), 1))
                ls[sname][d] = ret[list(top)].mean() - ret[list(bot)].mean() - COST * 2 * turn
                prev[sname] = (top, bot)
        res = []
        for sname in sig:
            ic = pd.Series(ics[sname]).sort_index()
            sp = pd.Series(ls[sname]).sort_index()
            row = {"信号": sname, "月数": len(ic)}
            for lab, mask in (("全部", slice(None)), ("发现", period.reindex(ic.index) == "发现"), ("验证", period.reindex(ic.index) == "验证")):
                x = ic[mask]
                row[f"{lab}IC"] = round(float(x.mean()), 4) if len(x) else np.nan
                row[f"{lab}t"] = round(float(newey_west_t(x, NW_LAGS)), 2) if len(x) > 2 else np.nan
                row[f"{lab}月数"] = int(len(x))
            row["IC>0比例"] = round(float((ic > 0).mean()), 2)
            row["多空月均(净)"] = round(float(sp.mean()), 4)
            row["多空t"] = round(float(newey_west_t(sp, NW_LAGS)), 2)
            row["验证期多空(净)"] = round(float(sp[period.reindex(sp.index) == "验证"].mean()), 4)
            row["两期有效"] = bool(np.sign(row["发现IC"]) == np.sign(row["验证IC"]) and abs(row["验证t"]) >= P_BAR)
            res.append(row)
        res = pd.DataFrame(res).sort_values("全部t", ascending=False)
        ns = pd.Series(nstock)
        out[uname] = {"截面数": int(len(ns)), "每月股票数中位": int(ns.median()), "每月股票数范围": [int(ns.min()), int(ns.max())],
                      "结果": res.to_dict("records")}
        print(f"\n== 股票池 {uname}：{len(ns)} 个月（{ns.index[0].date()} 至 {ns.index[-1].date()}），每月 {int(ns.min())}–{int(ns.max())} 只（中位 {int(ns.median())}）")
        print(res[["信号", "全部IC", "全部t", "发现IC", "发现t", "验证IC", "验证t", "IC>0比例", "多空月均(净)", "多空t", "两期有效"]].to_string(index=False))
    if cover:
        out["B_时点标普500"]["覆盖率"] = {"说明": "当月标普 500 成分中在 data/kline 有数据且过滤后可用的比例（缺的多为已退市）",
                                     "中位": round(float(np.median(cover)), 3), "最低": round(float(np.min(cover)), 3)}
        print(f"\n时点标普覆盖率：中位 {np.median(cover):.1%}，最低 {np.min(cover):.1%}")
    nfile = len(glob.glob(os.path.join(ROOT, "data/kline/*.csv")))
    meta = {"说明": "西蒙斯模型 IC 第 3 次（💭 研究）：月末信号、次日开盘入场、下月末后开盘退出（不重叠）；截面等权超额；"
                    "Spearman IC，Newey–West t（滞后 3）；发现期 / 验证期按实际退出日隔离（2021-01-01）；两期同号且验证期 |t|≥2.58（p<0.01）才算有效；"
                    "多空 = 五分位 Q5−Q1，按换手扣单边 0.10%。数据单源 data/kline（Alpaca），无退市股票，有幸存者偏差。",
            "data_kline文件数": nfile, "区间": [str(dates[0].date()), str(dates[-1].date())], "股票池": out,
            "建议权重": {}}
    for uname, u in out.items():
        good = [r for r in u["结果"] if r["两期有效"] and r["验证IC"] > 0]
        meta["建议权重"][uname] = {r["信号"]: r["验证IC"] for r in good}
    os.makedirs(os.path.join(ROOT, "data/simons"), exist_ok=True)
    path = os.path.join(ROOT, f"data/simons/ic_v{os.getenv('IC_VERSION', '3')}.json")
    json.dump(meta, open(path, "w"), ensure_ascii=False, indent=1, default=float)
    print(f"\n写入 {os.path.relpath(path, ROOT)}")


if __name__ == "__main__":
    main()
