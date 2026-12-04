"""每日异常期权扫描（Alpaca 免费档，收盘后）：成交量 ≥1000 张、≥3 倍前一日未平仓量（或原来没有仓位）、成交额 ≥50 万美元。
输出 shared/异常期权.md、data/options_unusual/<日期>.csv（只含派生字段）、data/options_oi/<代码>.csv（每日未平仓汇总，积累 OI 历史）。
日线看不出主动买还是主动卖，只描述“新开了大量仓位”。状态：观察（未检验）。不构成投资建议。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd

from quant_lab import alpaca_options as ao
from quant_lab import signals as sg

CORE = ["SPY", "QQQ", "IWM", "TSLA", "NVDA", "META", "GOOGL", "AAPL", "MSFT", "AMZN", "AMD", "AVGO", "PLTR", "SMCI", "COIN", "MSTR"]


def tickers():
    wl = [ln.split("#")[0].strip().upper() for ln in (ROOT / "watchlist.txt").read_text(encoding="utf-8").splitlines()]
    try:
        wl += (ROOT / "shared" / "关注股.txt").read_text(encoding="utf-8").split()
    except FileNotFoundError:
        pass
    wl = [x.strip().upper() for x in wl if x.strip() and x.replace(".", "").replace("-", "").isalnum()]
    return list(dict.fromkeys(CORE + wl))


def main(tks):
    hits, ois = [], []
    for tk in tks:
        try:
            h, oi = ao.unusual(tk)
        except Exception as e:  # noqa: BLE001
            print(f"{tk} 失败：{e}", flush=True)
            continue
        if oi:
            ois.append(oi)
        if h is not None and len(h):
            hits.append(h)
        print(f"{tk}：异常 {0 if h is None else len(h)} 条", flush=True)
    if not ois:
        print("没有数据")
        return
    day = max(o["日期"] for o in ois)
    od = ROOT / "data" / "options_oi"
    od.mkdir(parents=True, exist_ok=True)
    for o in ois:
        p = od / f"{o['代码']}.csv"
        row = pd.DataFrame([o]).set_index("日期")
        old = pd.read_csv(p, index_col=0, parse_dates=True) if p.exists() else pd.DataFrame()
        pd.concat([old[old.index != row.index[0]] if len(old) else old, row]).sort_index().round(4).to_csv(p, encoding="utf-8")

    H = pd.concat(hits, ignore_index=True) if hits else pd.DataFrame()
    L = [f"# 异常期权（{day:%Y-%m-%d} 收盘，Alpaca 免费档）", "",
         "规则：剩余 >3 天的合约，当天成交 ≥1000 张，且 ≥3 倍前一日未平仓量（或原来没仓位），成交额 ≥50 万美元（指数 ETF ≥500 万）→ 有人新开了大仓位。",
         "**看不出是买方还是卖方**；虚值短期看涨大量新开 常被解读为看涨押注，但也可能是卖出备兑。状态：观察（未检验）。", ""]
    if H.empty:
        L.append("今天没有符合条件的异常期权。")
    else:
        H["方向"] = H["type"].map({"call": "看涨", "put": "看跌"})
        H["到期"] = H["expiration"].dt.strftime("%m-%d")
        out = H[["代码", "方向", "strike", "到期", "到期天数", "虚实", "量/仓", "金额"]].copy()
        out["金额"] = (out["金额"] / 1e6).round(2)
        out["虚实"] = (out["虚实"] * 100).round(1)
        out["量/仓"] = out["量/仓"].round(1)
        out = out.rename(columns={"strike": "行权价", "虚实": "虚值%", "金额": "成交额(百万$)"})
        ud = ROOT / "data" / "options_unusual"
        ud.mkdir(parents=True, exist_ok=True)
        out.to_csv(ud / f"{day:%Y-%m-%d}.csv", index=False, encoding="utf-8")
        g = out.groupby("代码").agg(看涨额=("成交额(百万$)", lambda s: s[out.loc[s.index, "方向"] == "看涨"].sum()),
                                   看跌额=("成交额(百万$)", lambda s: s[out.loc[s.index, "方向"] == "看跌"].sum()),
                                   条数=("方向", "size")).sort_values("条数", ascending=False)
        L += ["## 按股票汇总（百万美元）", "", "| 代码 | 看涨异常额 | 看跌异常额 | 条数 | 倾向 |", "|---|---|---|---|---|"]
        rows = []
        for tk, r in g.iterrows():
            lean = "偏多" if r["看涨额"] > 2 * r["看跌额"] else "偏空" if r["看跌额"] > 2 * r["看涨额"] else "分歧"
            L.append(f"| {tk} | {r['看涨额']:.1f} | {r['看跌额']:.1f} | {int(r['条数'])} | {lean} |")
            if lean != "分歧":
                rows.append({"代码": tk, "方向": "多" if lean == "偏多" else "空", "强度": 40, "止损": "", "状态": "观察"})
        sg.write("异常期权", rows, day)
        L += ["", "## 明细（成交额前 30）", "", "| 代码 | 方向 | 行权价 | 到期 | 剩余天 | 虚值% | 量/仓 | 成交额(百万$) |", "|---|---|---|---|---|---|---|---|"]
        for _, r in out.head(30).iterrows():
            L.append(f"| {r['代码']} | {r['方向']} | {r['行权价']:g} | {r['到期']} | {int(r['到期天数'])} | {r['虚值%']:+.1f} | {r['量/仓']} | {r['成交额(百万$)']:.2f} |")
    L += ["", "未平仓汇总每天写入 data/options_oi/，用来积累 Put/Call 未平仓历史。不构成投资建议。"]
    (ROOT / "shared" / "异常期权.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main([a.upper() for a in sys.argv[1:]] or tickers())
