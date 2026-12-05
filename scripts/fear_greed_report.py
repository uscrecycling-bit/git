"""每日巴菲特式恐惧贪婪（v3，quant_lab/fear_greed.py）：标普 500 + 关注股 + 大盘 ETF。
输出 shared/恐惧贪婪.md（极度贪婪 / 极度恐惧名单、驱动分项）和 data/fear_greed/latest.csv。不构成投资建议。"""
import importlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'examples')]
import pandas as pd

from quant_lab import fear_greed as fg
from quant_lab import pro_model as pm, sixa
from quant_lab.data import load_fred

ETF = ["SPY", "QQQ", "IWM", "DIA", "SMH", "XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLU", "TQQQ"]


def main():
    uni = pm.load_universe()["yf"].tolist()
    wl = [ln.split("#")[0].strip().upper() for ln in (ROOT / "watchlist.txt").read_text(encoding="utf-8").splitlines()]
    tks = list(dict.fromkeys(ETF + [x for x in wl if x and x.replace(".", "").replace("-", "").isalnum()] + uni))
    st = (pd.Timestamp.today() - pd.Timedelta(days=365 * 4 + 30)).strftime("%Y-%m-%d")
    os.environ["PRICE_SOURCE"] = "alpaca"
    he = importlib.import_module("18_honest_eval")
    roster = he.load_members()
    names = set()
    if roster is not None and not roster.empty:
        i = max(0, roster.index.searchsorted(pd.Timestamp(st), side="right") - 1)
        names = set().union(*roster["set"].iloc[i:])
    px = pm.download_prices(sorted(set(tks) | names | {"IEF", "HYG", "LQD"}), st)
    now = pd.Timestamp.now(tz="America/New_York")
    cut = now.normalize().tz_localize(None) + (pd.Timedelta(days=1) if now.hour * 60 + now.minute >= 975 else pd.Timedelta(0))
    px = {k: frame.loc[frame.index < cut] for k, frame in px.items()}
    if "SPY" not in px["Close"]:
        raise SystemExit("缺少 Alpaca SIP SPY 日线")
    spy = px["Close"]["SPY"].dropna()
    rows = []
    for t in tks:
        if t not in px["Close"]:
            continue
        d = pd.DataFrame({"Close": px["Close"][t], "Volume": px["Volume"][t]}).dropna()
        d = d[d.index < cut]
        if len(d) < 300:
            continue
        op = ROOT / "data" / "options_hist" / f"{t}.csv"
        opt = pd.read_csv(op, index_col=0, parse_dates=True) if op.exists() else None
        comp = fg.components(d, opt, benchmark=spy)
        s = fg.score(comp)
        old = fg.score_v2(fg.components_v2(d, opt))
        if s.empty or pd.isna(s.iloc[-1]):
            continue
        x = float(s.iloc[-1])
        rows.append({"代码": t, "日期": d.index[-1], "分数": round(x, 1), "档位": fg.label(x),
                     "v2对照": round(float(old.iloc[-1]), 1) if pd.notna(old.iloc[-1]) else None,
                     "5日前": round(float(s.iloc[-6]), 1) if len(s) > 6 else None,
                     "20日涨跌": round(float(d["Close"].iloc[-1] / d["Close"].iloc[-21] - 1), 4),
                     "驱动": fg.drivers(comp.iloc[-1]), "类别": "ETF" if t in ETF else "关注股" if t in wl else "标普"})
    if not rows:
        raise SystemExit("Alpaca SIP 样本不足，恐惧贪婪未更新")
    df = pd.DataFrame(rows).sort_values("分数")
    out = ROOT / "data" / "fear_greed"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "latest.csv", index=False, encoding="utf-8")
    day = df["日期"].max()
    index = spy.index
    close = px["Close"].reindex(index=index, columns=sorted(names | {"SPY", "IEF", "HYG", "LQD"}))
    market_names = [t for t in close if t not in ("SPY", "IEF", "HYG", "LQD")]
    if market_names:
        dated = roster.copy()
        dated.index += pd.Timedelta(days=1)
        member_mask = importlib.import_module("43_breadth_market").member_mask
        members = member_mask(dated, index, market_names)
    else:
        members = pd.DataFrame(index=index)
    try:
        vix = load_fred("VIXCLS", st).reindex(index).shift(1)
    except Exception:
        vix = pd.Series(index=index, dtype=float)
    put_call = pd.Series(index=index, dtype=float)
    opt = ROOT / "data/options_feat/SPY.csv"
    if opt.is_file():
        observed = pd.read_csv(opt, index_col=0, parse_dates=True)["PC_量"].sort_index()
        put_call = observed.reindex(index.union(observed.index)).ffill(limit=7).reindex(index).shift(1)
    components = fg.market_components(close, px["Volume"], members, vix, put_call)
    latest = components.iloc[-1]
    score = fg.market_score(components).iloc[-1]
    market = {"as_of": index[-1], "status": "observation" if pd.notna(score) else "missing",
              "score": score, "coverage": int(latest.count()), "components": (latest * 100).to_dict(),
              "source": "CNN 七类框架的本地代理，Alpaca SIP / FRED VIX / SPY Put/Call"}
    sixa.write_json(out / "market_v3.json", market)


    def table(sub):
        return ["| 代码 | v3 | v2 对照 | 档位 | 5 天前 | 20 日涨跌 | 主要原因 |", "|---|---|---|---|---|---|---|"] + [
            f"| {r.代码} | {r.分数:.0f} | {r.v2对照 if pd.notna(r.v2对照) else '缺'} | {r.档位} | {'' if pd.isna(r['5日前']) else f'{r['5日前']:.0f}'} | {r['20日涨跌']:+.1%} | {r.驱动} |"
            for _, r in sub.iterrows()]

    L = [f"# 巴菲特式恐惧贪婪（v3，{day:%Y-%m-%d} 收盘）", "",
         "0 = 极度恐惧，100 = 极度贪婪；分项用过去三年均值与标准差归一后等权。≤10 极度恐惧、≤25 恐惧、≥75 贪婪、≥90 极度贪婪。",
         "这是**情绪温度计**，用来找出极端，不是买卖信号。算法见 `quant_lab/fear_greed.py`。", "",
         f"## 大盘七项（覆盖 {market['coverage']}/7）",
         f"综合 {score:.0f}" if pd.notna(score) else "综合缺数据",
         *[f"- {name} {value * 100:.0f}" if pd.notna(value) else f"- {name} 缺数据"
           for name, value in latest.items()], "",
         "## 大盘与行业 ETF", "", *table(df[df["类别"] == "ETF"].sort_values("分数", ascending=False)), "",
         f"## 🔥 极度贪婪（≥90，{(df['分数'] >= 90).sum()} 只）", "", *table(df[df["分数"] >= 90].sort_values("分数", ascending=False).head(40)), "",
         f"## 🥶 极度恐惧（≤10，{(df['分数'] <= 10).sum()} 只）", "", *table(df[df["分数"] <= 10].head(40)), "",
         "## 关注股", "", *table(df[df["类别"] == "关注股"].sort_values("分数", ascending=False)), "",
         f"全市场分布：极度贪婪 {(df['分数'] >= 90).mean():.0%}、贪婪 {((df['分数'] >= 75) & (df['分数'] < 90)).mean():.0%}、"
         f"中性 {((df['分数'] > 25) & (df['分数'] < 75)).mean():.0%}、恐惧 {((df['分数'] > 10) & (df['分数'] <= 25)).mean():.0%}、"
         f"极度恐惧 {(df['分数'] <= 10).mean():.0%}（{len(df)} 只）。不构成投资建议。"]
    (ROOT / "shared" / "恐惧贪婪.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:60]))


if __name__ == "__main__":
    main()
