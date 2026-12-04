"""每日巴菲特式恐惧贪婪（自研 v2，quant_lab/fear_greed.py）：标普 500 + 关注股 + 大盘 ETF。
输出 shared/恐惧贪婪.md（极度贪婪 / 极度恐惧名单、驱动分项）和 data/fear_greed/latest.csv。不构成投资建议。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd

from quant_lab import fear_greed as fg
from quant_lab import pro_model as pm

ETF = ["SPY", "QQQ", "IWM", "DIA", "SMH", "XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLU", "TQQQ"]


def main():
    uni = pm.load_universe()["yf"].tolist()
    wl = [ln.split("#")[0].strip().upper() for ln in (ROOT / "watchlist.txt").read_text(encoding="utf-8").splitlines()]
    tks = list(dict.fromkeys(ETF + [x for x in wl if x and x.replace(".", "").replace("-", "").isalnum()] + uni))
    st = (pd.Timestamp.today() - pd.Timedelta(days=365 * 4 + 30)).strftime("%Y-%m-%d")
    px = pm.download_prices(tks, st)
    now = pd.Timestamp.now(tz="America/New_York")
    cut = now.normalize().tz_localize(None) + (pd.Timedelta(days=1) if now.hour * 60 + now.minute >= 975 else pd.Timedelta(0))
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
        comp = fg.components(d, opt)
        s = fg.score(comp)
        if s.dropna().empty:
            continue
        x = float(s.iloc[-1])
        rows.append({"代码": t, "日期": d.index[-1], "分数": round(x, 1), "档位": fg.label(x),
                     "5日前": round(float(s.iloc[-6]), 1) if len(s) > 6 else None,
                     "20日涨跌": round(float(d["Close"].iloc[-1] / d["Close"].iloc[-21] - 1), 4),
                     "驱动": fg.drivers(comp.iloc[-1]), "类别": "ETF" if t in ETF else "关注股" if t in wl else "标普"})
    df = pd.DataFrame(rows).sort_values("分数")
    out = ROOT / "data" / "fear_greed"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "latest.csv", index=False, encoding="utf-8")
    day = df["日期"].max()

    def table(sub):
        return ["| 代码 | 分数 | 档位 | 5 天前 | 20 日涨跌 | 主要原因 |", "|---|---|---|---|---|---|"] + [
            f"| {r.代码} | {r.分数:.0f} | {r.档位} | {'' if pd.isna(r['5日前']) else f'{r['5日前']:.0f}'} | {r['20日涨跌']:+.1%} | {r.驱动} |"
            for _, r in sub.iterrows()]

    L = [f"# 巴菲特式恐惧贪婪（自研 v2，{day:%Y-%m-%d} 收盘）", "",
         "0 = 极度恐惧，100 = 极度贪婪；每个分项都和这只股票自己过去 3 年比。≤10 极度恐惧、≤25 恐惧、≥75 贪婪、≥90 极度贪婪。",
         "这是**情绪温度计**，用来找出极端，不是买卖信号。算法见 `quant_lab/fear_greed.py`。", "",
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
