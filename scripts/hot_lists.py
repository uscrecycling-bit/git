"""热门 ETF 榜 + 十倍股榜（仿 W3Data 的 Top ETFs Today / Tenbagger Stocks），每个交易日收盘后生成。

- 热门 ETF：约 70 只常用 ETF（宽基、行业、杠杆、反向 / VIX、债券、商品、加密），按
  “20 日涨幅分位 + 20 日资金流（Chaikin 资金流 CMF）分位”各半排名（和 examples/34 的 W3Data 口径一致）。
  市场在高位时反向 / VIX 类冲进前 10 = 风险预警（#34 回测：预警本身无效，只展示）。
- 今日涨幅榜：股价 ≥5、成交额 ≥2000 万美元，按当日涨幅排，附量比（仿 W3Data Top Gainer Stocks Today）。
- 十倍股（W3Data 口径）：过去 6 年里，任意 2 年之内涨了 10 倍以上（排除单日涨超 5 倍的疑似代码重用、低点 <0.5 美元的仙股）；
  按到达十倍的时间新的在前。是“曾经涨过十倍”的名单，不是预测。💭 观察。
输出：shared/热门榜.md。数据：data/kline（Alpaca 派生）；ETF 缺的用 Alpaca 补（需要 APCA_* 密钥，Actions 里有）。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "shared" / "热门榜.md"
KLINE = ROOT / "data" / "kline"

INVERSE = ["SH", "PSQ", "DOG", "SDS", "QID", "SQQQ", "SPXU", "SOXS", "TZA", "VXX", "VIXY", "UVXY"]
ETFS = INVERSE + [
    "SPY", "VOO", "IVV", "QQQ", "IWM", "DIA", "VTI", "RSP",
    "XLK", "XLF", "XLV", "XLY", "XLP", "XLE", "XLI", "XLB", "XLU", "XLRE", "XLC",
    "SMH", "SOXX", "IGV", "XBI", "ITA", "KRE", "XHB", "TAN", "ARKK", "KWEB", "FXI", "EEM", "EFA", "EWJ", "INDA",
    "TQQQ", "SOXL", "UPRO", "TNA", "FNGU", "NVDL", "TSLL",
    "TLT", "IEF", "SHY", "HYG", "LQD", "TIP",
    "GLD", "SLV", "GDX", "USO", "UNG", "DBC", "URA",
    "IBIT", "ETHA", "BITO", "MSTY",
    "SCHD", "VIG", "MTUM", "QUAL", "USMV", "VLUE",
]
NAMES = {"SH": "反向标普", "PSQ": "反向纳指", "DOG": "反向道指", "SDS": "2倍反向标普", "QID": "2倍反向纳指",
         "SQQQ": "3倍反向纳指", "SPXU": "3倍反向标普", "SOXS": "3倍反向半导体", "TZA": "3倍反向小盘",
         "VXX": "VIX 短期", "VIXY": "VIX 短期", "UVXY": "1.5倍 VIX", "SPY": "标普 500", "VOO": "标普 500", "IVV": "标普 500",
         "QQQ": "纳指 100", "IWM": "罗素 2000", "DIA": "道指", "VTI": "全美股", "RSP": "标普等权", "XLK": "科技", "XLF": "金融",
         "XLV": "医疗", "XLY": "可选消费", "XLP": "必需消费", "XLE": "能源", "XLI": "工业", "XLB": "材料", "XLU": "公用事业",
         "XLRE": "地产", "XLC": "通信", "SMH": "半导体", "SOXX": "半导体", "IGV": "软件", "XBI": "生物科技", "ITA": "军工",
         "KRE": "地区银行", "XHB": "住宅建筑", "TAN": "太阳能", "ARKK": "ARK 创新", "KWEB": "中概互联", "FXI": "中国大盘",
         "EEM": "新兴市场", "EFA": "发达市场", "EWJ": "日本", "INDA": "印度", "TQQQ": "3倍纳指", "SOXL": "3倍半导体",
         "UPRO": "3倍标普", "TNA": "3倍小盘", "FNGU": "3倍 FANG+", "NVDL": "2倍英伟达", "TSLL": "2倍特斯拉",
         "TLT": "20 年美债", "IEF": "7–10 年美债", "SHY": "短债", "HYG": "高收益债", "LQD": "投资级债", "TIP": "通胀债",
         "GLD": "黄金", "SLV": "白银", "GDX": "金矿", "USO": "原油", "UNG": "天然气", "DBC": "商品", "URA": "铀",
         "IBIT": "比特币", "ETHA": "以太坊", "BITO": "比特币期货", "MSTY": "MSTR 备兑", "SCHD": "股息", "VIG": "股息增长",
         "MTUM": "动量因子", "QUAL": "质量因子", "USMV": "低波因子", "VLUE": "价值因子"}


BOARD = ROOT / "data" / "resonance_board.csv"


def load_board() -> pd.DataFrame:
    if not BOARD.exists():
        return pd.DataFrame()
    return pd.read_csv(BOARD).drop_duplicates("代码").set_index("代码")


def verdict(t: str, board: pd.DataFrame) -> str:
    """每只的结论，和 📋 今日清单同一口径：买入资格只来自 SQM（已验证价值因子 + 大盘闸门），再要技术确认（②上升、技术 ≥3）。"""
    if board.empty or t not in board.index:
        return "— 无数据"
    x = board.loc[t]
    sqm = str(x.get("统一结论", "") or "")
    stage = str(x.get("阶段", "") or "")
    tech = x.get("技术", np.nan)
    tech = float(tech) if pd.notna(tech) else np.nan
    stop = x.get("止损价", np.nan)
    stop_txt = f"，止损 {float(stop):.2f}" if pd.notna(stop) else ""
    if sqm.startswith("🟠"):
        return "🟠 减仓"
    if sqm.startswith("✅") and stage == "②上升" and tech >= 3:
        return f"✅ 可以买{stop_txt}"
    if sqm.startswith("✅"):
        return "🟡 SQM 入选，等技术确认"
    if stage == "④下跌":
        return "⛔ 下跌中，回避"
    if stage == "②上升" and tech >= 3:
        return "👀 强势，未入选 SQM，只观察"
    return "⏳ 等"


def load_kline(t: str) -> pd.DataFrame | None:
    f = KLINE / f"{t}.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f, index_col=0, parse_dates=True).sort_index()
    return d if len(d) >= 60 else None


def etf_frames() -> dict[str, pd.DataFrame]:
    frames = {t: d for t in ETFS if (d := load_kline(t)) is not None}
    missing = [t for t in ETFS if t not in frames]
    if missing and os.getenv("APCA_API_KEY_ID"):
        try:
            from quant_lab import alpaca_data as ad

            start = (pd.Timestamp.now() - pd.DateOffset(days=200)).strftime("%Y-%m-%d")
            for t, d in ad.bars(missing, start, timeframe="1Day", adjustment="all").items():
                if len(d) >= 60:
                    d = d.copy()
                    d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
                    frames[t] = d[["Open", "High", "Low", "Close", "Volume"]]
        except Exception as e:  # noqa: BLE001
            print("[热门榜] Alpaca 补 ETF 失败：", type(e).__name__)
    return frames


# ---------- 今日热门 ETF（W3Data 口径：当日涨幅 + 当日暗池资金流，全部美股 ETF）----------
# 用户 2026-12-05 贴了 W3Data 12-04 真实榜单：VXX、BUG、UVXY、DRAM、SNXX…… 列为 Price、PriceChg%、DarkPool MoneyFlow
# （Bullish 3M）、OptionIV、YTD%。按关注度排（见 today_etf_table），股票池 = Alpaca 全部美股 ETF。详见 shared/W3Data学习笔记.md。


def all_etfs() -> pd.DataFrame:
    import requests

    from quant_lab import alpaca_data as ad

    for base in ("https://api.alpaca.markets", "https://paper-api.alpaca.markets"):
        r = requests.get(f"{base}/v2/assets", params={"status": "active", "asset_class": "us_equity"}, headers=ad._headers(), timeout=60)
        if r.status_code == 200:
            d = pd.DataFrame(r.json())
            break
    else:
        raise RuntimeError(f"取不到 assets：{r.status_code}")
    d = d[d["tradable"] & d["exchange"].isin(["NYSE", "NASDAQ", "AMEX", "ARCA", "BATS"])]
    name = d["name"].fillna("").str.upper()
    etf = name.str.contains(r"\bETF\b|\bETN\b|PROSHARES|ISHARES|DIREXION|SPDR|INVESCO QQQ|\bFUND\b", regex=True)
    return d[etf & ~d["symbol"].str.contains(r"[^A-Z]", regex=True)][["symbol", "name"]].reset_index(drop=True)


def today_etf_table(bars: dict[str, pd.DataFrame], names: dict[str, str], dark: pd.DataFrame, top: int = 15) -> pd.DataFrame:
    """bars：{代码: 日线}；dark：popular.darkpool_signal 的输出（index=代码，含 偏离z、暗池方向、暗池买盘$）。"""
    rows = []
    for t, d in bars.items():
        c, v = d["Close"].dropna(), d["Volume"]
        if len(c) < 21 or c.iloc[-1] < 2:
            continue
        if float((c * v.reindex(c.index)).tail(20).median()) < 5e6:  # 日成交额中位数 ≥500 万美元，去掉冷门
            continue
        prev_year = c[c.index.year < c.index[-1].year]
        ytd = float(c.iloc[-1] / prev_year.iloc[-1] - 1) if len(prev_year) else np.nan
        rows.append({"代码": t, "名称": names.get(t, NAMES.get(t, "")), "收盘": float(c.iloc[-1]),
                     "1日": float(c.iloc[-1] / c.iloc[-2] - 1), "年内": ytd, "日期": c.index[-1]})
    x = pd.DataFrame(rows)
    if x.empty:
        return x
    x = x[x["日期"] == x["日期"].max()].set_index("代码")
    if not dark.empty:
        x = x.join(dark[["偏离z", "暗池方向", "暗池买盘$"]], how="left")
    else:
        x["偏离z"], x["暗池方向"], x["暗池买盘$"] = np.nan, "", np.nan
    # W3Data 真实榜单（12-04）显示按“关注度”排：SOXL −19.8% 排第 10、BIL +0.03% 但暗池 8.9M 排第 6，
    # 所以用 当日涨跌幅绝对值 分位 + 暗池卖空金额 分位 各半，而不是按涨幅。
    flow_rank = x["暗池买盘$"].rank(pct=True).fillna(0.5)
    x["热度分"] = 50 * x["1日"].abs().rank(pct=True) + 50 * flow_rank
    return x.sort_values(["热度分"], ascending=False).head(top).reset_index()


def today_etfs() -> pd.DataFrame:
    if not os.getenv("APCA_API_KEY_ID"):
        return pd.DataFrame()
    try:
        from quant_lab import alpaca_data as ad
        from quant_lab import popular as pp

        listing = all_etfs()
        names = dict(zip(listing["symbol"], listing["name"]))
        start = f"{pd.Timestamp.now().year - 1}-12-20"
        bars = {}
        syms = listing["symbol"].tolist()
        for i in range(0, len(syms), 200):
            try:
                for t, d in ad.bars(syms[i:i + 200], start, timeframe="1Day", adjustment="all").items():
                    d = d.copy()
                    d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
                    bars[t] = d
            except Exception as e:  # noqa: BLE001
                print("[热门榜] ETF 批次失败：", type(e).__name__)
        closes = pd.Series({t: float(d["Close"].iloc[-1]) for t, d in bars.items() if len(d)})
        dark = pp.darkpool_signal(pp.finra_history(21), closes)
        print(f"[热门榜] 今日 ETF：候选 {len(bars)} 只")
        return today_etf_table(bars, names, dark)
    except Exception as e:  # noqa: BLE001
        print("[热门榜] 今日 ETF 失败：", type(e).__name__, e)
        return pd.DataFrame()


def hot_etfs(frames: dict[str, pd.DataFrame], top: int = 15) -> pd.DataFrame:
    rows = []
    for t, d in frames.items():
        d = d.tail(120)
        h, l, c, v = d["High"], d["Low"], d["Close"], d["Volume"]
        if len(c) < 61:
            continue
        mfm = ((c - l) - (h - c)) / (h - l).replace(0, np.nan)
        cmf = float((mfm * v).tail(20).sum() / v.tail(20).sum()) if v.tail(20).sum() else np.nan
        rows.append({"代码": t, "名称": NAMES.get(t, ""), "收盘": float(c.iloc[-1]),
                     "1日": float(c.iloc[-1] / c.iloc[-2] - 1), "20日": float(c.iloc[-1] / c.iloc[-21] - 1),
                     "资金流CMF": cmf, "日期": c.index[-1]})
    x = pd.DataFrame(rows).dropna(subset=["20日", "资金流CMF"])
    if x.empty:
        return x
    x["热度分"] = 50 * x["20日"].rank(pct=True) + 50 * x["资金流CMF"].rank(pct=True)
    return x.sort_values(["热度分", "代码"], ascending=[False, True]).head(top).reset_index(drop=True)


def tenbaggers(top: int = 20) -> pd.DataFrame:
    """W3Data 口径：过去 6 年里，任意 2 年之内涨了 10 倍或以上（相对此前 2 年内最低收盘）。"""
    rows = []
    etf_set = set(ETFS)
    for f in KLINE.glob("*.csv"):
        t = f.stem
        if t in etf_set or t.startswith("^"):
            continue
        d = pd.read_csv(f, index_col=0, parse_dates=True).sort_index()
        c = d["Close"].dropna().tail(1512)  # 约 6 年
        if len(c) < 504 or c.iloc[-1] < 5:
            continue
        if float(c.pct_change().abs().max()) > 5.0:  # 单日涨超 5 倍多半是代码被重用 / 数据拼接
            continue
        low2y = c.rolling(504, min_periods=60).min()
        ratio = c / low2y.where(low2y >= 0.5)  # 2 年内低点 <0.5 美元的仙股不算
        if not np.isfinite(ratio.max()) or ratio.max() < 10:
            continue
        peak = ratio.idxmax()
        start = c.loc[:peak].tail(504).idxmin()
        ma200 = c.rolling(200).mean().iloc[-1]
        rows.append({"代码": t, "收盘": float(c.iloc[-1]), "倍数": float(ratio.max()), "起点": start, "到达": peak,
                     "1年": float(c.iloc[-1] / c.iloc[-253] - 1),
                     "离52周高点": float(c.iloc[-1] / c.tail(252).max() - 1),
                     "200日线": "上方" if c.iloc[-1] > ma200 else "下方"})
    x = pd.DataFrame(rows)
    return x.sort_values("到达", ascending=False).head(top).reset_index(drop=True) if not x.empty else x


def top_gainers(top: int = 15) -> pd.DataFrame:
    """今日涨幅榜：股价 ≥5、当日成交额 ≥2000 万美元的股票，按当日涨幅排。"""
    rows = []
    etf_set = set(ETFS)
    for f in KLINE.glob("*.csv"):
        t = f.stem
        if t in etf_set or t.startswith("^"):
            continue
        d = pd.read_csv(f, index_col=0, parse_dates=True).sort_index().tail(25)
        if len(d) < 21 or d["Close"].iloc[-1] < 5:
            continue
        dv = float(d["Close"].iloc[-1] * d["Volume"].iloc[-1])
        if dv < 2e7:
            continue
        rows.append({"代码": t, "收盘": float(d["Close"].iloc[-1]), "1日": float(d["Close"].iloc[-1] / d["Close"].iloc[-2] - 1),
                     "量比": float(d["Volume"].iloc[-1] / d["Volume"].iloc[-21:-1].mean()), "成交额": dv, "日期": d.index[-1]})
    x = pd.DataFrame(rows)
    if x.empty:
        return x
    x = x[x["日期"] == x["日期"].max()]
    return x.sort_values("1日", ascending=False).head(top).reset_index(drop=True)


def render(etf: pd.DataFrame, ten: pd.DataFrame, gain: pd.DataFrame | None = None, board: pd.DataFrame | None = None,
           today: pd.DataFrame | None = None) -> str:
    board = load_board() if board is None else board
    gain = pd.DataFrame() if gain is None else gain
    day = etf["日期"].max().date() if not etf.empty else pd.Timestamp.now().date()
    L = [f"# 🔥 热门榜 · {day}", "", "仿 W3Data 的 Top ETFs / Top Gainers / Tenbagger 榜，每个交易日收盘后更新。不构成投资建议。", "",
         "**结论怎么看**（和 📋 今日清单同一口径）：✅ 可以买 = SQM 入选（已验证价值因子 + 大盘闸门）且技术确认（②上升、技术 ≥3），附止损；"
         "🟡 = SQM 入选但技术还没确认；👀 = 走势强但没入选 SQM，只观察；⏳ 等；⛔ 下跌中回避；🟠 减仓。上榜本身不是买入理由。", ""]
    names = list(dict.fromkeys(list(etf.get("代码", [])) + list(gain.get("代码", []))))
    names += [t for t in (ten.get("代码", []) if not ten.empty else []) if t not in names]
    v = {t: verdict(t, board) for t in names}
    pick = lambda k: "、".join(t for t, x in v.items() if x.startswith(k)) or "无"  # noqa: E731
    L += [f"**今天一句话**：✅ 可以买 → {pick('✅')}；🟡 等技术确认 → {pick('🟡')}；🟠 减仓 → {pick('🟠')}。", ""]
    today = pd.DataFrame() if today is None else today
    L += ["## 📊 今日热门 ETF（仿 W3Data：当日涨跌幅度 + 暗池资金流，按关注度排，全部美股 ETF）", ""]
    if today.empty:
        L += ["今天没取到（需要 Alpaca 和 FINRA 数据，收盘后在 GitHub 上自动生成）。", ""]
    else:
        L += ["| # | 代码 | 名称 | 收盘 | 当日 | 暗池资金流 | 年内 | 结论 |", "|---:|---|---|---:|---:|---|---:|---|"]
        for i, r in today.iterrows():
            vix = any(k in str(r["名称"]).upper() for k in ("VIX", "VOLATILITY")) or r["代码"] in INVERSE
            flag = " ⚠️" if vix or "SHORT" in str(r["名称"]).upper() or "INVERSE" in str(r["名称"]).upper() or "BEAR" in str(r["名称"]).upper() else ""
            money = f"{r['暗池方向']} {r['暗池买盘$'] / 1e6:.1f}M" if pd.notna(r.get("暗池买盘$")) else "—"
            ytd = f"{r['年内']:+.1%}" if pd.notna(r["年内"]) else "—"
            L.append(f"| {i + 1} | {r['代码']}{flag} | {str(r['名称'])[:28]} | {r['收盘']:.2f} | {r['1日']:+.1%} | {money} | {ytd} | {verdict(r['代码'], board)} |")
        warn = [r["代码"] for _, r in today.head(10).iterrows() if any(k in str(r["名称"]).upper() for k in ("VIX", "VOLATILITY", "SHORT", "INVERSE", "BEAR")) or r["代码"] in INVERSE]
        L += ["", f"**风险预警**（W3Data 读法）：前 10 里反向 / VIX 类 → {'、'.join(warn) if warn else '无'}。"
                  "市场上涨或接近高点时出现才算预警；#34 回测预警本身无效，只作参考。", ""]
    L += ["## 📊 趋势热门 ETF（20 日涨幅 + 20 日资金流，约 70 只常用 ETF）", ""]
    if etf.empty:
        L += ["数据不足。", ""]
    else:
        L += ["| # | 代码 | 名称 | 收盘 | 1 日 | 20 日 | 资金流 | 结论 |", "|---:|---|---|---:|---:|---:|---:|---|"]
        for i, r in etf.iterrows():
            flag = " ⚠️" if r["代码"] in INVERSE else ""
            L.append(f"| {i + 1} | {r['代码']}{flag} | {r['名称']} | {r['收盘']:.2f} | {r['1日']:+.1%} | {r['20日']:+.1%} | {r['资金流CMF']:+.2f} | {verdict(r['代码'], board)} |")
        inv = [t for t in etf.head(10)["代码"] if t in INVERSE]
        L += ["", f"**风险预警**：前 10 里反向 / VIX 类 → {'、'.join(inv) if inv else '无'}。"
                  "（W3Data 读法：市场上涨或接近高点时它们上榜 = 风险信号；#34 回测无效，只作参考）", ""]
    gain = pd.DataFrame() if gain is None else gain
    L += ["## 📈 今日涨幅榜（股价 ≥5、成交额 ≥2000 万美元）", ""]
    if gain.empty:
        L += ["数据不足。", ""]
    else:
        L += ["| # | 代码 | 收盘 | 涨幅 | 量比 | 成交额 | 结论 |", "|---:|---|---:|---:|---:|---:|---|"]
        for i, r in gain.iterrows():
            L.append(f"| {i + 1} | {r['代码']} | {r['收盘']:.2f} | {r['1日']:+.1%} | {r['量比']:.1f} | {r['成交额'] / 1e6:,.0f}M | {verdict(r['代码'], board)} |")
        L += ["", "放量（量比 ≥2）的大涨更可能是机构行为；缩量大涨容易回吐。", ""]
    L += ["## 🚀 十倍股（W3Data 口径：过去 6 年里，2 年之内涨了 10 倍以上；按到达时间新的在前）", ""]
    if ten.empty:
        L += ["今天没有。", ""]
    else:
        L += ["| # | 代码 | 收盘 | 最大倍数 | 起点 → 到达 | 1 年 | 离 52 周高点 | 200 日线 | 结论 |", "|---:|---|---:|---:|---|---:|---:|---|---|"]
        for i, r in ten.iterrows():
            L.append(f"| {i + 1} | {r['代码']} | {r['收盘']:.2f} | {r['倍数']:.1f}× | {r['起点']:%Y-%m} → {r['到达']:%Y-%m} | {r['1年']:+.0%} | {r['离52周高点']:+.0%} | {r['200日线']} | {verdict(r['代码'], board)} |")
        L += ["", "已经涨了十倍的股票，波动通常很大；回踩支撑、趋势模板仍成立才考虑，止损照纪律。", ""]
    return "\n".join(L)


def main() -> int:
    etf = hot_etfs(etf_frames())
    ten = tenbaggers()
    gain = top_gainers()
    today = today_etfs()
    OUT.write_text(render(etf, ten, gain, today=today), encoding="utf-8")
    print(f"热门榜：ETF {len(etf)} 只，涨幅榜 {len(gain)} 只，十倍股 {len(ten)} 只 → {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
