"""K 线（蜡烛图）导出 + 形态识别 + 历史统计。

输出：
- data/kline/<代码>.csv   最近 160 个交易日 日 K（开高低收量），给图表用
- shared/K线形态.md       今日各标的出现的形态 + 每种形态的历史表现（观察，零票）

历史统计口径（统一公平标准）：形态在收盘确认 → 次日开盘入场 → 持有 5 / 20 个交易日收盘，
扣 0.10% 单边成本，与同标的同期全部日子的基准比较。样本是关注池 3 年，未分发现/验证期，只作观察。
不构成投资建议。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import os

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import bar_outliers as outliers  # noqa: E402

WATCH = ["SPY", "QQQ", "IWM", "DIA", "SMH", "XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC",
         "NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA", "AMD", "AVGO", "MU", "TSM", "PLTR", "COIN", "MSTR",
         "NFLX", "ORCL", "CRM", "VST", "CRWD", "PANW", "SNDK", "ADBE", "NOW", "UNH", "JPM", "XOM", "WMT", "HD", "KO", "PG",
         "CEG", "NRG", "TLN", "GEV", "OKLO", "SMR", "CCJ", "VRT", "ETN", "IONQ", "RGTI", "QBTS", "QUBT"]
COST = 0.001


def patterns(df: pd.DataFrame) -> pd.DataFrame:
    """每天是否出现各形态（只用当天及之前的 K 线）。"""
    o, h, l, c = df["Open"], df["High"], df["Low"], df["Close"]
    body = (c - o).abs()
    rng = (h - l).replace(0, np.nan)
    upper = h - pd.concat([o, c], axis=1).max(axis=1)
    lower = pd.concat([o, c], axis=1).min(axis=1) - l
    down5 = c < c.shift(5)            # 之前 5 天在跌
    up5 = c > c.shift(5)
    po, pc = o.shift(1), c.shift(1)
    pbody = (pc - po).abs()
    avg_body = body.rolling(20).mean()
    vol_up = df["Volume"] > df["Volume"].rolling(20).mean()
    p = pd.DataFrame(index=df.index)
    p["锤子线"] = down5 & (lower >= 2 * body) & (upper <= body) & (body / rng < 0.35)
    p["上吊线"] = up5 & (lower >= 2 * body) & (upper <= body) & (body / rng < 0.35)
    p["射击之星"] = up5 & (upper >= 2 * body) & (lower <= body) & (body / rng < 0.35)
    p["倒锤子"] = down5 & (upper >= 2 * body) & (lower <= body) & (body / rng < 0.35)
    p["看涨吞没"] = down5 & (pc < po) & (c > o) & (c >= po) & (o <= pc) & (body > pbody)
    p["看跌吞没"] = up5 & (pc > po) & (c < o) & (o >= pc) & (c <= po) & (body > pbody)
    p["十字星"] = body / rng < 0.1
    mid2 = (o.shift(2) + c.shift(2)) / 2
    small1 = (c.shift(1) - o.shift(1)).abs() < 0.3 * avg_body.shift(1)
    p["早晨之星"] = down5.shift(1, fill_value=False) & (c.shift(2) < o.shift(2)) & small1 & (c > o) & (c > mid2)
    p["黄昏之星"] = up5.shift(1, fill_value=False) & (c.shift(2) > o.shift(2)) & small1 & (c < o) & (c < mid2)
    p["刺透形态"] = down5 & (pc < po) & (o < pc) & (c > (po + pc) / 2) & (c < po)
    p["乌云盖顶"] = up5 & (pc > po) & (o > pc) & (c < (po + pc) / 2) & (c > po)
    blk = (c < o) & (body > 0.8 * avg_body)
    wht = (c > o) & (body > 0.8 * avg_body)
    # 布尔科夫斯基前 10 名里能用日 K 判断的
    p["三线打击-跌形"] = (blk.shift(3) & blk.shift(2) & blk.shift(1) & (c.shift(2) < c.shift(3)) & (c.shift(1) < c.shift(2))
                    & (o < c.shift(1)) & (c > o.shift(3)))
    p["三线打击-涨形"] = (wht.shift(3) & wht.shift(2) & wht.shift(1) & (c.shift(2) > c.shift(3)) & (c.shift(1) > c.shift(2))
                    & (o > c.shift(1)) & (c < o.shift(3)))
    p["三只乌鸦"] = (up5.shift(3, fill_value=False) & blk & blk.shift(1) & blk.shift(2) & (c < c.shift(1)) & (c.shift(1) < c.shift(2))
                 & (o < o.shift(1)) & (o > c.shift(1)) & ((c - l) < 0.25 * rng))
    p["三白兵"] = (down5.shift(3, fill_value=False) & wht & wht.shift(1) & wht.shift(2) & (c > c.shift(1)) & (c.shift(1) > c.shift(2))
                & (o > o.shift(1)) & (o < c.shift(1)) & ((h - c) < 0.25 * rng))
    doji1 = (body / rng < 0.1).shift(1, fill_value=False)
    p["看涨弃婴"] = down5.shift(1, fill_value=False) & doji1 & (h.shift(1) < l.shift(2)) & (h.shift(1) < l) & (c > o)
    p["看跌弃婴"] = up5.shift(1, fill_value=False) & doji1 & (l.shift(1) > h.shift(2)) & (l.shift(1) > h) & (c < o)
    p["两只跳空乌鸦"] = down5 & (h.shift(1) < l.shift(2)) & (c.shift(1) < o.shift(1)) & (c < o) & (c < c.shift(1))
    eng_up = (pc < po) & (c > o) & (c >= po) & (o <= pc)
    eng_dn = (pc > po) & (c < o) & (o >= pc) & (c <= po)
    p["外包三日上"] = eng_up.shift(1, fill_value=False) & (c > c.shift(1)) & down5.shift(2, fill_value=False)
    p["外包三日下"] = eng_dn.shift(1, fill_value=False) & (c < c.shift(1)) & up5.shift(2, fill_value=False)
    p["放量长阳"] = (c > o) & (body > 2 * avg_body) & vol_up
    p["放量长阴"] = (c < o) & (body > 2 * avg_body) & vol_up
    return p.fillna(False).astype(bool)


BULL = {"锤子线", "倒锤子", "看涨吞没", "早晨之星", "刺透形态", "放量长阳", "三线打击-涨形", "三白兵", "看涨弃婴", "外包三日上"}
# 每个形态占几根 K 线（定“形态高低点”用）
SPAN = {"早晨之星": 3, "黄昏之星": 3, "三只乌鸦": 3, "三白兵": 3, "看涨弃婴": 3, "看跌弃婴": 3, "两只跳空乌鸦": 3,
        "外包三日上": 3, "外包三日下": 3, "三线打击-跌形": 4, "三线打击-涨形": 4,
        "看涨吞没": 2, "看跌吞没": 2, "刺透形态": 2, "乌云盖顶": 2}
# 布尔科夫斯基实测方向与教科书相反的（thepatternsite / 《蜡烛图形态百科》）
BULKOWSKI = {"三线打击-跌形": +1, "三线打击-涨形": -1, "倒锤子": -1, "黄昏之星": -1, "三只乌鸦": -1,
             "看涨弃婴": +1, "两只跳空乌鸦": -1}


def context(df: pd.DataFrame) -> pd.DataFrame:
    """尼森式语境：趋势、关键价位（60 日高低点 / 50 日线 3% 内）、放量。只用当天及之前数据。"""
    c, h, l = df["Close"], df["High"], df["Low"]
    lo60, hi60, ma50 = l.rolling(60).min(), h.rolling(60).max(), c.rolling(50).mean()
    x = pd.DataFrame(index=df.index)
    x["近支撑"] = (l <= lo60 * 1.03) | ((l - ma50).abs() / ma50 < 0.03)
    x["近阻力"] = (h >= hi60 * 0.97) | ((h - ma50).abs() / ma50 < 0.03)
    x["放量"] = df["Volume"] >= df["Volume"].rolling(20).mean()
    x["明显放量"] = df["Volume"] >= 1.5 * df["Volume"].rolling(20).mean()
    ma200 = c.rolling(200).mean()
    d = c.diff()
    rsi = 100 - 100 / (1 + d.clip(lower=0).ewm(alpha=1 / 14).mean() / (-d.clip(upper=0)).ewm(alpha=1 / 14).mean())
    ret20 = c / c.shift(20) - 1
    # 趋势：看涨形态要顺大趋势（200 日线上）或超跌之后（RSI<30 或 20 日跌 >10%）；看跌反之
    x["趋势利多"] = (c > ma200) | (rsi < 30) | (ret20 < -0.10)
    x["趋势利空"] = (c < ma200) | (rsi > 70) | (ret20 > 0.10)
    return x


def breakout(df: pd.DataFrame, hit: pd.Series, span: int, look: int = 5) -> pd.DataFrame:
    """布尔科夫斯基式确认：形态后 look 天内第一次收盘突破形态最高点（向上）或跌破最低点（向下）。
    返回每个形态的 突破方向(+1/-1/0)、突破日序号。"""
    hi = df["High"].rolling(span).max().to_numpy()
    lo = df["Low"].rolling(span).min().to_numpy()
    c = df["Close"].to_numpy()
    out = []
    for i in np.flatnonzero(hit.to_numpy()):
        d, at = 0, None
        for j in range(i + 1, min(i + 1 + look, len(c))):
            if c[j] > hi[i]:
                d, at = 1, j
                break
            if c[j] < lo[i]:
                d, at = -1, j
                break
        out.append((i, d, at))
    return pd.DataFrame(out, columns=["i", "方向", "突破日"])


def forward(df: pd.DataFrame, n: int) -> pd.Series:
    """收盘确认 → 次日开盘入场 → 第 n 个交易日收盘，扣双边成本。"""
    entry = df["Open"].shift(-1)
    exit_ = df["Close"].shift(-n)
    return exit_ / entry - 1 - 2 * COST


def evaluate(df: pd.DataFrame, sym: str) -> list[dict]:
    """三种用法，都是收盘确认 → 次日开盘入场 → 持有 10 个交易日（布尔科夫斯基用 10 天），扣双边成本：
    A 原始：形态一出现就做；
    B 布氏确认：等 5 天内收盘突破形态高 / 低点，按突破方向做（突破日次日开盘入场）；
    C 尼森语境：形态 + 位置（看涨在支撑、看跌在阻力）+ 放量 + 次日收盘朝形态方向确认。"""
    p, x = patterns(df), context(df)
    o, c = df["Open"].to_numpy(), df["Close"].to_numpy()
    n = len(c)

    def ret(i, d, k=10):  # 第 i 天收盘确认，i+1 开盘入场，i+k 收盘出场
        if i + k >= n:
            return None
        return d * (c[i + k] / o[i + 1] - 1) - 2 * COST
    base = np.nanmean([c[i + 10] / o[i + 1] - 1 for i in range(n - 10)])
    rows = []
    for name in p.columns:
        hit = p[name]
        theory = 1 if name in BULL else 0 if name == "十字星" else -1
        if theory == 0:
            continue
        for i in np.flatnonzero(hit.to_numpy()):
            rows.append({"形态": name, "代码": sym, "版本": "A 原始", "方向": theory, "收益": ret(i, theory), "基准": base})
        bo = breakout(df, hit, SPAN.get(name, 1))
        for _, r in bo.iterrows():
            rows.append({"形态": name, "代码": sym, "版本": "B 布氏确认", "方向": int(r["方向"]),
                         "收益": ret(int(r["突破日"]), int(r["方向"])) if r["方向"] else None, "基准": base,
                         "按理论方向突破": int(r["方向"]) == theory})
        place = x["近支撑"] if theory > 0 else x["近阻力"]
        ok = hit & place & x["放量"]
        for i in np.flatnonzero(ok.to_numpy()):
            if i + 1 < n and theory * (c[i + 1] - c[i]) > 0:
                rows.append({"形态": name, "代码": sym, "版本": "C 尼森语境", "方向": theory, "收益": ret(i + 1, theory), "基准": base})
        trend = x["趋势利多"] if theory > 0 else x["趋势利空"]
        ok4 = hit & place & trend & x["明显放量"]
        for i in np.flatnonzero(ok4.to_numpy()):
            if i + 1 < n and theory * (c[i + 1] - c[i]) > 0:
                rows.append({"形态": name, "代码": sym, "版本": "D 四条件", "方向": theory, "收益": ret(i + 1, theory), "基准": base})
    return rows


def export_flow_universe(end):
    """把主力资金名单（约 160 只）+ 标普 500 全部成分的 Alpaca 复权日 K 存进 data/kline（2016 年起全部；用户 2026-12-05：关键是训练数据和回测），
    让没有 Alpaca 钥匙的 AI（Muse / Codex 云端）检验时和资金数据用同一个来源，不用雅虎。"""
    import flow_backfill as fb
    names = [t for t in fb.default_tickers()]
    # 扩大到标普 500 全部成分（用户 2026-12-05：才 157 只太少）；data/sector_map.csv 存着当前成分（雅虎格式 BRK-B → Alpaca BRK.B）
    sm = ROOT / "data/sector_map.csv"
    if sm.is_file():
        names += [str(t).replace("-", ".") for t in pd.read_csv(sm)["代码"] if str(t).replace("-", ".") not in names]
    # 再加“最活跃”的美股（用户 2026-12-05：继续把股票接多一点）：Alpaca 全部普通股按近 20 日成交额排名，取前 LIQUID_TOP 只
    try:
        top_n = int(os.getenv("LIQUID_TOP", "3000"))  # 2026-12-15 用户“继续增加股票”：800 → 1500 → 3000
        a = ad.assets()["symbol"].tolist()
        recent = end - pd.Timedelta(days=35)
        dv = {}
        for i in range(0, len(a), 200):
            try:
                got = ad.bars(a[i:i + 200], recent.to_pydatetime(), end.to_pydatetime(), adjustment="all")
            except Exception:  # noqa: BLE001
                continue
            for sym, df in got.items():
                if df is not None and len(df) >= 10 and float(df["Close"].iloc[-1]) >= 5:
                    dv[sym] = float((df["Close"] * df["Volume"]).tail(20).median())
        liquid = sorted(dv, key=dv.get, reverse=True)[:top_n]
        pd.DataFrame({"代码": [t.replace(".", "-") for t in liquid], "20日成交额中位": [round(dv[t]) for t in liquid]}).to_csv(
            ROOT / "data/universe_liquid.csv", index=False)
        names += [t for t in liquid if t not in names]
        print(f"最活跃股票 {len(liquid)} 只（成交额排名，股价 ≥5 美元）")
    except Exception as e:  # noqa: BLE001
        print(f"活跃股名单失败：{type(e).__name__}")
    names = list(dict.fromkeys(str(t).replace("-", ".") for t in names))      # Alpaca 写法是 BRK.B；文件名才用 BRK-B
    print(f"导出日 K：{len(names)} 只")
    out = ROOT / "data/kline"
    start = pd.Timestamp("2016-01-04", tz="UTC")
    fixes = outliers.load()
    failed = []
    todo = [names[i:i + 50] for i in range(0, len(names), 50)]
    while todo:
        part = todo.pop(0)
        try:
            got = ad.bars(part, start.to_pydatetime(), end.to_pydatetime(), adjustment="all")
        except Exception as e:  # noqa: BLE001
            why = getattr(getattr(e, "response", None), "status_code", "") or type(e).__name__
            if len(part) > 1:       # 一个 Alpaca 不认的代码会让整批 50 只报错：对半拆开，只丢真正有问题的那只
                todo += [part[:len(part) // 2], part[len(part) // 2:]]
            else:
                print(f"导出 {part[0]} 失败：{why}")
                failed.append(part[0])
            continue
        for sym, df in got.items():
            if df is None or len(df) < 20:
                continue
            df = df.copy()
            df.index = df.index.tz_localize(None).normalize() if df.index.tz is not None else df.index.normalize()
            df, new, unknown = outliers.clean(df, sym, fixes, outliers.fetch_minutes)
            fixes = outliers.save(fixes, new)
            for r in new:
                print(f"异常价改正：{r['代码']} {r['日期']} {r['字段']}")
            if unknown:
                print("异常价未核实：" + "；".join(unknown))
            df[["Open", "High", "Low", "Close", "Volume"]].round(4).to_csv(out / f"{sym.replace('.', '-')}.csv", index_label="日期")
    return failed


def main():
    end = pd.Timestamp(ad._default_end())
    start = pd.Timestamp("2016-01-04", tz="UTC")
    data = ad.bars(WATCH, start.to_pydatetime(), end.to_pydatetime(), adjustment="all")
    out = ROOT / "data/kline"
    out.mkdir(parents=True, exist_ok=True)
    rows, today = [], []
    fixes = outliers.load()
    for sym in WATCH:
        df = data.get(sym)
        if df is None or len(df) < 80:
            continue
        df = df.copy()
        df.index = df.index.tz_localize(None).normalize() if df.index.tz is not None else df.index.normalize()
        df, new, _ = outliers.clean(df, sym, fixes, outliers.fetch_minutes)
        fixes = outliers.save(fixes, new)
        df[["Open", "High", "Low", "Close", "Volume"]].tail(800).round(4).to_csv(out / f"{sym}.csv", index_label="日期")
        rows += evaluate(df, sym)
        last = patterns(df).iloc[-1]
        cx = context(df).iloc[-1]
        for name in last[last].index:
            where = "在支撑" if cx["近支撑"] else "在阻力" if cx["近阻力"] else "半空中"
            bull = name in BULL
            met = sum([bool(cx["近支撑"] if bull else cx["近阻力"]), bool(cx["趋势利多"] if bull else cx["趋势利空"]),
                       bool(cx["明显放量"])])
            where += f"（四条件已满足 {met}/3，等次日确认）"
            today.append((sym, name, df.index[-1].date(), df["Close"].iloc[-1], where, "放量" if cx["放量"] else "缩量"))
    r = pd.DataFrame(rows).dropna(subset=["收益"])
    r["超额"] = r["收益"] - r["方向"] * r["基准"]
    g = r.groupby(["形态", "版本"]).agg(次数=("收益", "size"), 平均=("收益", "mean"), 超额=("超额", "mean"),
                                       胜率=("收益", lambda v: (v > 0).mean())).reset_index()
    rev = pd.DataFrame(rows)
    rev = rev[rev["版本"] == "B 布氏确认"].groupby("形态")["按理论方向突破"].mean()
    day = max((t[2] for t in today), default=end.date())
    lines = [f"# K 线形态（蜡烛图）· {day} 收盘", "",
             f"样本：关注池 {len(WATCH)} 只，2016 年至今日 K（Alpaca，复权）。收盘确认 → 次日开盘入场 → 持有 10 个交易日，扣 0.10% 单边成本。",
             "**超额** = 按形态方向做的收益，减去同一只股票任意 10 天的平均（看跌形态按做空算）。只作观察，零票；没分发现/验证期，不构成投资建议。", "",
             "三种用法：**A 原始**（形态一出现就做）；**B 布氏确认**（布尔科夫斯基：等 5 天内收盘突破形态高点或跌破低点，按突破方向做）；",
             "**C 尼森语境**（尼森：看涨形态要在支撑、看跌形态要在阻力，当天放量，次日收盘朝形态方向确认）；",
             "**D 四条件**（① 位置：支撑/阻力 ② 趋势：顺 200 日线或超跌/超涨之后 ③ 明显放量 ≥1.5 倍 20 日均量 ④ 次日确认）。", "",
             "## 今天出现的形态", "", "| 代码 | 形态 | 收盘 | 位置 | 量 |", "|---|---|---|---|---|"]
    lines += [f"| {s_} | {n_} | {c_:.2f} | {w_} | {v_} |" for s_, n_, d_, c_, w_, v_ in today if d_ == day] or ["| — | 无 | — | — | — |"]
    lines += ["", "## 各形态三种用法对比（10 日）", "",
              "| 形态 | 理论 | 布氏实测 | 按理论方向突破率 | A 超额% (次数) | B 超额% (次数) | C 超额% (次数) | D 超额% (次数) | D 胜率 |",
              "|---|---|---|---|---|---|---|---|---|"]
    names = r.groupby("形态").size().sort_values(ascending=False).index
    for nm in names:
        def cell(v):
            q = g[(g["形态"] == nm) & (g["版本"] == v)]
            return (f"{q['超额'].iloc[0] * 100:+.2f} ({q['次数'].iloc[0]})", q["胜率"].iloc[0]) if len(q) else ("— (0)", np.nan)
        (a_, _), (b_, _), (c_, _), (d_, cw) = cell("A 原始"), cell("B 布氏确认"), cell("C 尼森语境"), cell("D 四条件")
        th = "涨" if nm in BULL else "跌"
        bk = {1: "涨", -1: "跌"}.get(BULKOWSKI.get(nm), th)
        lines.append(f"| {nm} | {th} | {bk} | {rev.get(nm, np.nan) * 100:.0f}% | {a_} | {b_} | {c_} | {d_} | "
                     f"{'' if np.isnan(cw) else f'{cw * 100:.0f}%'} |")
    tot = g.groupby("版本").apply(lambda q: pd.Series({"次数": q["次数"].sum(),
                                                      "超额": np.average(q["超额"], weights=q["次数"])}))
    lines += ["", "## 合计（所有形态加权）", "", "| 用法 | 次数 | 平均超额% |", "|---|---|---|"]
    lines += [f"| {k} | {int(v['次数'])} | {v['超额'] * 100:+.2f} |" for k, v in tot.iterrows()]
    lines += ["", "参考：尼森《日本蜡烛图技术》（语境与确认）；布尔科夫斯基 thepatternsite.com、《蜡烛图形态百科》（突破确认、实测方向）。"]
    (ROOT / "shared/K线形态.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    failed = export_flow_universe(end)
    print("\n".join(lines))
    if len(failed) >= 30:       # 少数退市或改名的代码属正常；成片失败要标红，不能显示成功（提交步骤照常保存已取到的）
        raise SystemExit(f"日 K 导出失败 {len(failed)} 只：{'、'.join(failed[:20])}")


if __name__ == "__main__":
    main()
