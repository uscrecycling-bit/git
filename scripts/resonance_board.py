"""共振榜：技术 7 个指标共振 + 资金 + 情绪，像 W3Data 热门股那样一张表扫完全部股票。

（旧说明作废，现为技术 8 项：均线、RSI、MACD、趋势线、机构支撑阻力、成交量、相对强度、ADX）
技术 7 项（旧）：
  ① 收盘 vs 20 日线  ② 20 日线 vs 50 日线  ③ 收盘 vs 200 日线  ④ MACD 柱（正且放大 / 负且放大）
  ⑤ RSI14（50–70 多，30–50 且下行 空）  ⑥ 量价（近 10 天上涨日均量 vs 下跌日均量）  ⑦ 突破（收盘创 20 日新高 / 新低）
资金：近 5 天大单净买 ÷ 成交额（data/flow；没有数据就留空）
情绪：恐惧贪婪 v3（≤25 后回升 = 恐慌消退 多；≥75 = 贪婪 空）
共振：技术合计 ≥ +4 且 资金流入 且 情绪不贪婪 → 🟢；技术 ≤ −4 且 资金流出 → 🔴；其余按技术合计排序。
数据全部来自仓库（data/kline、data/flow，均为 Alpaca），💭 观察、未回测，零票。不构成投资建议。
"""
from __future__ import annotations

import sys
from pathlib import Path

import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import fear_greed as fg  # noqa: E402
from quant_lab import unified_model as um  # noqa: E402

K, F = ROOT / "data/kline", ROOT / "data/flow"


def inst_levels(d: pd.DataFrame, n: int = 60):
    """机构成本线：60 日低点起 VWAP、60 日高点起 VWAP、60 日成交密集价（POC）。"""
    x = d.tail(n)
    tp = (x["High"] + x["Low"] + x["Close"]) / 3
    vw = lambda since: float((tp.loc[since:] * x["Volume"].loc[since:]).sum() / x["Volume"].loc[since:].sum())  # noqa: E731
    bins = np.linspace(x["Low"].min(), x["High"].max(), 31)
    vol = pd.Series(x["Volume"].to_numpy(), index=pd.cut(tp, bins)).groupby(level=0, observed=False).sum()
    poc = float(vol.idxmax().mid) if vol.sum() > 0 else np.nan
    return {"低点成本": vw(x["Low"].idxmin()), "高点成本": vw(x["High"].idxmax()), "密集区": poc}


def adx(d: pd.DataFrame, n: int = 14):
    h, l, c = d["High"], d["Low"], d["Close"]
    up, dn = h.diff(), -l.diff()
    pdm = up.where((up > dn) & (up > 0), 0.0)
    ndm = dn.where((dn > up) & (dn > 0), 0.0)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / n, adjust=False).mean()
    pdi = 100 * pdm.ewm(alpha=1 / n, adjust=False).mean() / atr
    ndi = 100 * ndm.ewm(alpha=1 / n, adjust=False).mean() / atr
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean(), pdi, ndi


def tech(d: pd.DataFrame, spy: pd.Series):
    """技术 8 项（用户定）：均线、RSI、MACD、趋势线、机构支撑阻力、成交量、相对强度、ADX。各 +1 / 0 / −1。"""
    c, v = d["Close"], d["Volume"]
    last = float(c.iloc[-1])
    m20, m50, m200 = (c.rolling(n).mean().iloc[-1] for n in (20, 50, 200))
    ma = 1 if last > m20 > m50 and (np.isnan(m200) or last > m200) else -1 if last < m20 < m50 and (np.isnan(m200) or last < m200) else 0
    dl = c.diff()
    rsi = 100 - 100 / (1 + dl.clip(lower=0).ewm(alpha=1 / 14).mean() / (-dl.clip(upper=0)).ewm(alpha=1 / 14).mean())
    r = float(rsi.iloc[-1])
    rs_ = 1 if 50 <= r <= 75 else -1 if r < 45 else 0
    e12, e26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    h = (e12 - e26) - (e12 - e26).ewm(span=9, adjust=False).mean()
    macd = 1 if h.iloc[-1] > 0 and h.iloc[-1] >= h.iloc[-2] else -1 if h.iloc[-1] < 0 and h.iloc[-1] <= h.iloc[-2] else 0
    y = c.tail(40).to_numpy()  # 40 日回归趋势线：方向 + 价格在线上 / 线下
    k, b0 = np.polyfit(np.arange(len(y)), y, 1)
    fit = k * (len(y) - 1) + b0
    trend = 1 if k > 0 and last >= fit else -1 if k < 0 and last <= fit else 0
    lv = inst_levels(d)
    hi_cost, lo_cost, poc = lv["高点成本"], lv["低点成本"], lv["密集区"]
    inst = 1 if last > max(hi_cost, poc) else -1 if last < min(lo_cost, poc) else 0
    x = d.tail(10)
    upv = x["Volume"][x["Close"].diff() > 0].mean()
    dnv = x["Volume"][x["Close"].diff() <= 0].mean()
    vol = 0 if not (np.isfinite(upv) and np.isfinite(dnv)) else 1 if upv > dnv * 1.1 else -1 if dnv > upv * 1.1 else 0
    sp = spy.reindex(c.index).ffill()
    rel20 = last / c.iloc[-21] - sp.iloc[-1] / sp.iloc[-21]
    rel60 = last / c.iloc[-61] - sp.iloc[-1] / sp.iloc[-61] if len(c) > 61 else np.nan
    rel = 1 if rel20 > 0 and (np.isnan(rel60) or rel60 > 0) else -1 if rel20 < 0 and (np.isnan(rel60) or rel60 < 0) else 0
    a, pdi, ndi = adx(d)
    adx_ = 1 if a.iloc[-1] >= 25 and pdi.iloc[-1] > ndi.iloc[-1] else -1 if a.iloc[-1] >= 25 and ndi.iloc[-1] > pdi.iloc[-1] else 0
    items = {"均线": ma, "RSI": rs_, "MACD": macd, "趋势线": trend, "机构位": inst, "成交量": vol, "相对强度": rel, "ADX": adx_}
    below = [p for p in (lo_cost, hi_cost, poc, m50, m200) if np.isfinite(p) and p < last]
    above = [p for p in (lo_cost, hi_cost, poc, m50, m200) if np.isfinite(p) and p > last]
    extra = {"上200": bool(np.isfinite(m200) and last > m200), "RSI值": r, "ADX值": float(a.iloc[-1]), "相对20": rel20, "相对60": rel60,
             "支撑": max(below) if below else np.nan, "阻力": min(above) if above else np.nan}
    return sum(items.values()), [n for n, v_ in items.items() if v_ > 0], extra


SIF = ROOT / "data/short_interest/latest.csv"
SHORT = pd.read_csv(SIF).set_index("代码")["回补天数"] if SIF.is_file() else pd.Series(dtype=float)


GICS_ETF = {"Information Technology": "XLK", "Financials": "XLF", "Health Care": "XLV", "Consumer Discretionary": "XLY",
            "Consumer Staples": "XLP", "Energy": "XLE", "Industrials": "XLI", "Utilities": "XLU", "Materials": "XLB",
            "Real Estate": "XLRE", "Communication Services": "XLC"}
EXTRA_SECTOR = {"TSM": "SMH", "ARM": "SMH", "NVDA": "SMH", "AMD": "SMH", "AVGO": "SMH", "MU": "SMH", "QCOM": "SMH", "INTC": "SMH",
                "AMAT": "SMH", "LRCX": "SMH", "KLAC": "SMH", "MRVL": "SMH", "ON": "SMH", "TXN": "SMH", "SNDK": "SMH", "SMCI": "SMH",
                "COIN": "XLF", "HOOD": "XLF", "SOFI": "XLF", "MSTR": "XLK", "SHOP": "XLK", "SNOW": "XLK", "NET": "XLK", "ZS": "XLK",
                "DDOG": "XLK", "IONQ": "XLK", "RGTI": "XLK", "QBTS": "XLK", "QUBT": "XLK", "LAES": "XLK", "ARQQ": "XLK", "NBIS": "XLK",
                "APP": "XLK", "RDDT": "XLC", "BABA": "XLY", "PDD": "XLY", "NIO": "XLY", "RIVN": "XLY", "OKLO": "XLU", "SMR": "XLU",
                "NNE": "XLU", "CCJ": "XLE", "LEU": "XLE", "TLN": "XLU", "VST": "XLU", "CEG": "XLU", "NRG": "XLU", "GEV": "XLI",
                "VRT": "XLI", "ETN": "XLI", "PWR": "XLI", "BWXT": "XLI", "UBER": "XLI"}


def sector_map() -> dict:
    p = ROOT / "data/sector_map.csv"
    m = {}
    if p.is_file():
        m = pd.read_csv(p).set_index("代码")["行业ETF"].to_dict()
    else:
        try:
            from quant_lab import pro_model as pm
            u = pm.load_universe()
            m = {r["yf"]: GICS_ETF.get(r["sector"], "SPY") for _, r in u.iterrows()}
            pd.DataFrame({"代码": list(m), "行业ETF": list(m.values())}).to_csv(p, index=False)
        except Exception:  # noqa: BLE001
            m = {}
    m.update(EXTRA_SECTOR)  # 半导体等用更细的 SMH
    return m


EARN = ROOT / "data/earnings_calendar.csv"
EARNINGS = pd.read_csv(EARN).set_index("代码")["日期"].to_dict() if EARN.is_file() else {}


def stage(d: pd.DataFrame, *, history: bool = False):
    """温斯坦四阶段（30 周均线）：1 筑底、2 上升（只在这里买）、3 做顶、4 下跌（不碰）。
    规则（自己的话）：周收盘 vs 30 周线，30 周线近 5 周的斜率；均线走平（|斜率|<1.5%）时，
    看之前 26 周是涨还是跌来区分筑底和做顶。"""
    if history:
        # Historical mode applies this same production rule at each daily
        # close, treating the current week as an in-progress week. It exists
        # for causal research replay; the live scalar path below is unchanged.
        close = d["Close"].astype(float)
        weekly = close.groupby(close.index.to_period("W-FRI")).last()
        period = close.index.to_period("W-FRI")
        week_no = weekly.index.get_indexer(period)
        w = weekly.to_numpy(dtype=float)
        prefix = np.r_[0.0, np.cumsum(w)]
        current = close.to_numpy(dtype=float)
        avg = np.full(len(close), np.nan)
        previous_avg = np.full(len(close), np.nan)
        previous_price = np.full(len(close), np.nan)
        for i, wi in enumerate(week_no):
            if wi >= 35:
                avg[i] = (prefix[wi] - prefix[wi - 29] + current[i]) / 30
                previous_avg[i] = np.mean(w[wi - 34:wi - 4])
                previous_price[i] = w[wi - 26]
        slope = avg / previous_avg - 1
        trend = current / previous_price - 1
        above = current > avg
        flat = np.abs(slope) < .015
        code = np.select([flat & (trend > .10), flat & (trend < -.10), flat,
                          (slope > 0) & above, (slope < 0) & ~above],
                         [3, 1, np.where(above, 3, 1), 2, 4],
                         default=np.where(slope > 0, 3, 1))
        labels = np.array(["", "①筑底", "②上升", "③做顶", "④下跌"])
        return pd.Series(np.where(np.isfinite(slope), labels[code], ""), index=close.index)
    w = d["Close"].resample("W-FRI").last().dropna()
    if len(w) < 36:
        return ""
    ma = w.rolling(30).mean()
    slope = ma.iloc[-1] / ma.iloc[-6] - 1
    above = w.iloc[-1] > ma.iloc[-1]
    if abs(slope) < 0.015:
        prior = w.iloc[-1] / w.iloc[-27] - 1 if len(w) > 27 else 0
        if prior > 0.10:
            return "③做顶"
        if prior < -0.10:
            return "①筑底"
        return "③做顶" if above else "①筑底"
    return "②上升" if slope > 0 and above else "④下跌" if slope < 0 and not above else ("③做顶" if slope > 0 else "①筑底")


def five_methods(x) -> tuple[str, int]:
    """用户 2026-12-06 选的五大技术方法，各给一句结论，并数几项偏多（0–5）：
    道氏（趋势）· 威科夫（量价、吸筹派发）· 米勒维尼（趋势模板 / VCP 突破）· 欧奈尔（RS ≥80 龙头 + 放量突破）· 温斯坦（阶段）。"""
    g = lambda k: x.get(k, "") if isinstance(x.get(k, ""), str) else ""  # noqa: E731
    book, wy, dw, vc, st = g("书本"), g("威科夫"), g("道氏"), g("VCP"), g("阶段")
    rs = x.get("RS评级", np.nan)
    m = "模板" if "趋势模板" in book else ""
    m = "+".join([y for y in (m, vc) if y]) or "—"
    o = f"RS{int(rs)}" if pd.notna(rs) else "RS—"
    if "放量突破" in book:
        o += " 突破"
    parts = [f"道氏{dw or '—'}", f"威科夫{wy.split('（')[0] or '—'}", f"米勒维尼{m}", f"欧奈尔{o}", f"温斯坦{st or '—'}"]
    bull = sum([dw == "上升", any(k in wy for k in ("吸筹", "SOS", "LPS", "弹簧", "底部承接")),
                "趋势模板" in book or vc in ("VCP收缩", "VCP突破"), pd.notna(rs) and rs >= 80, st == "②上升"])
    return " · ".join(parts), int(bull)


def _swings(x: pd.Series, k: int = 5) -> tuple[list, list]:
    """摆动高低点（左右各 k 天里最高 / 最低）；只用已确认的点（最后 k 天不算）。"""
    v = x.to_numpy()
    hi, lo = [], []
    for i in range(k, len(v) - k):
        w = v[i - k:i + k + 1]
        if v[i] == w.max():
            hi.append((i, v[i]))
        elif v[i] == w.min():
            lo.append((i, v[i]))
    return hi, lo


def dow(d: pd.DataFrame, days: int = 180) -> str:
    """道氏理论（用户 2026-12-06 选的五大技术方法之一：判断趋势）。自己的话：
    看近 180 天收盘的摆动高低点——最近两个高点一个比一个高、两个低点也一个比一个高 = 上升趋势；
    都一个比一个低 = 下降趋势；其余 = 震荡。收盘跌破最近摆动低点（上升中）记“上升受损”，站上最近摆动高点（下降中）记“下降受损”。💭 观察"""
    c = d["Close"].tail(days)
    if len(c) < 60:
        return ""
    hi, lo = _swings(c)
    if len(hi) < 2 or len(lo) < 2:
        return "震荡"
    hh, hl = hi[-1][1] > hi[-2][1], lo[-1][1] > lo[-2][1]
    lh, ll = hi[-1][1] < hi[-2][1], lo[-1][1] < lo[-2][1]
    last = c.iloc[-1]
    if hh and hl:
        return "上升受损" if last < lo[-1][1] else "上升"
    if lh and ll:
        return "下降受损" if last > hi[-1][1] else "下降"
    return "震荡"


def vcp(d: pd.DataFrame) -> str:
    """米勒维尼 VCP（波动收缩形态，用户 2026-12-06：“米勒维尼——寻找突破机会”）。自己的话：
    前提在上升趋势（收盘 > 50 日 > 200 日线）；近 120 天里从摆动高点到之后低点的回调至少 2 次，而且一次比一次浅
    （每次 ≤ 上次 ×0.8），最后一次 ≤12%；近 10 天均量 < 50 日均量 ×0.8（量缩）。
    收盘在枢轴（最近摆动高点）下方 6% 以内 = “VCP收缩”；收盘突破枢轴且量 ≥1.4 倍 = “VCP突破”。💭 观察，Codex 任务 33 另做原法回测"""
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
    if len(c) < 200:
        return ""
    m50, m200 = c.rolling(50).mean().iloc[-1], c.rolling(200).mean().iloc[-1]
    if not (c.iloc[-1] > m50 > m200):
        return ""
    x = c.tail(120)
    hi, lo = _swings(x, 4)
    depths = []
    for i, (j, p) in enumerate(hi):
        nxt = hi[i + 1][0] if i + 1 < len(hi) else len(x)
        lows = [q for (m, q) in lo if j < m < nxt]
        if lows:
            depths.append(1 - min(lows) / p)
    if len(depths) < 2:
        return ""
    seq = depths[-3:]
    tight = all(seq[i] <= seq[i - 1] * 0.8 for i in range(1, len(seq))) and depths[-1] <= 0.12
    dry = v.tail(10).mean() < 0.8 * v.tail(50).mean()
    pivot = hi[-1][1]
    if tight and c.iloc[-1] > pivot and v.iloc[-1] >= 1.4 * v.iloc[-51:-1].mean():
        return "VCP突破"
    if tight and dry and pivot * 0.94 <= c.iloc[-1] <= pivot:
        return "VCP收缩"
    return ""


def book_signals(d: pd.DataFrame) -> list[str]:
    """书本规则（自己的话，💭 未回测）：
    墨菲 背离：近 20 日收盘创新高 / 新低，但 RSI14 没有同步创新高 / 新低。
    威科夫 弹簧 / 上冲回落：盘中跌破（突破）60 日区间下沿（上沿），收盘又回到区间内，且放量。
    角色互换 回抽：前 5–20 日收盘突破过 60 日高点，现在回到该价位 ±2% 并守住（阻力变支撑）；跌破同理。
    欧奈尔 8% 止损：距 20 日内高点已跌超 8%（持有者应止损）。"""
    out = []
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
    dl = c.diff()
    rsi = 100 - 100 / (1 + dl.clip(lower=0).ewm(alpha=1 / 14).mean() / (-dl.clip(upper=0)).ewm(alpha=1 / 14).mean())
    w_c, w_r = c.tail(40), rsi.tail(40)
    if c.iloc[-1] >= w_c.iloc[-20:].max() and c.iloc[-1] > w_c.iloc[:-5].max() and rsi.iloc[-1] < w_r.iloc[:-5].max() - 2:
        out.append("顶背离")
    if c.iloc[-1] <= w_c.iloc[-20:].min() and c.iloc[-1] < w_c.iloc[:-5].min() and rsi.iloc[-1] > w_r.iloc[:-5].min() + 2:
        out.append("底背离")
    lo60, hi60 = l.iloc[-61:-1].min(), h.iloc[-61:-1].max()
    vol_up = v.iloc[-1] >= 1.3 * v.tail(50).mean()
    if l.iloc[-1] < lo60 and c.iloc[-1] > lo60 and vol_up:
        out.append("弹簧")
    if h.iloc[-1] > hi60 and c.iloc[-1] < hi60 and vol_up:
        out.append("上冲回落")
    prior_hi = h.iloc[-80:-20].max()
    broke_up = (c.iloc[-20:-5] > prior_hi).any()
    if broke_up and abs(c.iloc[-1] / prior_hi - 1) <= 0.02 and c.iloc[-1] >= prior_hi * 0.99:
        out.append("回抽支撑")
    prior_lo = l.iloc[-80:-20].min()
    broke_dn = (c.iloc[-20:-5] < prior_lo).any()
    if broke_dn and abs(c.iloc[-1] / prior_lo - 1) <= 0.02 and c.iloc[-1] <= prior_lo * 1.01:
        out.append("反抽阻力")
    if c.iloc[-1] <= h.tail(20).max() * 0.92:
        out.append("跌超8%")
    # Elder 三重滤网：周线趋势（13 周 EMA 方向）+ 日线回调（2 日力度指数 < 0）→ 顺势回调买点；反之为反弹卖点
    w = c.resample("W-FRI").last().dropna()
    if len(w) > 15:
        e13 = w.ewm(span=13, adjust=False).mean()
        force2 = (c.diff() * v).ewm(span=2, adjust=False).mean()
        if e13.iloc[-1] > e13.iloc[-2] and force2.iloc[-1] < 0:
            out.append("三重滤网买")
        elif e13.iloc[-1] < e13.iloc[-2] and force2.iloc[-1] > 0:
            out.append("三重滤网卖")
    # 爱德华兹与迈吉 头肩顶 / 头肩底：近 80 日三个摆动高点（低点），中间最高（最低），两肩相差 ≤5%，
    # 收盘跌破（突破）两肩之间的颈线才算成立
    def swings(x, kind, wnd=4):
        arr = x.to_numpy()
        idx = []
        for i in range(wnd, len(arr) - wnd):
            seg = arr[i - wnd:i + wnd + 1]
            if (kind == "hi" and arr[i] == seg.max()) or (kind == "lo" and arr[i] == seg.min()):
                idx.append(i)
        return idx
    hh, ll = h.tail(80), l.tail(80)
    for kind, src, opp in (("顶", hh, ll), ("底", ll, hh)):
        pts = swings(src, "hi" if kind == "顶" else "lo")
        if len(pts) >= 3:
            a, b, e = pts[-3:]
            ls_, hd, rs = src.iloc[a], src.iloc[b], src.iloc[e]
            ok = (hd > max(ls_, rs) if kind == "顶" else hd < min(ls_, rs)) and abs(ls_ - rs) / ls_ <= 0.05
            if ok:
                neck = min(opp.iloc[a:b + 1].min(), opp.iloc[b:e + 1].min()) if kind == "顶" else \
                    max(opp.iloc[a:b + 1].max(), opp.iloc[b:e + 1].max())
                last = float(c.iloc[-1])
                if kind == "顶" and last < neck:
                    out.append("头肩顶跌破")
                elif kind == "底" and last > neck:
                    out.append("头肩底突破")
    # 布林格《布林线》 挤压：20 日布林带宽处于近 120 日最低 10%（波动收缩），之后收盘突破上轨 / 下轨
    mid = c.rolling(20).mean()
    sd = c.rolling(20).std()
    bw = (4 * sd / mid)
    if len(bw.dropna()) > 120:
        squeeze = bw.iloc[-6:-1].min() <= bw.tail(120).quantile(0.10)
        if squeeze and c.iloc[-1] > (mid + 2 * sd).iloc[-1]:
            out.append("布林挤压突破")
        elif squeeze and c.iloc[-1] < (mid - 2 * sd).iloc[-1]:
            out.append("布林挤压跌破")
        elif bw.iloc[-1] <= bw.tail(120).quantile(0.10):
            out.append("布林挤压中")
    # 海龟（唐奇安通道）：收盘突破前 55 日最高 / 跌破前 55 日最低
    if c.iloc[-1] > h.iloc[-56:-1].max():
        out.append("海龟55日突破")
    elif c.iloc[-1] < l.iloc[-56:-1].min():
        out.append("海龟55日跌破")
    # 达瓦斯箱体：近 20 日高低区间 ≤ 12%（箱体），收盘突破箱顶且放量
    box_hi, box_lo = h.iloc[-21:-1].max(), l.iloc[-21:-1].min()
    if (box_hi - box_lo) / box_lo <= 0.12 and c.iloc[-1] > box_hi and v.iloc[-1] >= 1.2 * v.iloc[-51:-1].mean():
        out.append("达瓦斯箱体突破")
    # 欧奈尔 放量突破：收盘创 50 日新高，且成交量 ≥ 50 日均量 1.4 倍
    if c.iloc[-1] > h.iloc[-51:-1].max() and v.iloc[-1] >= 1.4 * v.iloc[-51:-1].mean():
        out.append("放量突破")
    # Shannon 多周期一致：周线 10 周线向上且价格在上方 + 日线在 20 日线和 60 日 VWAP（从 60 日低点起）上方
    if len(w) > 12:
        w10 = w.rolling(10).mean()
        x = d.tail(60)
        tp = (x["High"] + x["Low"] + x["Close"]) / 3
        since = x["Low"].idxmin()
        avwap = float((tp.loc[since:] * x["Volume"].loc[since:]).sum() / x["Volume"].loc[since:].sum())
        m20 = c.rolling(20).mean().iloc[-1]
        if w.iloc[-1] > w10.iloc[-1] > w10.iloc[-2] and c.iloc[-1] > m20 and c.iloc[-1] > avwap:
            out.append("多周期一致多")
        elif w.iloc[-1] < w10.iloc[-1] < w10.iloc[-2] and c.iloc[-1] < m20 and c.iloc[-1] < avwap:
            out.append("多周期一致空")
    # 米勒维尼 趋势模板（7 条价格条件；第 8 条相对强度由强势股筛选负责）：
    # 价 > 50 > 150 > 200 日线；200 日线比 1 个月前高；比 52 周低点高 ≥30%；离 52 周高点 ≤25%
    if len(c) >= 252:
        m50, m150, m200 = (c.rolling(n).mean() for n in (50, 150, 200))
        lo52, hi52 = l.tail(252).min(), h.tail(252).max()
        if (c.iloc[-1] > m50.iloc[-1] > m150.iloc[-1] > m200.iloc[-1] and m200.iloc[-1] > m200.iloc[-22]
                and c.iloc[-1] >= 1.3 * lo52 and c.iloc[-1] >= 0.75 * hi52):
            out.append("趋势模板")
    return out


def bottom_check(d, mf, sd):
    """底部买入判断（用户 2026-12-05：把六七八个指标分析好，判断能不能买、还是等底）。💭 观察，进成绩单检验。
    前提：在底部区（离 60 日高点跌 ≥10%，或温斯坦 ①④ 阶段）。8 项：
    技术 6 项 = ① 止跌（近 5 日没创 20 日新低）② 站回 20 日线 ③ RSI 超卖后回升（20 日内 ≤35，现在 ≥45，或底背离）
    ④ MACD 金叉或柱子连升 3 天 ⑤ 恐慌放量（20 日内有放量 ≥2 倍的下跌日，或威科夫弹簧）⑥ 站上机构成本（60 日低点起的 VWAP）；
    ⑦ 资金：5 日大单净买 > 0.5% ⑧ 情绪：恐慌消退。
    结论：技术 ≥4（含站回 20 日线）且资金、情绪都满足 → ✅ 可以买；技术 ≥4 且资金或情绪有一个 → 🟡 试探 1/3；否则 ⏳ 等底。止损 = 20 日最低 − 0.5 ATR，最多 8%。"""
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
    if len(c) < 80:
        return None
    dd = c.iloc[-1] / h.tail(60).max() - 1
    stg = stage(d)
    if dd > -0.10 and stg[:1] not in ("①", "④"):
        return None
    ok = {}
    ok["止跌"] = l.tail(5).min() > l.iloc[-20:-5].min()
    m20 = c.rolling(20).mean()
    ok["站回20日线"] = c.iloc[-1] > m20.iloc[-1]
    dl = c.diff()
    rsi = 100 - 100 / (1 + dl.clip(lower=0).ewm(alpha=1 / 14).mean() / (-dl.clip(upper=0)).ewm(alpha=1 / 14).mean())
    bk = book_signals(d)
    ok["RSI回升"] = (rsi.tail(20).min() <= 35 and rsi.iloc[-1] >= 45) or "底背离" in bk
    macd = c.ewm(span=12).mean() - c.ewm(span=26).mean()
    hist = macd - macd.ewm(span=9).mean()
    ok["MACD转强"] = (hist.iloc[-1] > 0 >= hist.iloc[-2]) or bool((hist.diff().tail(3) > 0).all())
    vm = v.rolling(50).mean()
    ok["恐慌放量"] = bool(((c.diff() < 0) & (v >= 2 * vm)).tail(20).any()) or "弹簧" in bk
    x = d.tail(60)
    tp = (x["High"] + x["Low"] + x["Close"]) / 3
    since = x["Low"].idxmin()
    avwap = float((tp.loc[since:] * x["Volume"].loc[since:]).sum() / x["Volume"].loc[since:].sum())
    ok["站上机构成本"] = c.iloc[-1] > avwap
    ntech = sum(ok.values())
    mon, sen = mf is not None and mf > 0.005, sd > 0
    ok["资金流入"], ok["恐慌消退"] = mon, sen
    if ntech >= 4 and ok["站回20日线"] and mon and sen:
        verdict = "✅ 可以买"
    elif ntech >= 4 and (mon or sen):
        verdict = "🟡 试探 1/3"
    else:
        verdict = "⏳ 等底"
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    # 止损：20 日最低 − 0.5 ATR；但最多 8%（欧奈尔 / Elder），低点太远就用 8% 并缩小仓位
    stop = float(max(l.tail(20).min() - 0.5 * tr.tail(14).mean(), c.iloc[-1] * 0.92))
    return {"底部分": sum(ok.values()), "底部技术": ntech, "底部满足": "、".join(k for k, b in ok.items() if b),
            "底部缺": "、".join(k for k, b in ok.items() if not b), "底部结论": verdict, "底部止损": stop, "离60日高": float(dd)}


def updown_vol(d, n=20):
    """量价比：近 n 日上涨日成交量 ÷ 下跌日成交量（>1.2 吸筹、<0.8 派发）。"""
    x = d.tail(n + 1)
    ch = x["Close"].diff().iloc[1:]
    v = x["Volume"].iloc[1:]
    dn = v[ch < 0].sum()
    return float(v[ch > 0].sum() / dn) if dn > 0 else np.nan


def top_check(d, mf, sd, sc):
    """顶部 / 派发判断（用户 2026-12-05：底部与顶部，派送筹码，量价）。💭 观察，进成绩单检验。
    前提：在顶部区（离 60 日高点 ≤10%，或温斯坦 ②③ 阶段且离高点 ≤15%）。8 项：
    技术与量价 6 项 = ① 滞涨（近 5 日没创 20 日新高）② 跌破 20 日线 ③ RSI 超买后回落（20 日内 ≥70，现在 ≤55，或顶背离）
    ④ MACD 死叉或柱子连降 3 天 ⑤ 派发日 ≥4（欧奈尔：近 25 日下跌 ≥0.2% 且量比前一天大）
    ⑥ 放量滞涨（威科夫：量 ≥1.5 倍但收在当天区间下 1/3，或上冲回落）；⑦ 资金：5 日大单净卖 > 0.5% ⑧ 情绪：贪婪（≥75）或从贪婪回落。
    结论：技术 ≥4（含跌破 20 日线）且资金、情绪都满足 → 🔴 离场；技术 ≥4 且资金或情绪有一个 → 🟠 减仓 1/3；否则 持有。"""
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
    if len(c) < 80:
        return None
    dd = c.iloc[-1] / h.tail(60).max() - 1
    stg = stage(d)
    if not (dd >= -0.10 or (stg[:1] in ("②", "③") and dd >= -0.15)):
        return None
    ok = {}
    ok["滞涨"] = h.tail(5).max() < h.iloc[-20:-5].max()
    ok["跌破20日线"] = c.iloc[-1] < c.rolling(20).mean().iloc[-1]
    dl = c.diff()
    rsi = 100 - 100 / (1 + dl.clip(lower=0).ewm(alpha=1 / 14).mean() / (-dl.clip(upper=0)).ewm(alpha=1 / 14).mean())
    bk = book_signals(d)
    ok["RSI回落"] = (rsi.tail(20).max() >= 70 and rsi.iloc[-1] <= 55) or "顶背离" in bk
    macd = c.ewm(span=12).mean() - c.ewm(span=26).mean()
    hist = macd - macd.ewm(span=9).mean()
    ok["MACD转弱"] = (hist.iloc[-1] < 0 <= hist.iloc[-2]) or bool((hist.diff().tail(3) < 0).all())
    pct = c.pct_change()
    dist = int(((pct <= -0.002) & (v > v.shift())).tail(25).sum())
    ok["派发日≥4"] = dist >= 4
    rng = (h - l).replace(0, np.nan)
    churn = (v >= 1.5 * v.rolling(50).mean()) & ((c - l) / rng <= 1 / 3)
    ok["放量滞涨"] = bool(churn.tail(10).any()) or "上冲回落" in bk
    ntech = sum(ok.values())
    mon = mf is not None and mf < -0.005
    sen = sd < 0 or (sc is not None and sc >= 70)
    ok["资金流出"], ok["贪婪"] = mon, sen
    if ntech >= 4 and ok["跌破20日线"] and mon and sen:
        verdict = "🔴 离场"
    elif ntech >= 4 and (mon or sen):
        verdict = "🟠 减仓 1/3"
    else:
        verdict = "持有"
    return {"离60日高": float(dd), "顶部分": sum(ok.values()), "顶部技术": ntech, "派发日": dist, "顶部满足": "、".join(k for k, b in ok.items() if b),
            "顶部缺": "、".join(k for k, b in ok.items() if not b), "顶部结论": verdict}


def wyckoff(d):
    """威科夫阶段（简化，💭 观察）：近 60 日形成交易区间（高低差 ≤30%），看区间之前 60 日的趋势：
    之前下跌 → 吸筹区；之前上涨 → 派发区。区间里的事件（自己的话）：
    吸筹：SC 卖出高潮（区间低点附近放量 ≥2 倍大跌）→ 弹簧（跌破区间下沿又收回）→ SOS 强势信号（放量收在区间上沿上方）→ LPS 最后支撑（突破后回踩上沿守住）。
    派发：BC 买入高潮（区间高点附近放量 ≥2 倍大涨）→ UTAD 上冲回落（突破上沿又收回）→ SOW 弱势信号（放量收在区间下沿下方）→ LPSY 最后供应（跌破后反抽下沿失败）。"""
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
    if len(c) < 130:
        return ""
    rh, rl = h.iloc[-61:-1].max(), l.iloc[-61:-1].min()
    if rh / rl - 1 > 0.30:
        return ""
    before = c.iloc[-61] / c.iloc[-121] - 1
    vm = v.rolling(50).mean()
    pct = c.pct_change()
    w = d.tail(60)
    big = v.tail(60) >= 2 * vm.tail(60)
    ev = []
    if before <= -0.10:
        zone = "吸筹区"
        if (big & (pct.tail(60) <= -0.03) & (w["Low"] <= rl * 1.03)).any():
            ev.append("SC")
        if ((w["Low"] < rl * 1.0001) & (w["Close"] > rl)).tail(10).any() and l.iloc[-1] > rl:
            ev.append("弹簧")
        if c.iloc[-1] > rh and v.iloc[-1] >= 1.3 * vm.iloc[-1]:
            ev.append("SOS")
        elif (c.iloc[-10:-1] > rh).any() and c.iloc[-1] >= rh * 0.98:
            ev.append("LPS")
    elif before >= 0.10:
        zone = "派发区"
        if (big & (pct.tail(60) >= 0.03) & (w["High"] >= rh * 0.97)).any():
            ev.append("BC")
        if ((w["High"] > rh * 0.9999) & (w["Close"] < rh)).tail(10).any() and h.iloc[-1] < rh:
            ev.append("UTAD")
        if c.iloc[-1] < rl and v.iloc[-1] >= 1.3 * vm.iloc[-1]:
            ev.append("SOW")
        elif (c.iloc[-10:-1] < rl).any() and c.iloc[-1] <= rl * 1.02:
            ev.append("LPSY")
    else:
        return ""
    return zone + ("·" + "→".join(ev) if ev else "")


def stock_type(c, n=252):
    """欧内斯特·陈《量化交易》：先分清股性。用近 1 年对数价格：
    Hurst 指数（<0.45 均值回归、>0.55 趋势、之间随机）+ 均值回归半衰期（Δp 对 p 回归，半衰期 = −ln2 / 斜率）。💭 观察"""
    c = pd.to_numeric(c.tail(n), errors="coerce")
    p = np.log(c[c > 0]).dropna()  # 缺值 / 非正价格会让 polyfit 不收敛，整张共振榜跟着停（2026-12-05 起）
    if len(p) < 120:
        return np.nan, np.nan, ""
    lags = range(2, 21)
    tau = [np.std(p.values[lag:] - p.values[:-lag]) for lag in lags]
    if not np.all(np.isfinite(tau)) or min(tau) <= 0:
        return np.nan, np.nan, ""
    try:
        hurst = float(np.polyfit(np.log(list(lags)), np.log(tau), 1)[0])
        dp, lagp = p.diff().iloc[1:].values, p.shift().iloc[1:].values
        beta = np.polyfit(lagp - lagp.mean(), dp, 1)[0]
    except (np.linalg.LinAlgError, ValueError):
        return np.nan, np.nan, ""
    hl = float(-np.log(2) / beta) if beta < 0 else np.inf
    kind = "回归型" if hurst < 0.45 else "趋势型" if hurst > 0.55 else "随机型"
    return hurst, hl, kind


def beta_vs(c, spy, n=252):
    x = pd.concat([c.pct_change(), spy.pct_change()], axis=1).dropna().tail(n)
    return float(x.cov().iloc[0, 1] / x.iloc[:, 1].var()) if len(x) > 120 else np.nan


def good_company_set():
    """选股池“基本面好”：优先用 W3 的“好公司”（便宜 + 盈利能力 + 应计质量，SEC 按申报日，每周五更新）；没有就退回价值前 20%。"""
    try:
        w = json.loads((ROOT / "data/w3data/latest.json").read_text(encoding="utf-8"))
        if w.get("好公司", {}).get("名单"):
            return set(w["好公司"]["名单"]), "好公司（便宜 + 盈利能力 + 应计质量）"
    except Exception:  # noqa: BLE001
        pass
    return value_set(), "价值前 20%"


def value_set():
    p = ROOT / "data/signals/价值因子.csv"
    if not p.is_file():
        return set()
    v = pd.read_csv(p, dtype={"日期": str})
    return set(v.loc[v["日期"] == v["日期"].max(), "代码"])


def rs_raw(c):
    if len(c) < 253:
        return np.nan
    ret = lambda n: c.iloc[-1] / c.iloc[-1 - n] - 1  # noqa: E731
    return float(0.4 * ret(63) + 0.2 * ret(126) + 0.2 * ret(189) + 0.2 * ret(252))


def market_status(d):
    """欧奈尔大盘状态（CAN SLIM 的 M，💭 观察）：
    派发日 = 下跌 ≥0.2% 且量比前一天大（25 日窗口；涨离当天收盘 6% 以上的旧派发日作废）。
    跟进日 = 从近期低点（40 日最低收盘）起，第 4 天或以后，指数涨 ≥1.25% 且量比前一天大，且之后没跌破那个低点。
    状态：有跟进日且派发日 <5 → 确认上升；派发日 ≥5 → 上升承压；离 60 日高点 ≥8% 且没有跟进日 → 调整中。"""
    c, v = d["Close"], d["Volume"]
    pct = c.pct_change()
    is_dist = (pct <= -0.002) & (v > v.shift())
    w = is_dist.tail(25)
    dist = int(sum(1 for i in w[w].index if c.iloc[-1] <= c.loc[i] * 1.06))
    tail = c.tail(40)
    lo_i = tail.idxmin()
    pos = list(c.index).index(lo_i)
    ftd = None
    for j in range(pos + 4, len(c)):
        if pct.iloc[j] >= 0.0125 and v.iloc[j] > v.iloc[j - 1] and c.iloc[j:].min() > c.loc[lo_i]:
            ftd = c.index[j]
            break
    off_hi = c.iloc[-1] / c.tail(60).max() - 1
    if ftd is not None and dist < 5:
        st = "确认上升"
    elif dist >= 5 and off_hi > -0.08:
        st = "上升承压"
    elif off_hi <= -0.08 and ftd is None:
        st = "调整中"
    elif ftd is not None:
        st = "上升承压"
    else:
        st = "上升承压" if dist >= 4 else "确认上升"
    days = len(c) - 1 - pos
    return {"状态": st, "派发日": dist, "低点": lo_i, "低点后天数": days, "跟进日": ftd, "离60日高": off_hi}


BREADTH_STALE_DAYS = 7  # 与 quant_lab/unified_model/gate.py 的 STALE_DAYS 一致（Muse 审核 R7）


def market_context(asof=None) -> dict:
    """6A 的大盘广度 + 情绪（巴菲特“别人恐惧我贪婪”）：
    标普 500 全成分广度（data/w3data/latest.json：站上 200 日比例、McClellan 振荡器、广度冲洗 🟡）+
    大盘恐惧贪婪 v3（data/fear_greed/market_v3.json，CNN 七类本地代理：动量、新高新低、涨跌成交量、Put/Call、波动、避险、高收益债）。"""
    out = {}
    try:
        wj = json.loads((ROOT / "data/w3data/latest.json").read_text(encoding="utf-8"))
        w = wj["广度"]
        out["广度日"] = str(wj.get("日期", ""))[:10]
        if asof is not None and (not out["广度日"] or (pd.Timestamp(asof) - pd.Timestamp(out["广度日"])).days > BREADTH_STALE_DAYS):
            raise ValueError("广度数据过期")  # 过期 → 当作缺失，闸门按“广度数据缺失 → 减半”
        out.update(上200=w.get("站上200日比例"), 振荡器=w.get("振荡器"), 振荡器5日前=w.get("5日前"), 广度判断=w.get("判断"), 冲洗=w.get("冲洗"))
    except Exception:  # noqa: BLE001
        pass
    try:
        fgm = json.loads((ROOT / "data/fear_greed/market_v3.json").read_text(encoding="utf-8"))
        if asof is not None and fgm.get("as_of") and (pd.Timestamp(asof) - pd.Timestamp(str(fgm["as_of"])[:10])).days > BREADTH_STALE_DAYS:
            raise ValueError("恐贪数据过期")
        sc = float(fgm["score"])
        out.update(恐贪=sc, 恐贪日=str(fgm.get("as_of", ""))[:10], 分项=fgm.get("components", {}))
        out["恐贪档"] = "极度恐惧" if sc <= 25 else "恐惧" if sc <= 45 else "中性" if sc < 55 else "贪婪" if sc < 75 else "极度贪婪"
    except Exception:  # noqa: BLE001
        pass
    return out


def market_lines(mc: dict) -> tuple[str, str]:
    """返回（广度一句，情绪一句）。"""
    if mc.get("上200") is not None:
        osc = mc.get("振荡器")
        b = (f"标普 500 站上 200 日线 {mc['上200']:.0%}（<40% 弱、>60% 健康），McClellan 振荡器 {osc:+.3f}"
             f"（5 日前 {mc.get('振荡器5日前', float('nan')):+.3f}，{'转强' if osc is not None and osc > mc.get('振荡器5日前', 0) else '转弱'}），"
             f"{'🟡 广度冲洗（恐慌抛售后常见反弹）' if mc.get('冲洗') else '没有广度冲洗'}")
    else:
        b = "标普广度：数据未到"
    if mc.get("恐贪") is not None:
        comp = mc.get("分项", {})
        ex = [k for k, v in comp.items() if v is not None and (v <= 15 or v >= 85)]
        e = (f"大盘恐惧贪婪 {mc['恐贪']:.0f}（{mc['恐贪档']}；巴菲特：别人恐惧我贪婪，≤25 后回升 = ✅ 恐慌消退买点，≥75 不追）"
             + (f"；极端分项：{'、'.join(f'{k} {comp[k]:.0f}' for k in ex)}" if ex else ""))
    else:
        e = "大盘恐惧贪婪：数据未到"
    return b, e


TREND_W = {"技术": 0.40, "资金": 0.30, "情绪": 0.15, "大盘": 0.15}  # 用户顺序：技术 > 资金 > 情绪；任务 26 以后按各信号历史 IC 改权重


def trend_score(x, mkt: float) -> tuple[float, dict]:
    """趋势总分 0–100（西蒙斯：多个信号合成一个分数；💭 观察，权重是先验，待任务 26 用历史 IC 校准）。
    每项先变成 −1…+1：
    技术 = 0.4×(8 指标/8) + 0.3×阶段（②+1、④−1、①③0）+ 0.15×趋势模板 + 0.15×(RS 评级−50)/50
    资金 = 0.6×大单（5 日净买 ÷ 成交额，±1.5% 封顶）+ 0.4×量价比（log2，±1 封顶）
    情绪 = 恐慌消退 +1、贪婪 −0.5、恐慌 −0.3、其他 0
    大盘 = mkt（确认上升 +1、上升承压 −0.3、调整中 −1，再加广度、流动性微调）
    分数 = 50 + 50 × 加权和；≥65 趋势向上、≤35 趋势向下、其他震荡。"""
    g = lambda k, d=None: d if k not in x or pd.isna(x[k]) or x[k] == "" else x[k]  # noqa: E731
    st = str(g("阶段", ""))
    tech = (0.4 * float(g("技术", 0)) / 8 + 0.3 * (1 if st.startswith("②") else -1 if st.startswith("④") else 0)
            + 0.15 * (1 if "趋势模板" in str(g("书本", "")) else 0) + 0.15 * (float(g("RS评级", 50)) - 50) / 50)
    mf = g("资金")
    ud = g("量价比")
    money_ = 0.6 * (float(np.clip(float(mf) / 0.015, -1, 1)) if mf is not None else 0) + 0.4 * (float(np.clip(np.log2(float(ud)), -1, 1)) if ud else 0)
    emo = str(g("情绪档", ""))
    senti = 1.0 if emo == "恐慌消退" else -0.5 if emo == "贪婪" else -0.3 if emo == "恐慌" else 0.0
    parts = {"技术": tech, "资金": money_, "情绪": senti, "大盘": mkt}
    total = sum(TREND_W[k] * v for k, v in parts.items())
    return round(50 + 50 * float(np.clip(total, -1, 1)), 1), {k: round(v, 2) for k, v in parts.items()}


# 西蒙斯：捕捉很多不同的信号，每天全部记下来（data/signal_matrix/日期.csv），攒够历史后按每个信号的真实预测力（IC）定权重。
# 方向：+1 = 数值越大越看多；−1 = 越大越看空。类别权重沿用用户顺序（技术 > 资金 > 情绪）。💭 观察
SIGNALS = {
    # 技术（趋势、位置、强弱）
    "8指标": ("技术", +1), "阶段分": ("技术", +1), "趋势模板": ("技术", +1), "RS评级": ("技术", +1), "相对20": ("技术", +1),
    "相对60": ("技术", +1), "离52周高": ("技术", +1), "ADX值": ("技术", +1), "书本多空": ("技术", +1),
    # 资金（主力、筹码）
    "大单5日": ("资金", +1), "量价比": ("资金", +1), "威科夫分": ("资金", +1), "派发日": ("资金", -1), "回补天数": ("资金", +1),
    # 情绪
    "恐贪": ("情绪", -1), "恐慌消退": ("情绪", +1),
    # 基本面
    "好公司": ("基本面", +1), "β": ("基本面", -1), "6A价值因子": ("基本面", +1), "低波动": ("基本面", +1),
    # 其他模型的结论也当信号（西蒙斯：一个统一模型吸收所有方法；用户 2026-12-05“西蒙斯集合了所有模型的方法”）
    "大道至简结论": ("模型", +1), "底部判断": ("模型", +1), "顶部判断": ("模型", -1),
}
CAT_W = {"技术": 0.35, "资金": 0.30, "情绪": 0.10, "基本面": 0.15, "模型": 0.10}
BULL = ("底背离", "弹簧", "回抽支撑", "三重滤网买", "头肩底突破", "布林挤压突破", "海龟55日突破", "达瓦斯箱体突破", "放量突破", "多周期一致多", "趋势模板")
BEAR = ("顶背离", "上冲回落", "反抽阻力", "跌超8%", "三重滤网卖", "头肩顶跌破", "布林挤压跌破", "海龟55日跌破", "多周期一致空")


def signal_matrix(r: pd.DataFrame, good: set) -> pd.DataFrame:
    """把每只股票的十几个原始信号整理成一张表（一行一只股票）。"""
    bk = r["书本"].fillna("")
    wy = r["威科夫"].fillna("")
    m = pd.DataFrame({
        "8指标": r["技术"], "阶段分": r["阶段"].fillna("").str[0].map({"②": 1, "①": 0.3, "③": -0.3, "④": -1}),
        "趋势模板": bk.str.contains("趋势模板").astype(float), "RS评级": r["RS评级"], "相对20": r["相对20"], "相对60": r["相对60"],
        "离52周高": r["离52周高"], "ADX值": r["ADX值"] * np.sign(r["相对20"].fillna(0)),
        "书本多空": bk.apply(lambda b: sum(k in b for k in BULL) - sum(k in b for k in BEAR)),
        "大单5日": r["资金"], "量价比": np.log2(r["量价比"].clip(lower=0.1)),
        "威科夫分": wy.apply(lambda w: (1 if any(k in w for k in ("SOS", "LPS", "弹簧", "底部承接")) else 0.5 if w.startswith("吸筹") else 0)
                          - (1 if any(k in w for k in ("SOW", "LPSY", "UTAD", "顶部出货")) else 0.5 if w.startswith("派发") else 0)),
        "派发日": r.get("派发日"), "回补天数": r["回补天数"],
        "恐贪": r["情绪"], "恐慌消退": (r["情绪档"] == "恐慌消退").astype(float),
        "好公司": r["代码"].isin(good).astype(float), "β": r["β"],
        "6A价值因子": r["代码"].isin(value_set()).astype(float),
        "低波动": -r["波动60"],  # 训练第 1 次 IC 最高（+0.21）
        "大道至简结论": r["结论"].fillna("").str[0].map({"✅": 1.0, "🟡": 0.5, "⏳": 0.0, "🟠": -0.5, "🔴": -1.0}) if "结论" in r else np.nan,
        "底部判断": r["底部结论"].fillna("").str[0].map({"✅": 1.0, "🟡": 0.5, "⏳": 0.1}).fillna(0) if "底部结论" in r else 0,
        "顶部判断": r["顶部结论"].fillna("").str[0].map({"🔴": 1.0, "🟠": 0.5}).fillna(0) if "顶部结论" in r else 0,
    })
    m.index = r["代码"]
    for obs_col, src_col in (
        ("大单1日_全部", "资金1日"),
        ("大单1日_去到期日", "资金1日_去到期日"),
        ("大单5日_去到期日", "资金_去到期日"),
        ("大单20日_全部", "资金20日"),
        ("大单20日_去到期日", "资金20日_去到期日"),
        ("大单60日_全部", "资金60日"),
        ("大单60日_去到期日", "资金60日_去到期日"),
    ):
        if src_col in r.columns:
            m[obs_col] = r[src_col].to_numpy()
    return m


def multi_signal_score(m: pd.DataFrame) -> pd.Series:
    """每个信号在全名单里排百分位（−1…+1，按方向翻转），类别内等权平均，类别间按 CAT_W 加权，得 0–100。"""
    z = pd.DataFrame(index=m.index)
    for k, (cat, sgn) in SIGNALS.items():
        if k in m and m[k].notna().sum() > 10:
            z[k] = (m[k].rank(pct=True) * 2 - 1) * sgn
    cats = {c: z[[k for k in z if SIGNALS[k][0] == c]].mean(axis=1) for c in CAT_W}
    tot = sum(CAT_W[c] * cats[c].fillna(0) for c in CAT_W)
    return (50 + 50 * tot).round(1)


# 西蒙斯 × 大师：每位大师 = 一个“小模型”，用他自己的信号打 0–100 分；再把六个小模型合成大师综合分（先等权，攒够历史后按 IC 定权重）。
MASTER_SIGNALS = {
    "欧奈尔": {"RS评级": +1, "离52周高": +1, "派发日": -1, "大单5日": +1},          # 龙头、接近新高、没有派发、机构在买
    "米勒维尼": {"趋势模板": +1, "阶段分": +1, "相对60": +1, "ADX值": +1},          # 第②阶段、趋势模板、相对强度、趋势强
    "威科夫": {"威科夫分": +1, "量价比": +1, "大单5日": +1, "书本多空": +1},        # 吸筹 / 派发、量价、主力、弹簧等
    "巴菲特": {"好公司": +1, "β": -1, "恐贪": -1},                              # 好公司、低波动、别人恐惧我贪婪
    "泰珀": {"恐慌消退": +1, "恐贪": -1, "大单5日": +1, "好公司": +1, "离52周高": -1},  # 大跌 + 恐慌 + 主力买 + 便宜
    "德鲁肯米勒": {"相对20": +1, "相对60": +1, "8指标": +1},                       # 个股部分：顺着资金和趋势重仓；大盘部分看流动性闸门
}


def master_scores(m: pd.DataFrame) -> pd.DataFrame:
    pr = {k: m[k].rank(pct=True) * 2 - 1 for k in m if m[k].notna().sum() > 10}
    out = {}
    for name, sig in MASTER_SIGNALS.items():
        cols = [pr[k] * s_ for k, s_ in sig.items() if k in pr]
        out[name] = (50 + 50 * pd.concat(cols, axis=1).mean(axis=1)).round(0) if cols else pd.Series(50, index=m.index)
    df = pd.DataFrame(out)
    df["大师综合"] = df.mean(axis=1).round(0)
    return df


def final_call(x, gate_state: str) -> str:
    """三合一最终结论（用户 2026-12-05：“三个模型能不能融合成一个”）：
    6A 管大盘闸门（欧奈尔状态 + 广度 + 流动性：调整中不开新仓）；大道至简管纪律（顶部先卖、五问、止损仓位）；
    西蒙斯管打分（多信号分已吸收 6A 价值因子和大道至简结论）。
    🔴 / 🟠：大道至简的顶部信号；✅ 买：西蒙斯 ≥60 且大道至简 ✅；🟡 试探：西蒙斯 ≥55 且大道至简 ✅ 或 🟡；
    ⏳ 等：其他；大盘调整中时 ✅ / 🟡 都改成 ⏳。三个模型照常各自记分，用来检验融合是否更好。💭 观察"""
    v, sc = str(x.get("结论", "")), float(x.get("多信号分", 50) if pd.notna(x.get("多信号分")) else 50)
    if v.startswith(("🔴", "🟠")):
        return v.split("（")[0]
    if gate_state == "调整中":
        return "⏳ 等"
    if v.startswith("✅") and sc >= 60:
        return "✅ 买"
    if v.startswith(("✅", "🟡")) and sc >= 55:
        return "🟡 试探 1/3"
    return "⏳ 等"


def market_factor(ms: dict, mc: dict, liq: str) -> float:
    base = {"确认上升": 1.0, "上升承压": -0.3, "调整中": -1.0}.get(ms.get("状态"), 0.0)
    b200 = mc.get("上200")
    adj = (0.2 if b200 and b200 > 0.6 else -0.2 if b200 and b200 < 0.4 else 0) + (0.2 if liq == "上升" else -0.2 if liq == "下降" else 0)
    return float(np.clip(base + adj, -1, 1))


def trend_word(sc: float) -> str:
    return "趋势向上" if sc >= 65 else "趋势向下" if sc <= 35 else "震荡"


MARKET_STATE = {"状态": None}  # main() 里填 SPY 欧奈尔状态，decide() 用来定仓位


def five_questions(x, market_state=None) -> dict:
    """整合模型（用户 2026-12-05：“这个模型需要整合”）。一只股票只走这一条线：
    顶部 / 派发先看（卖出优先）→ 五问 → 结论 + 计划（买点、止损、仓位）。
    Q1 大盘能做吗（欧奈尔 + 德鲁肯米勒）：确认上升 = 正常；上升承压 = 仓位减半；调整中 = 不开新仓
    Q2 在上升趋势里吗（米勒维尼 + 欧奈尔 + 温斯坦）：第②阶段且（趋势模板或技术 ≥+4），或底部判断 ✅ / 🟡（趋势刚开始）
    Q3 大户在买吗（主力大单 + 威科夫）：5 日大单 > +0.5%，或威科夫 SOS / LPS / 弹簧，或量价比 ≥1.2
    Q4 情绪不贪婪吗（巴菲特恐惧贪婪）：个股不贪婪（恐慌消退加分）
    Q5 最多亏多少（欧奈尔 / 索普）：止损 = 支撑下方 1%，最多 8%；仓位 = 1% 风险 ÷ 止损距离，单只 ≤10%，大盘承压减半
    结论：五问全是且趋势总分 ≥60 → ✅ 买；Q2 是、其余缺一个（或只是底部刚开始）→ 🟡 试探 1/3；Q2 否 → ⏳ 等；顶部 🔴 / 🟠 优先。
    主力 5 日大单净卖 >0.5% → Q3 直接为否。💭 观察"""
    g = lambda k, d=None: d if k not in x or pd.isna(x[k]) or x[k] == "" else x[k]  # noqa: E731
    ms = market_state or MARKET_STATE.get("状态") or "上升承压"
    close = float(g("收盘", np.nan))
    top, bottom = str(g("顶部结论", "")), str(g("底部结论", ""))
    stg, tech = str(g("阶段", "")), int(g("技术", 0))
    q1 = ms != "调整中"
    q2 = (stg.startswith("②") and ("趋势模板" in str(g("书本", "")) or tech >= 4)) or bottom.startswith(("✅", "🟡"))
    mf, ud, wy = g("资金"), g("量价比"), str(g("威科夫", ""))
    out_flow = mf is not None and float(mf) < -0.005  # 主力在卖：一票否决（用户：主力资金第二重要）
    q3 = not out_flow and ((mf is not None and float(mf) > 0.005) or any(k in wy for k in ("SOS", "LPS", "弹簧"))
                           or (ud is not None and float(ud) >= 1.2 and not wy.startswith("派发")))
    q4 = str(g("情绪档", "")) != "贪婪"
    sup, bstop = g("支撑"), g("底部止损")
    stop = float(bstop) if bottom and bstop is not None else (float(sup) * 0.99 if sup is not None else close * 0.92)
    stop = max(stop, close * 0.92) if np.isfinite(close) else stop
    risk = (close - stop) / close if np.isfinite(close) and close > stop else 0.08
    size = min(0.01 / max(risk, 0.01), 0.10) * (0.5 if ms == "上升承压" else 1.0)
    if top.startswith("🔴"):
        v = "🔴 离场（顶部 / 派发齐全）"
    elif top.startswith("🟠"):
        v = "🟠 减仓 1/3（顶部 / 派发信号）"
    elif not q2:
        v = "⏳ 等（不在上升趋势）"
    elif not q1:
        v = "⏳ 等（大盘调整中，不开新仓）"
    elif q3 and q4 and float(g("趋势分", 60)) >= 60 and not (bottom.startswith("🟡") and not stg.startswith("②")):
        v = "✅ 买（五问全是）"
    elif q3 or q4 or str(g("情绪档", "")) == "恐慌消退":
        why = "大户还没买" if not q3 else "情绪贪婪" if not q4 else "底部刚开始" if not stg.startswith("②") else "趋势总分 <60"
        v = f"🟡 试探 1/3（{why}）"
    else:
        v = "⏳ 等（大户没买、情绪也不对）"
    return {"Q1大盘": q1, "Q2趋势": q2, "Q3大户": q3, "Q4情绪": q4, "止损价": round(stop, 2), "止损%": round(-risk, 3),
            "仓位%": round(size if v.startswith(("✅", "🟡")) else 0.0, 3) * (1 / 3 if v.startswith("🟡") else 1), "结论": v,
            "买点": g("阻力")}


def decide(x) -> str:
    """统一结论（共振榜和完整报告共用）= 整合模型 five_questions 的结论。"""
    return five_questions(x)["结论"]

def money(t: str):
    p = F / f"{t}.csv"
    if not p.is_file():
        return None
    f = pd.read_csv(p).tail(5)
    if len(f) < 5 or f["成交额"].sum() <= 0:
        return None
    return float(f["大单净买"].sum() / f["成交额"].sum())


def money_dual(t: str, *, sessions=None) -> dict:
    """返回 1/5/20/60 日大单净买双口径（全部 vs 去掉月度期权到期日，💭 观察）。"""
    from quant_lab.opex_calendar import flow_windows_dual

    empty = {
        "资金1日": np.nan, "资金1日_去到期日": np.nan,
        "资金_去到期日": np.nan,
        "资金20日": np.nan, "资金20日_去到期日": np.nan,
        "资金60日": np.nan, "资金60日_去到期日": np.nan,
        "大单1日$M": np.nan, "大单5日$M": np.nan, "大单20日$M": np.nan, "大单60日$M": np.nan,
        "大单1日_去到期日$M": np.nan, "大单5日_去到期日$M": np.nan,
        "大单20日_去到期日$M": np.nan, "大单60日_去到期日$M": np.nan,
        "当日到期日": False,
    }
    p = F / f"{t}.csv"
    if not p.is_file():
        return empty
    try:
        f = pd.read_csv(p)
    except Exception:  # noqa: BLE001
        return empty
    if f.empty or "大单净买" not in f.columns:
        return empty
    dual = flow_windows_dual(f, windows=(1, 5, 20, 60), sessions=sessions)
    da, de = dual["all"], dual["ex_opex"]
    to_m = lambda v: v / 1e6 if np.isfinite(v) else np.nan  # noqa: E731
    return {
        "资金1日": da[1]["ratio"], "资金1日_去到期日": de[1]["ratio"],
        "资金_去到期日": de[5]["ratio"],
        "资金20日": da[20]["ratio"], "资金20日_去到期日": de[20]["ratio"],
        "资金60日": da[60]["ratio"], "资金60日_去到期日": de[60]["ratio"],
        "大单1日$M": to_m(da[1]["big"]), "大单5日$M": to_m(da[5]["big"]),
        "大单20日$M": to_m(da[20]["big"]), "大单60日$M": to_m(da[60]["big"]),
        "大单1日_去到期日$M": to_m(de[1]["big"]), "大单5日_去到期日$M": to_m(de[5]["big"]),
        "大单20日_去到期日$M": to_m(de[20]["big"]), "大单60日_去到期日$M": to_m(de[60]["big"]),
        "当日到期日": bool(dual["is_opex_day"]),
    }


LATEST = ROOT / "data/fear_greed/latest.csv"
FG = pd.read_csv(LATEST).set_index("代码") if LATEST.is_file() else pd.DataFrame()


def mood(d, spy, t=None):
    if t in FG.index and "分数" in FG.columns:  # 每日报告已算好的 v3 分数优先（3 年历史）
        now, ago = float(FG.at[t, "分数"]), float(FG.at[t, "5日前"]) if "5日前" in FG.columns else np.nan
        if np.isfinite(ago) and ago <= 25 and now >= ago + 5:
            return now, 1, "恐慌消退"
        if now >= 75:
            return now, -1, "贪婪"
        return now, 0, "恐慌" if now <= 25 else "中性"
    try:
        s = fg.score(fg.components(d, benchmark=spy)).dropna()
    except Exception:  # noqa: BLE001
        return None, 0, ""
    if s.empty:
        return None, 0, ""
    now, low = float(s.iloc[-1]), float(s.tail(10).min())
    if low <= 25 and now >= low + 5:
        return now, 1, "恐慌消退"
    if now >= 75:
        return now, -1, "贪婪"
    return now, 0, "恐慌" if now <= 25 else "中性"


def load(p):
    d = pd.read_csv(p, index_col=0, parse_dates=True)
    return d if len(d) >= 60 else None


def main():
    spy = load(K / "SPY.csv")["Close"]
    smap = sector_map()
    today = pd.Timestamp(um.expected_completed_session())
    rows = []
    for p in sorted(K.glob("*.csv")):
        t = p.stem
        d = load(p)
        if d is None:
            continue
        ts, good, ex = tech(d, spy)
        stg = stage(d)
        book = book_signals(d)
        mf = money(t)
        mfd = money_dual(t, sessions=spy.index)
        sc, sd, sl = mood(d, spy, t)
        ms = 0 if mf is None else (1 if mf > 0.005 else -1 if mf < -0.005 else 0)
        etf = smap.get(t, "SPY")
        ep = K / f"{etf}.csv"
        rel_sec = np.nan
        if ep.is_file() and etf != t:
            e = pd.read_csv(ep, index_col=0, parse_dates=True)["Close"].reindex(d.index).ffill()
            if len(e.dropna()) > 21:
                rel_sec = float(d["Close"].iloc[-1] / d["Close"].iloc[-21] - e.iloc[-1] / e.iloc[-21])
        ed = EARNINGS.get(t)
        earn = bool(ed) and 0 <= (pd.Timestamp(ed) - today).days <= 5
        drop20 = float(d["Close"].iloc[-1] / d["Close"].iloc[-21] - 1)
        drop5 = float(d["Close"].iloc[-1] / d["Close"].iloc[-6] - 1)
        # 恐慌吸筹（用户 2026-12-05：大跌 + 极度恐慌 + 主力资金买入）：20 日跌 ≥15% 或 5 日跌 ≥10%，
        # 恐惧贪婪 ≤25，近 5 天大单净买 / 成交额 > +0.5%。💭 观察，进成绩单检验
        panic_buy = (drop20 <= -0.15 or drop5 <= -0.10) and sc is not None and sc <= 25 and mf is not None and mf > 0.005
        tag = "🟢 共振多" if ts >= 4 and ms > 0 and sd >= 0 else "🔴 共振空" if ts <= -4 and ms < 0 else \
            "🟡 技术多" if ts >= 4 else "🟠 技术空" if ts <= -4 else ""  # 8 项里净多 ≥4（约 6 多 2 空）
        rows.append({"代码": t, "price_as_of": pd.Timestamp(d.index[-1]).date().isoformat(), "收盘": float(d["Close"].iloc[-1]), "5日": float(d["Close"].iloc[-1] / d["Close"].iloc[-6] - 1),
                     "技术": ts, "多头指标": "、".join(good), "资金": mf, **mfd, "情绪": sc, "情绪档": sl, "共振": tag,
                     "回补天数": float(SHORT.get(t, np.nan)), "阶段": stg, "书本": "、".join(book + (["🔥恐慌吸筹"] if panic_buy else [])), "行业": etf, "相对行业20": rel_sec,
                     "财报": f"⚠️{str(ed)[5:]}" if earn else "", "排序": ts + 2 * ms + 2 * sd, **ex,
                     **(bottom_check(d, mf, sd) or {}), **(top_check(d, mf, sd, sc) or {}), "量价比": updown_vol(d), "威科夫": wyckoff(d),
                     "区间位置": float((d["Close"].iloc[-1] - d["Low"].iloc[-61:-1].min()) / max(d["High"].iloc[-61:-1].max() - d["Low"].iloc[-61:-1].min(), 1e-9)),
                     # 欧奈尔 RS 原始分：近 3 个月权重加倍（0.4×3月 + 0.2×6月 + 0.2×9月 + 0.2×12月），之后在全名单里排百分位
                     "道氏": dow(d), "VCP": vcp(d),
                     "RS原始": rs_raw(d["Close"]), "β": beta_vs(d["Close"], spy), "波动60": float(d["Close"].pct_change().tail(60).std()), **dict(zip(("Hurst", "半衰期", "股性"), stock_type(d["Close"]))), "离52周高": float(d["Close"].iloc[-1] / d["High"].tail(252).max() - 1)})
    r = pd.DataFrame(rows).sort_values(["排序", "技术"], ascending=False)
    r["RS评级"] = (r["RS原始"].rank(pct=True) * 99).round()
    r[["五大方法", "五大多头"]] = r.apply(five_methods, axis=1, result_type="expand")
    # 威科夫修正（用户 2026-12-05：TSLA 按威科夫是派发）：区间位置 + 主力大单比“之前是涨是跌”更能说明筹码去向。
    # 价格在区间上 1/3、主力 5 日净卖 >0.5%（或个股派发日 ≥5）→ 顶部出货（派发迹象）；在下 1/3、主力净买 >0.5% → 底部吸筹。
    top_sell = (r["区间位置"] >= 0.67) & ((r["资金"] < -0.005) | (r["派发日"].fillna(0) >= 5) & (r["资金"].fillna(0) <= 0))
    bot_buy = (r["区间位置"] <= 0.33) & (r["资金"] > 0.005)
    r.loc[top_sell, "威科夫"] = "派发迹象·顶部出货（价在区间上沿、主力在卖）"
    r.loc[bot_buy & ~r["威科夫"].fillna("").str.contains("SOS|LPS"), "威科夫"] = "吸筹迹象·底部承接（价在区间下沿、主力在买）"
    day = today.date().isoformat()
    m200 = spy.rolling(200).mean().iloc[-1]
    breadth = r["上200"].mean()
    L = [f"# 共振榜 · {day} 收盘（{len(r)} 只）", "",
         f"**大盘广度**：SPY {spy.iloc[-1]:.2f}，200 日线 {m200:.2f}（{'上方' if spy.iloc[-1] > m200 else '**下方，仓位减半**'}）；"
         f"名单里站上 200 日线 {breadth:.0%}。", "",
         "**欧奈尔大盘状态**（派发日 25 天内 ≥5 = 承压；跟进日 = 低点后第 4 天起放量涨 ≥1.25%，确认见底）：" + "；".join(
             f"{t} {m['状态']}（派发日 {m['派发日']}，低点 {pd.Timestamp(m['低点']):%m-%d} 后第 {m['低点后天数']} 天，"
             f"跟进日 {pd.Timestamp(m['跟进日']):%m-%d}）" if m["跟进日"] is not None else
             f"{t} {m['状态']}（派发日 {m['派发日']}，低点 {pd.Timestamp(m['低点']):%m-%d} 后第 {m['低点后天数']} 天，还没有跟进日）"
             for t, m in ((t, market_status(load(K / f"{t}.csv"))) for t in ("SPY", "QQQ"))), "",
         "技术 = 8 个指标共振（均线/RSI/MACD/趋势线/机构位/成交量/相对强度/ADX，−8 到 +8）；资金 = 近 5 天大单净买 ÷ 成交额（全部 / 去掉期权到期日）；情绪 = 恐惧贪婪 v3。"
         "🟢 技术 ≥+4 且资金流入且不贪婪；🔴 技术 ≤−4 且资金流出。💭 观察、未回测。", ""]
    box_at = 2  # “今日决定”放在标题下面，最后插入
    head = ["| 代码 | 阶段 | 收盘 | 5日 | 技术 | 资金（5日全/去到期） | 情绪 | 空头回补天数 | 支撑 / 阻力 | 书本信号 | 共振 |", "|---|---|---:|---:|---:|---:|---|---:|---|---|---|"]

    def _fmt_m(v):
        if pd.isna(v) or not np.isfinite(v):
            return "—"
        return f"{v/100:+.2f}亿" if abs(v) >= 100 else f"{v:+.0f}M"

    def line(x):
        mf_all = "—" if pd.isna(x["资金"]) else f"{x['资金']:+.1%}"
        mf_ex = x.get("资金_去到期日")
        mf = mf_all if pd.isna(mf_ex) else f"{mf_all} / {mf_ex:+.1%}"
        sc = "—" if pd.isna(x["情绪"]) else f"{x['情绪']:.0f} {x['情绪档']}"
        sr = f"{x['支撑']:.2f} / {x['阻力']:.2f}".replace("nan", "—")
        dc = "—" if pd.isna(x["回补天数"]) else f"{x['回补天数']:.1f}"
        nm = f"{x['代码']}{x['财报']}" + (f"（{x['行业']} {x['相对行业20']:+.0%}）" if pd.notna(x["相对行业20"]) else "")
        return f"| {nm} | {x['阶段']} | {x['收盘']:.2f} | {x['5日']:+.1%} | {int(x['技术']):+d} | {mf} | {sc} | {dc} | {sr} | {x['书本'] or ''} | {x['共振']} |"
    top, bot = r.head(20), r.tail(15).iloc[::-1]
    fx = ROOT / "focus.txt"
    focus = [ln.strip() for ln in fx.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")] if fx.is_file() else []
    fr = r.set_index("代码").reindex([f for f in focus if f in set(r["代码"])]).reset_index()
    if len(fr):
        L += ["**⭐ 重点关注**（SPX 用 SPY 代表）", ""] + head + [line(x) for _, x in fr.iterrows()] + [""]
        L += ["**重点关注 · 1/5/20/60 日大单净买（全部 vs 去掉月度期权到期日，💭 观察）**", "",
              "| 代码 | 1日（全 / 去到期） | 5日（全 / 去到期） | 20日（全 / 去到期） | 60日（全 / 去到期） |",
              "|---|---:|---:|---:|---:|"]
        for _, x in fr.iterrows():
            L.append(
                f"| {x['代码']} "
                f"| {_fmt_m(x.get('大单1日$M'))} / {_fmt_m(x.get('大单1日_去到期日$M'))} "
                f"| {_fmt_m(x.get('大单5日$M'))} / {_fmt_m(x.get('大单5日_去到期日$M'))} "
                f"| {_fmt_m(x.get('大单20日$M'))} / {_fmt_m(x.get('大单20日_去到期日$M'))} "
                f"| {_fmt_m(x.get('大单60日$M'))} / {_fmt_m(x.get('大单60日_去到期日$M'))} |"
            )
        L += [""]
        if "股性" in fr.columns:
            L += ["**股性**（欧内斯特·陈：Hurst <0.45 回归型 → 低买高卖；>0.55 趋势型 → 突破追随；半衰期 = 偏离后回到一半要几天）：" + "；".join(
                f"{x['代码']} {x['股性'] or '—'}（H {x['Hurst']:.2f}" + (f"，半衰期 {x['半衰期']:.0f} 天）" if np.isfinite(x["半衰期"]) and x["半衰期"] < 250 else "）")
                for _, x in fr.iterrows() if pd.notna(x.get("Hurst"))), ""]
        if "五大方法" in fr.columns:
            L += ["**五大技术方法**（用户 2026-12-06 选定：道氏判趋势 · 威科夫看量价吸筹派发 · 米勒维尼找突破 · 欧奈尔认强势股 · 温斯坦判阶段；“几项偏多”只是计数，💭 未回测）", "",
                  "| 代码 | 几项偏多 | 道氏 · 威科夫 · 米勒维尼 · 欧奈尔 · 温斯坦 |", "|---|---:|---|"]
            L += [f"| {x['代码']} | {int(x['五大多头'])}/5 | {x['五大方法']} |" for _, x in fr.iterrows()] + [""]
    strong = r[(r["相对20"] > 0) & (r["相对60"] > 0) & (r["技术"] >= 4) & (r["ADX值"] >= 20) & ~(r["相对行业20"] < 0)
               & (r["阶段"] == "②上升")].sort_values("相对60", ascending=False).head(15)
    # 🔻 底部判断：重点关注里在底部区的全部列出，其他只列 ✅ / 🟡
    if "底部结论" in r.columns:
        bz = r[r["底部结论"].notna()]
        bz = bz[bz["代码"].isin(focus) | bz["底部结论"].str.match("✅|🟡")].sort_values(["底部分", "底部技术"], ascending=False)
        L += ["**🔻 底部判断**（8 项：止跌、站回 20 日线、RSI 回升、MACD 转强、恐慌放量、站上机构成本 + 资金流入 + 恐慌消退；"
              "技术 ≥4（含站回 20 日线）且资金、情绪都有 → ✅ 可以买；技术 ≥4 且资金或情绪有一个 → 🟡 试探 1/3；否则 ⏳ 等底。止损最多 8%。💭 观察）", "",
              "| 代码 | 收盘 | 离60日高 | 得分 | 结论 | 威科夫 | 量价比 | 已满足 | 还缺 | 止损 |", "|---|---:|---:|---:|---|---|---:|---|---|---:|"]
        L += [f"| {x['代码']} | {x['收盘']:.2f} | {x['离60日高']:+.0%} | {int(x['底部分'])}/8 | {x['底部结论']} | {x['威科夫'] or '—'} | {x['量价比']:.2f} | {x['底部满足'] or '—'} | {x['底部缺'] or '—'} | {x['底部止损']:.2f} |"
              for _, x in bz.iterrows()] or ["| 今天没有 | | | | | | | |"]
        L += [""]
    if "顶部结论" in r.columns:
        tz = r[r["顶部结论"].notna()]
        tz = tz[tz["代码"].isin(focus) | tz["顶部结论"].str.match("🔴|🟠")].sort_values(["顶部分", "顶部技术"], ascending=False)
        L += ["**🔺 顶部 / 派发判断**（8 项：滞涨、跌破 20 日线、RSI 超买回落、MACD 转弱、派发日 ≥4、放量滞涨 + 资金流出 + 贪婪；"
              "技术 ≥4（含跌破 20 日线）且资金、情绪都有 → 🔴 离场；技术 ≥4 且资金或情绪有一个 → 🟠 减仓 1/3；否则持有。"
              "量价比 = 20 日上涨日量 ÷ 下跌日量，>1.2 吸筹、<0.8 派发。💭 观察）", "",
              "| 代码 | 收盘 | 离60日高 | 得分 | 结论 | 派发日 | 量价比 | 威科夫 | 已满足 | 还缺 |", "|---|---:|---:|---:|---|---:|---:|---|---|---|"]
        L += [f"| {x['代码']} | {x['收盘']:.2f} | {x['离60日高']:+.0%} | {int(x['顶部分'])}/8 | {x['顶部结论']} | {int(x['派发日'])} | {x['量价比']:.2f} | {x['威科夫'] or '—'} | {x['顶部满足'] or '—'} | {x['顶部缺'] or '—'} |"
              if pd.notna(x.get('离60日高')) else
              f"| {x['代码']} | {x['收盘']:.2f} | — | {int(x['顶部分'])}/8 | {x['顶部结论']} | {int(x['派发日'])} | {x['量价比']:.2f} | {x['威科夫'] or '—'} | {x['顶部满足'] or '—'} | {x['顶部缺'] or '—'} |"
              for _, x in tz.iterrows()] or ["| 今天没有 | | | | | | | | |"]
        L += [""]
    st_count = r["阶段"].value_counts()
    L += [f"**温斯坦阶段分布**：" + "，".join(f"{k} {st_count.get(k, 0)} 只" for k in ("①筑底", "②上升", "③做顶", "④下跌")), ""]
    # 🎯 四大师系统（用户 2026-12-05 定：威科夫、欧奈尔、巴菲特、米勒维尼）
    vs = value_set()
    r["师_威科夫"] = r["威科夫"].fillna("").str.contains("SOS|LPS|弹簧") | ((r["量价比"] >= 1.2) & ~r["威科夫"].fillna("").str.startswith("派发"))
    r["师_欧奈尔"] = (r["RS评级"] >= 80) & (r["离52周高"] >= -0.15)
    r["师_巴菲特"] = r["代码"].isin(vs) & (r["β"] < 1)
    r["师_米勒维尼"] = r["书本"].fillna("").str.contains("趋势模板")
    r["四师"] = r[["师_威科夫", "师_欧奈尔", "师_巴菲特", "师_米勒维尼"]].sum(axis=1)
    ms_spy = market_status(load(K / "SPY.csv"))
    gate = {"确认上升": "大盘确认上升 → 正常仓位", "上升承压": "大盘承压 → 新仓减半", "调整中": "大盘调整 → 只观察、不开新仓"}[ms_spy["状态"]]
    # 德鲁肯米勒：流动性决定大盘（净流动性 = 美联储资产 − TGA − 逆回购，data/macro/net_liquidity.csv，extra-data 每日更新）
    liq_txt, liq_trend = "净流动性：数据还没到（下次 extra-data 运行后显示）", ""
    lp = ROOT / "data/macro/net_liquidity.csv"
    if lp.is_file():
        lq = pd.read_csv(lp, index_col=0)
        if len(lq) > 13:
            x = lq.iloc[-1]
            liq_trend = "上升" if x["4周变化"] > 0 and x["13周变化"] > 0 else "下降" if x["4周变化"] < 0 and x["13周变化"] < 0 else "震荡"
            liq_txt = f"净流动性 {x['净流动性']:,.0f} 十亿美元（{lq.index[-1]}；4 周 {x['4周变化']:+,.0f}，13 周 {x['13周变化']:+,.0f}）→ **{liq_trend}**"
    # 泰珀（Appaloosa）：极度恐慌 + 政策托底时大胆买便宜货。信用利差高位回落 = 恐慌消退的宏观确认
    cs_txt, cs_turn = "高收益债利差：数据还没到", False
    cp = ROOT / "data/macro/credit_spread.csv"
    if cp.is_file():
        hy = pd.read_csv(cp, index_col=0)["高收益利差"].dropna()
        if len(hy) > 60:
            pctl = float((hy.tail(252) <= hy.iloc[-1]).mean())
            cs_turn = hy.tail(20).max() >= hy.tail(252).quantile(0.8) and hy.iloc[-1] <= hy.tail(20).max() - 0.3
            cs_txt = f"高收益债利差 {hy.iloc[-1]:.2f}%（1 年分位 {pctl:.0%}，20 天 {hy.iloc[-1] - hy.iloc[-21]:+.2f}）" + ("→ **高位回落，恐慌在消退**" if cs_turn else "")
    r["泰珀"] = r["书本"].fillna("").str.contains("恐慌吸筹") & (r["代码"].isin(value_set()) | (r["β"] < 1)) & (liq_trend != "下降")
    fm = r[r["四师"] >= 3].sort_values(["四师", "RS评级"], ascending=False).head(15)
    ck = lambda b: "✓" if b else "·"  # noqa: E731
    L += [f"**🎯 四大师系统**（威科夫 = 吸筹 SOS/LPS/弹簧 或量价比 ≥1.2 且不在派发区；欧奈尔 = RS ≥80 且离 52 周高 ≤15%；"
          f"巴菲特 = 价值因子前 20% 且 β<1；米勒维尼 = 趋势模板。≥3 项入选，4 项最强。大盘闸门（欧奈尔 M）：**{gate}**。💭 观察）", "",
          f"**德鲁肯米勒**（流动性 + 仓位）：{liq_txt}。流动性下降且大盘承压 → 现金为主；"
          "四大师 ≥3 且技术、资金、情绪三项同向 = 高把握，单笔风险可到 2%，其他 1%；看错立刻止损。", "",
          f"**泰珀**（恐慌 + 托底时买便宜货）：{cs_txt}。泰珀买点 = 🔥恐慌吸筹 + 便宜或低 β + 流动性不在下降；今天："
          + ("、".join(r.loc[r["泰珀"], "代码"]) or "没有") + "。", "",
          "| 代码 | 收盘 | 威科夫 | 欧奈尔 | 巴菲特 | 米勒维尼 | 合计 | 技术 | 资金 | 情绪 | 支撑 |", "|---|---:|:-:|:-:|:-:|:-:|---:|---:|---:|---|---:|"]
    L += [f"| {x['代码']} | {x['收盘']:.2f} | {ck(x['师_威科夫'])} | {ck(x['师_欧奈尔'])} | {ck(x['师_巴菲特'])} | {ck(x['师_米勒维尼'])} | {int(x['四师'])}/4 | "
          f"{x['技术']:+d} | {'—' if pd.isna(x['资金']) else f'{x["资金"]:+.1%}'} | {'—' if pd.isna(x['情绪']) else f'{x["情绪"]:.0f}'} | "
          f"{'—' if pd.isna(x['支撑']) else f'{x["支撑"]:.2f}'} |" for _, x in fm.iterrows()] or ["| 今天没有 | | | | | | | | | | |"]
    L += [""]
    # 🏆 欧奈尔候选（CAN SLIM 价格部分：L 龙头 RS ≥80，N 离 52 周高点 ≤15%，量价比 ≥1 有人在买，第②阶段；C/A 盈利增长待 SEC 数据）
    cs = r[(r["RS评级"] >= 80) & (r["离52周高"] >= -0.15) & (r["量价比"] >= 1) & (r["阶段"] == "②上升")].sort_values("RS评级", ascending=False).head(12)
    L += ["**🏆 欧奈尔候选**（RS 评级 ≥80、离 52 周高点 ≤15%、量价比 ≥1、第②阶段；买点 = 放量突破，离买点 >5% 不追；跌 7–8% 止损；盈利增长 C/A 待接 SEC 数据。💭 观察）", "",
          "| 代码 | 收盘 | RS评级 | 离52周高 | 量价比 | 技术 | 资金 | 书本信号 |", "|---|---:|---:|---:|---:|---:|---:|---|"]
    L += [f"| {x['代码']} | {x['收盘']:.2f} | {int(x['RS评级'])} | {x['离52周高']:+.0%} | {x['量价比']:.2f} | {x['技术']:+d} | "
          f"{'—' if pd.isna(x['资金']) else f'{x["资金"]:+.1%}'} | {x['书本'] or '—'} |" for _, x in cs.iterrows()] or ["| 今天没有 | | | | | | | |"]
    L += [""]
    L += ["**💪 强势股**（第②阶段上升、20 日和 60 日都跑赢 SPY、不输所属行业、技术 ≥+4、ADX ≥20，按 60 日相对强度排序）", ""] + head + [line(x) for _, x in strong.iterrows()] + [""]
    L += ["**偏多前 20**", ""] + head + [line(x) for _, x in top.iterrows()]
    L += ["", "**偏空前 15**", ""] + head + [line(x) for _, x in bot.iterrows()]
    pbk = r[r["书本"].str.contains("恐慌吸筹", na=False)]
    L += ["", "**🔥 恐慌吸筹**（大跌：20 日 ≤−15% 或 5 日 ≤−10%；极度恐慌：恐惧贪婪 ≤25；主力买入：近 5 天大单净买 > 成交额 0.5%）", ""]
    L += head + ([line(x) for _, x in pbk.iterrows()] or ["| 今天没有 | | | | | | | | | | |"])
    bk = r[r["书本"].str.contains("弹簧|回抽支撑|底背离|上冲回落|反抽阻力|顶背离|三重滤网|放量突破|头肩|布林挤压突破|布林挤压跌破|海龟|达瓦斯", na=False)]
    L += ["", "**📘 书本信号**（墨菲背离、威科夫弹簧 / 上冲回落、支撑阻力互换、Elder 三重滤网、欧奈尔放量突破、Shannon 多周期一致、米勒维尼趋势模板；💭 未回测）", ""] + head + [line(x) for _, x in bk.iterrows()]
    # 📌 今日决定（一屏）：大盘能不能做 → 买什么 → 卖什么 → 重点关注
    mctx = market_context(day)
    mk = market_factor(ms_spy, mctx, liq_trend)
    tsr = r.apply(lambda x: trend_score(x, mk), axis=1)
    r["趋势分"] = [a for a, _ in tsr]
    r["趋势分项"] = [str(b) for _, b in tsr]
    MARKET_STATE["状态"] = ms_spy["状态"]
    fq = r.apply(lambda x: five_questions(x, ms_spy["状态"]), axis=1, result_type="expand")
    for k in fq.columns:
        r[k] = fq[k]
    vs_pool, pool_rule = good_company_set()
    sm = signal_matrix(r, vs_pool)
    r["多信号分"] = multi_signal_score(sm).reindex(r["代码"]).to_numpy()
    r["最终结论"] = r.apply(lambda x: final_call(x, ms_spy["状态"]), axis=1)
    # 🧭 统一模型（三层：大盘闸门 / 只用已验证因子打分 / 纪律），放共振榜第一行；原三个模型继续单独记成绩作对照
    vf_, fc_ = um.load_inputs(ROOT)
    ugate = um.market_gate(mctx.get("上200"), bool(mctx.get("冲洗")), um.panic_subsiding(vf_, asof=day), um.vol_factor(fc_, asof=day), ms_spy)
    ucall = um.SQM.evaluate(r, value_set(), ugate, as_of=day).set_index("代码")
    for k in ("选股分", "统一结论", "统一仓位"):
        r[k] = r["代码"].map(ucall[k])
    r["正式状态"] = np.where(r["price_as_of"].eq(pd.Timestamp(day).date().isoformat()) & r["统一结论"].notna(), "current", "stale")
    r["统一结论"] = r["统一结论"].fillna(um.stale_conclusions(r, day))
    r["统一仓位"] = r["统一仓位"].fillna(0.0)
    r["选股分"] = r["选股分"].fillna(0.0)
    msc = master_scores(sm)
    for k in msc.columns:
        r["大师_" + k] = msc[k].reindex(r["代码"]).to_numpy()
    try:
        md = ROOT / "data/signal_matrix"
        md.mkdir(parents=True, exist_ok=True)
        sm.assign(多信号分=r.set_index("代码")["多信号分"], 趋势分=r.set_index("代码")["趋势分"], **{"大师_" + k: msc[k] for k in msc.columns}).round(4).to_csv(md / f"{pd.Timestamp(day):%Y-%m-%d}.csv")
        cr = sm.astype(float).corr(method="spearman")
        hi_c = [(a, b, cr.loc[a, b]) for i, a in enumerate(cr.index) for b in cr.index[i + 1:] if abs(cr.loc[a, b]) >= 0.7]
    except Exception as e:  # noqa: BLE001
        hi_c = []
        print(f"信号矩阵失败：{e}")
    r["好公司"] = r["代码"].isin(vs_pool)
    r["强趋势"] = (r["阶段"] == "②上升") & r["书本"].fillna("").str.contains("趋势模板") & (r["RS评级"].fillna(0) >= 70)
    both = r[r["好公司"] & r["强趋势"]].sort_values("技术", ascending=False)
    val_wait = r[r["好公司"] & ~r["强趋势"]].sort_values("技术", ascending=False)
    strong_only = r[~r["好公司"] & r["强趋势"]].sort_values("RS评级", ascending=False)
    buy = r[r["结论"].str.startswith("✅")].sort_values(["四师", "技术"], ascending=False)
    tryb = r[r["结论"].str.startswith("🟡")].sort_values(["四师", "技术"], ascending=False)
    sell = r[r["结论"].str.match("🔴|🟠")]
    nm = lambda d, n=8: "、".join(d["代码"].head(n)) or "没有"  # noqa: E731
    # （旧三合一对照行已按用户 2026-12-05 决定删除；FINAL_LINE 死代码一并移除——Muse 审核 2026-12-05）
    box = ["## 📌 今日决定 · 西蒙斯量化模型（唯一模型；下面的研究信号权重 0，只供参考和 SEE 学习。💭 观察）", "",
           f"1. **大盘能不能做**（欧奈尔 + 德鲁肯米勒）：SPY {ms_spy['状态']}，派发日 {ms_spy['派发日']}，"
           f"{'有跟进日' if ms_spy['跟进日'] is not None else '没有跟进日'}；净流动性 {liq_trend or '数据未到'} → **{gate}**"
           + ("；SPY 在 200 日线下方 → 总仓位 ≤50%" if spy.iloc[-1] <= m200 else "") + "。",
           f"   - 广度：{market_lines(mctx)[0]}。",
           f"   - 情绪：{market_lines(mctx)[1]}。",
           f"   - **选股池**（用户定：基本面好 = {pool_rule}；趋势好 = 第②阶段 + 趋势模板 + RS ≥70）：",
           f"     · 好公司 + 强趋势（首选，{len(both)} 只）：{nm(both, 12)}",
           f"     · 好公司、等趋势转强（{len(val_wait)} 只）：{nm(val_wait, 12)}",
           f"     · 强势股（趋势好，基本面待查，{len(strong_only)} 只）：{nm(strong_only, 12)}",
           f"   - **趋势总分**（0–100，技术 40% + 资金 30% + 情绪 15% + 大盘 15%；≥65 向上、≤35 向下）：最高 "
           + "、".join(f"{x['代码']} {x['趋势分']:.0f}" for _, x in r.sort_values("趋势分", ascending=False).head(8).iterrows())
           + "；最低 " + "、".join(f"{x['代码']} {x['趋势分']:.0f}" for _, x in r.sort_values("趋势分").head(5).iterrows()) + "。",
           "   - **研究信号分前 10**（权重 0，不是结论，供 SEE 学习）："
           + "、".join(f"{x['代码']} {x['多信号分']:.0f}{'（好公司）' if x['好公司'] else ''}" for _, x in r[~r["代码"].isin(
               ["SPY", "QQQ", "IWM", "DIA", "VOO", "VTI", "TQQQ", "SOXL", "SMH", "XBI", "GLD", "SLV", "TLT", "FXI"]) & ~r["代码"].str.startswith("XL")]
               .sort_values("多信号分", ascending=False).head(10).iterrows()) + "。",
           f"   - **研究信号分**（权重 0，不是结论；{len(SIGNALS)} 个不同信号——技术、资金、情绪、基本面，加上 6A 价值因子和大道至简 / 底部 / 顶部的结论——每个排百分位后按类别加权；每天全部存进 data/signal_matrix/，攒够历史后按真实预测力定权重）：最高 "
           + "、".join(f"{x['代码']} {x['多信号分']:.0f}" for _, x in r.sort_values("多信号分", ascending=False).head(8).iterrows())
           + "；最低 " + "、".join(f"{x['代码']} {x['多信号分']:.0f}" for _, x in r.sort_values("多信号分").head(5).iterrows()) + "。"
           + (f" 高度相关（|ρ|≥0.7，信息重复）：{'、'.join(f'{a}–{b} {c:.2f}' for a, b, c in hi_c[:6])}。" if hi_c else ""),
           "", f"**附录 · 研究信号：大师视角**（权重 0，不是结论；每位大师用自己的信号给每只股票打 0–100 分，再合成“大师综合”；>65 偏多、<35 偏空。大盘闸门另看第 1 条）", "",
           "| 代码 | 欧奈尔 | 米勒维尼 | 威科夫 | 巴菲特 | 泰珀 | 德鲁肯米勒 | **大师综合** | 结论 |", "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    show = pd.concat([r.sort_values("大师_大师综合", ascending=False).head(10), r[r["代码"].isin(focus)]]).drop_duplicates("代码")
    box += [f"| {x['代码']} | " + " | ".join(f"{x['大师_' + k]:.0f}" for k in MASTER_SIGNALS) + f" | **{x['大师_大师综合']:.0f}** | {x['结论'].split('（')[0]} |"
            for _, x in show.iterrows()]
    # （用户 2026-12-05：“大道至简不要了”“名字不要”——五问候选表已从共振榜去掉）
    # 🔥 热门榜 × 整合模型（用户：W3Data 热门股榜值得参考；我们自建的热度榜 reports/popular/，ApeWisdom 提及 + FINRA 暗池代理）
    hot_rows = []
    hp = sorted((ROOT / "reports/popular").glob("20*.csv"))
    if hp:
        hot = pd.read_csv(hp[-1], encoding="utf-8-sig").head(20)
        rr = r.set_index("代码")
        box += ["", f"**🔥 热门榜 × 西蒙斯量化模型**（{hp[-1].stem}，社交提及前 20；暗池 = FINRA 场外卖空占比偏离，💭 未验证；结论 = SQM 统一结论）", "",
                "| # | 代码 | 收盘 | 涨跌 | 提及 | 暗池 | 恐惧贪婪 | 趋势分 | 结论 |", "|---:|---|---:|---:|---:|---|---:|---:|---|"]
        for _, h in hot.iterrows():
            t = str(h["代码"])
            x = rr.loc[t] if t in rr.index else None
            box.append(f"| {int(h['热度排名'])} | {t} | {h['收盘']:.2f} | {h['涨跌幅']:+.1%} | {int(h['提及次数'])} | {h['暗池方向']} | "
                       f"{'—' if pd.isna(h['恐惧贪婪']) else f'{h["恐惧贪婪"]:.0f}'} | {'—' if x is None else f'{x["趋势分"]:.0f}'} | "
                       f"{'不在共振榜名单' if x is None else x['统一结论'].split('（')[0]} |")
            hot_rows.append(t)
    box += ["",
           "2. **重点关注**（西蒙斯量化模型的结论）：" + "；".join(f"{x['代码']} **{x['统一结论'].split('（')[0]}**" for _, x in r[r["代码"].isin(focus)].iterrows()),
           "", "下面是明细和附录（大师各项、底部 / 顶部、强势股、书本信号），用来查原因，不用每天看。", ""]
    box.insert(2, um.headline(ugate, r[["代码", "统一结论", "统一仓位"]]))
    box.insert(3, "")
    L[box_at:box_at] = box
    L += ["", "不构成投资建议。"]
    out = "\n".join(L)
    (ROOT / "shared/共振榜.md").write_text(out + "\n", encoding="utf-8")
    r.drop(columns=["排序"]).to_csv(ROOT / "data/resonance_board.csv", index=False)
    # 进成绩单：🟢/🔴 共振与💪强势股按统一信号格式记录（观察，0 票），模型成绩单自动按真实走势打分
    try:
        from quant_lab import signals as sg
        sig = [{"代码": x["代码"], "方向": "多" if x["共振"].startswith("🟢") else "空", "强度": 60,
                "止损": round(float(x["支撑"] if x["共振"].startswith("🟢") else x["阻力"]), 2) if pd.notna(x["支撑"] if x["共振"].startswith("🟢") else x["阻力"]) else None,
                "状态": "观察"} for _, x in r[r["共振"].str.match("🟢|🔴")].iterrows() if not x["财报"]]
        if sig:
            sg.write("共振榜", sig, day)
        pb = [{"代码": x["代码"], "方向": "多", "强度": 55, "止损": round(float(x["收盘"]) * 0.92, 2), "状态": "观察"}
              for _, x in r[r["书本"].str.contains("恐慌吸筹", na=False)].iterrows() if not x["财报"]]
        if pb:
            sg.write("恐慌吸筹", pb, day)
        st = [{"代码": x["代码"], "方向": "多", "强度": 55, "止损": round(float(x["支撑"]), 2) if pd.notna(x["支撑"]) else None,
               "状态": "观察"} for _, x in strong.iterrows() if not x["财报"]]
        if st:
            sg.write("强势股", st, day)
        fs = [{"代码": x["代码"], "方向": "多", "强度": 50 + 5 * int(x["四师"]), "止损": round(float(x["支撑"]), 2) if pd.notna(x["支撑"]) else None,
               "状态": "观察"} for _, x in fm.iterrows() if not x["财报"]]
        if fs:
            sg.write("四大师", fs, day)
        ts_sig = [{"代码": x["代码"], "方向": "多" if x["趋势分"] >= 65 else "空", "强度": int(x["趋势分"]) if x["趋势分"] >= 65 else int(100 - x["趋势分"]),
                   "止损": round(float(x["支撑"]), 2) if x["趋势分"] >= 65 and pd.notna(x["支撑"]) else None, "状态": "观察"}
                  for _, x in r.iterrows() if (x["趋势分"] >= 65 or x["趋势分"] <= 35) and not x["财报"]]
        if ts_sig:
            sg.write("趋势总分", ts_sig, day)
        # 西蒙斯模型独立记分（不参与“结论”）：多信号分、大师综合各自 ≥65 记多、≤35 记空，和整合模型在成绩单上比赛
        for col, model in (("多信号分", "西蒙斯多信号"), ("大师_大师综合", "大师综合")):
            if col in r.columns:
                rows_ = [{"代码": x["代码"], "方向": "多" if x[col] >= 65 else "空", "强度": int(x[col] if x[col] >= 65 else 100 - x[col]),
                          "止损": None, "状态": "观察"} for _, x in r.iterrows() if pd.notna(x[col]) and (x[col] >= 65 or x[col] <= 35) and not x["财报"]]
                if rows_:
                    sg.write(model, rows_, day)
        fc = [{"代码": x["代码"], "方向": "空" if x["最终结论"].startswith(("🟠", "🔴")) else "多",
               "强度": 60 if x["最终结论"].startswith(("✅", "🔴")) else 50, "止损": float(x["止损价"]) if x["最终结论"].startswith(("✅", "🟡")) else None,
               "状态": "观察"} for _, x in r.iterrows() if not x["最终结论"].startswith("⏳") and not x["财报"]]
        if fc:
            pass  # 三合一成绩单已停记（用户 2026-12-05 定，历史文件保留）；不要改回 sg.write——Muse 审核 2026-12-05 注明
        un = [{"代码": x["代码"], "方向": "空" if x["统一结论"].startswith(("🟠", "🔴")) else "多",
               "强度": 60, "止损": float(x["止损价"]) if x["统一结论"].startswith("✅") else None, "状态": "观察"}
              for _, x in r.iterrows() if x["正式状态"] == "current" and x["统一结论"].startswith(("✅", "🟠", "🔴")) and not x["财报"]]
        if un:
            sg.write("统一模型", un, day)
        im = [{"代码": x["代码"], "方向": "多", "强度": 60 if x["结论"].startswith("✅") else 50, "止损": float(x["止损价"]), "状态": "观察"}
              for _, x in r.iterrows() if str(x["结论"]).startswith(("✅", "🟡")) and not x["财报"]]
        if im:
            pass  # 整合模型成绩单已停记（用户 2026-12-05 定，历史文件保留）；不要改回 sg.write——Muse 审核 2026-12-05 注明
        if "底部结论" in r.columns:
            bb = [{"代码": x["代码"], "方向": "多", "强度": 60 if x["底部结论"].startswith("✅") else 50,
                   "止损": round(float(x["底部止损"]), 2), "状态": "观察"}
                  for _, x in r[r["底部结论"].fillna("").str.match("✅|🟡")].iterrows() if not x["财报"]]
            if bb:
                sg.write("底部买入", bb, day)
    except Exception as e:  # noqa: BLE001
        print(f"写信号失败：{e}")
    print(out)
    return r, day, spy.iloc[-1] > m200


def today_list(r: pd.DataFrame, day, above: bool) -> list[str]:
    """📋 今日清单（用户 2026-12-05：“给一份热门榜，我知道关注哪些、买入哪些”）。
    买入资格只来自 SQM 统一结论 ✅（已验证价值因子 + 闸门）；再按技术第一的原则要求 ②上升 且 技术 ≥3，
    按趋势分排序取前 10（排序只是展示，💭 未验证）。关注 = 热门榜 + 底部 / 共振信号（观察，不是买入）。"""
    hot = []
    hp = sorted((ROOT / "reports/popular").glob("20*.csv"))
    if hp:
        hot = [str(t) for t in pd.read_csv(hp[-1], encoding="utf-8-sig")["代码"].head(15)]
    rr = r.set_index("代码")
    buy = r[r["统一结论"].str.startswith("✅") & (r["阶段"] == "②上升") & (r["技术"] >= 3)].sort_values("趋势分", ascending=False).head(10)
    sell = r[r["统一结论"].str.match("🟠|🔴")]
    bottom = r[r["底部结论"].astype(str).str.startswith("✅")]
    reso = r[r["共振"].astype(str).str.startswith("🟢")]
    pct = lambda x: f"{(x['收盘'] - x['止损价']) / x['收盘']:.1%}" if pd.notna(x["止损价"]) else "—"  # noqa: E731
    L = [f"# 📋 今日清单 · {day}", "",
         f"大盘：SPY {'在 200 日线上方' if above else '在 200 日线下方 → 新仓减半'}。💭 研究参考，不下单，不构成投资建议。", ""]
    fx = ROOT / "focus.txt"
    focus = [ln.strip() for ln in fx.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")] if fx.is_file() else []
    focus = [t for t in dict.fromkeys(focus) if t in rr.index]
    if focus:
        L += ["## ⭐ 我关注的（focus.txt）", "", "| 代码 | 收盘 | 5 日 | 阶段 | 技术 | 资金 5 日（全/去到期） | 情绪 | 支撑 / 阻力 | SQM |", "|---|---:|---:|---|---:|---:|---|---|---|"]
        for t in focus:
            x = rr.loc[t]
            bt = f"；底部{x['底部结论']}" if str(x["底部结论"]).startswith(("✅", "🟡")) else ""
            na = lambda v, f="{}": "—" if pd.isna(v) else f.format(v)  # noqa: E731
            mf_all = "—" if pd.isna(x["资金"]) else format(x["资金"], "+.1%")
            mf_ex = x.get("资金_去到期日") if "资金_去到期日" in x.index else np.nan
            mf_cell = mf_all if pd.isna(mf_ex) else f"{mf_all} / {mf_ex:+.1%}"
            L.append(f"| {t} | {x['收盘']:.2f} | {x['5日']:+.1%} | {na(x['阶段'])} | {int(x['技术']):+d} | {mf_cell} | "
                     f"{na(x['情绪档'])} | {na(x['支撑'], '{:.0f}')} / {na(x['阻力'], '{:.0f}')} | {str(x['统一结论']).split('（')[0]}{bt} |")
        if "五大方法" in rr.columns:
            L += ["", "**五大技术方法**（道氏 · 威科夫 · 米勒维尼 · 欧奈尔 · 温斯坦；几项偏多 / 5，💭 未回测）：", ""]
            L += [f"- **{t}** {int(rr.loc[t, '五大多头'])}/5：{rr.loc[t, '五大方法']}" for t in focus if pd.notna(rr.loc[t, "五大多头"])]
        L += [""]
    L += ["## 🟢 可以买（SQM ✅ 且技术确认：②上升、技术 ≥3；按趋势分排序前 10）", ""]
    if len(buy):
        L += ["| 代码 | 收盘 | 止损 | 止损距离 | 趋势分 | 技术 | 情绪 |", "|---|---:|---:|---:|---:|---:|---|"]
        L += [f"| {x['代码']} | {x['收盘']:.2f} | {x['止损价']:.2f} | {pct(x)} | {x['趋势分']:.0f} | {int(x['技术']):+d} | {x['情绪档']} |" for _, x in buy.iterrows()]
        L += ["", "仓位：单笔风险 1% ÷ 止损距离，单只 ≤10%，总仓位按大盘闸门；不超过 5 只同时新开。"]
    else:
        L += ["今天没有：先等。"]
    L += ["", "## 👀 重点关注（还不能买，等信号）", ""]
    seen = set(buy["代码"])
    def note(t):
        x = rr.loc[t]
        bits = [x["阶段"], f"技术{int(x['技术']):+d}"]
        if str(x["底部结论"]).startswith(("✅", "🟡")):
            bits.append(f"底部 {x['底部结论']}（缺：{x['底部缺']}）" if isinstance(x["底部缺"], str) and x["底部缺"] else f"底部 {x['底部结论']}")
        if str(x["共振"]).startswith(("🟢", "🔴")):
            bits.append(x["共振"])
        return f"- **{t}** {x['收盘']:.2f}：" + "，".join(map(str, bits))
    hot_in = [t for t in hot if t in rr.index and t not in seen][:8]
    if hot_in:
        L += ["**🔥 热门（社交提及前 15）**", ""] + [note(t) for t in hot_in] + [""]
        seen |= set(hot_in)
    sig = [t for t in list(bottom["代码"]) + list(reso["代码"]) if t not in seen]
    sig = list(dict.fromkeys(sig))[:8]
    if sig:
        L += ["**📈 底部信号 / 共振多**（底部检查通过只是候选，仍要等站回 20 日线）", ""] + [note(t) for t in sig] + [""]
    st = r[(r["相对20"] > 0) & (r["相对60"] > 0) & (r["技术"] >= 4) & (r["ADX值"] >= 20) & (r["阶段"] == "②上升")].sort_values("相对60", ascending=False).head(10)
    L += ["## 💪 强势股（②上升、技术 ≥4、ADX ≥20、20 日和 60 日都跑赢 SPY；欧奈尔 / 米勒维尼找龙头用，回踩支撑才考虑）", ""]
    L += ["| 代码 | 收盘 | 60 日相对 SPY | RS | 技术 | SQM |", "|---|---:|---:|---:|---:|---|"] + [
        f"| {x['代码']} | {x['收盘']:.2f} | {x['相对60']:+.1%} | {x['RS评级']:.0f} | {int(x['技术']):+d} | {str(x['统一结论']).split('（')[0]} |"
        for _, x in st.iterrows()] if len(st) else ["今天没有。"]
    pk = r[r["书本"].astype(str).str.contains("恐慌吸筹", na=False)]
    L += ["", "## 🔥 恐慌吸筹（大跌 + 极度恐慌 + 主力在买；泰珀 / 巴菲特“别人恐惧我贪婪”，等止跌再试探）", ""]
    L += ["| 代码 | 收盘 | 5 日 | 5 日大单 | 情绪 | 底部判断 |", "|---|---:|---:|---:|---|---|"] + [
        f"| {x['代码']} | {x['收盘']:.2f} | {x['5日']:+.1%} | {'—' if pd.isna(x['资金']) else format(x['资金'], '+.1%')} | {x['情绪档']} | {x['底部结论']} |"
        for _, x in pk.iterrows()] if len(pk) else ["今天没有。"]
    # 🍀 幸运模型独立一栏（用户 2026-12-06：“幸运模型独立”）：SQRC 自己的模型，和 SQM、真人信号都分开
    lp = ROOT / "shared" / "幸运模型.md"
    if lp.is_file():
        head = [ln for ln in lp.read_text(encoding="utf-8").splitlines() if ln.startswith("## 今日总评") or ln.startswith("- 历史上总评")][:2]
        if head:
            L += ["", "## 🤖 幸运模型（独立模型，学 W3Data 方法；观察，不进 SQM）", ""] + [h.replace("## ", "") for h in head] + ["详情 → `shared/幸运模型.md`"]
    L += ["", "## 🟠 减仓 / 离场（顶部或派发信号，持有者先卖）", "",
          ("、".join(f"{x['代码']} {x['收盘']:.2f}" for _, x in sell.iterrows()) or "没有"), ""]
    return L


def push(r, day, above):
    import os

    import requests
    url = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
    if not url:
        return
    st = r[(r["相对20"] > 0) & (r["相对60"] > 0) & (r["技术"] >= 4) & (r["ADX值"] >= 20) & (r["阶段"] == "②上升")].sort_values("相对60", ascending=False).head(8)
    g = r[r["共振"].str.startswith("🟢")].head(10)
    b = r[r["共振"].str.startswith("🔴")].head(8)
    fmt = lambda x: f"{x['代码']} {x['收盘']:.2f} 技术{int(x['技术']):+d} 资金{'—' if pd.isna(x['资金']) else format(x['资金'], '+.1%')} {x['情绪档']}"  # noqa: E731
    fx = ROOT / "focus.txt"
    focus = [ln.strip() for ln in fx.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")] if fx.is_file() else []
    fl = [f"{x['代码']} {x['阶段']} 技术{int(x['技术']):+d} 资金{'—' if pd.isna(x['资金']) else format(x['资金'], '+.1%')} {x['情绪档']}"
          for _, x in r[r["代码"].isin(focus)].iterrows()]
    msg = [f"🎯 **共振榜 · {day}**（技术 8 指标 + 资金 + 情绪；大盘 {'200 日线上方' if above else '200 日线下方，仓位减半'}）",
           "**⭐ 重点**：" + ("；".join(fl) or "—"),
           "**💪 强势股**：" + ("、".join(st["代码"]) or "无"),
           "**🔥 恐慌吸筹**：" + ("、".join(r[r["书本"].str.contains("恐慌吸筹", na=False)]["代码"]) or "无"),
           "**🟢 共振多**：" + ("；".join(fmt(x) for _, x in g.iterrows()) or "无"),
           "**🔴 共振空**：" + ("；".join(fmt(x) for _, x in b.iterrows()) or "无"), "💭 观察、未回测。不构成投资建议。"]
    requests.post(url, json={"content": "\n".join(msg)[:1990], "username": "量化信号"}, timeout=30)
    tl = [ln for ln in today_list(r, day, above) if ln and not ln.startswith("|---")]
    requests.post(url, json={"content": "\n".join(tl)[:1990], "username": "量化信号"}, timeout=30)


if __name__ == "__main__":
    res = main()
    (ROOT / "shared" / "今日清单.md").write_text("\n".join(today_list(*res)) + "\n", encoding="utf-8")
    if "--push" in sys.argv:
        push(*res)

