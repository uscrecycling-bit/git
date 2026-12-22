"""每日评分卡（仿 W3Data）：七大科技股 + 自选股，每只一行。

用法：python scripts/scorecard.py
输出：docs/scorecard.json（网页 docs/index.html 读取它），每天收盘后由 GitHub Actions 更新。

每只股票的字段（分数 0–100，越高越好）：
- 模型四项因子 + 总分：全市场百分位（机构式模型，S&P 500 当前成分股）
- 模型持仓权重
- 恐惧贪婪（个股，0–100）、暗池方向（FINRA 场外卖空占比偏离）、期权平值 IV
- 最近的阻力 / 支撑（锚定 VWAP、成交量分布、均线、整数关口合并），
  以及 10 个交易日内碰到它们的概率、先碰到哪一个的概率（随机游走基准，不是预测）
"""
from __future__ import annotations

import json
import sys
from math import erf, log, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import levels as lv  # noqa: E402
from quant_lab import popular as pp  # noqa: E402
from quant_lab import pro_model as pm  # noqa: E402
from quant_lab import unified_model as um  # noqa: E402

MAG7 = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA"]
EXTRA = ["SPY", "QQQ"]


def N(x):
    return 0.5 * (1 + erf(x / sqrt(2)))


def touch_prob(s, b, sig_d, days=10):
    return 2 * N(-abs(log(b / s)) / (sig_d * sqrt(days)))


def near_levels(d: pd.DataFrame, spot: float):
    L = []
    for name, a in lv.vwap_anchors(d).items():
        L.append((lv.anchored_vwap(d, a), f"VWAP {name}", 1.5 if "52周" in name or "60日" in name else 1.0))
    for win, w in ((60, 1.5), (252, 1.0)):
        prof = lv.volume_profile(d.iloc[-win:])
        L.append((float(prof.idxmax()), f"{win}日成交最密集", w + 0.5))
        for h in lv.hvn_lvn(prof)[0]:
            L.append((h, f"{win}日成交密集区", w))
    for n, w in ((20, 0.8), (50, 1.2), (200, 1.5)):
        L.append((float(d["Close"].rolling(n).mean().iloc[-1]), f"{n}日均线", w))
    unit = 10 if spot > 100 else (5 if spot > 30 else 1)
    for k in np.arange(np.floor(spot * 0.8 / unit) * unit, spot * 1.25, unit):
        if k > 0:
            L.append((float(k), "整数关口", 0.8))
    cl = lv.cluster_levels(L, spot)
    def pick(mask, asc):
        c = cl[mask].sort_values("价位", ascending=asc)
        strong = c[c["分数"] >= 2]
        return (strong if len(strong) else c).head(1)
    res = pick((cl["价位"] > spot * 1.003) & (cl["距现价"] < 0.25), True)
    sup = pick((cl["价位"] < spot * 0.997) & (cl["距现价"] > -0.25), False)
    f = lambda t: (None, None) if t.empty else (round(float(t["价位"].iloc[0]), 2), t["来源"].iloc[0])  # noqa: E731
    return f(res), f(sup)


def sqm_fields(results, ticker: str, as_of) -> dict:
    """Project the shared official SQM result into the scorecard JSON contract."""
    result = um.current_result(results, ticker, as_of)
    return {"formal_conclusion": result["conclusion"],
            "formal_position_pct": round(result["position"] * 100, 2),
            "sqm_status": result["status"], "sqm_as_of": result["as_of"],
            **({"sqm_last_exit": result["last_exit"]} if result.get("last_exit") else {})}

def main():
    import yfinance as yf

    wl = [x.strip().replace(".", "-") for x in (ROOT / "watchlist.txt").read_text().split() if x.strip() and not x.startswith("#")]
    tickers = list(dict.fromkeys(MAG7 + wl + EXTRA))

    # 1) 模型（一次跑全市场）
    uni = pm.load_universe()
    sectors = uni.set_index("yf")["sector"]
    px = pm.download_prices(uni["yf"].tolist() + ["SPY"], "2016-01-01")
    spy = px["Close"].pop("SPY")
    for k in ("Open", "Volume", "RawClose", "Dividends", "High", "Low"):
        if k in px:
            px[k] = px[k].drop(columns=["SPY"], errors="ignore")
    res = pm.run(px, spy, sectors, None, pm.ProConfig())
    dte = res.rebal[-1]
    comp = {k: v.loc[dte] for k, v in res.composites.items()}
    comp["TOTAL"] = res.alpha.loc[dte]

    def pctl(s, tk):
        s = s.dropna()
        return round(float((s < s[tk]).mean() * 100)) if tk in s.index else None

    # 2) 价格（含非成分股）
    hist = yf.download(tickers, period="2y", auto_adjust=True, progress=False, group_by="ticker")
    sqm_results = um.load_formal_results(ROOT / "data/resonance_board.csv")
    target_session = um.expected_completed_session()
    fh = pp.finra_history(days=21)
    closes = {}
    rows = []
    for tk in tickers:
        try:
            d = hist[tk].dropna()
        except Exception:  # noqa: BLE001
            continue
        if len(d) < 260:
            continue
        c = d["Close"]
        spot = float(c.iloc[-1])
        closes[tk] = spot
        prev_end = c[c.index.year < c.index[-1].year]
        ytd = spot / (prev_end.iloc[-1] if len(prev_end) else c.iloc[0]) - 1
        try:
            iv = pp.atm_iv(tk, spot)
        except Exception:  # noqa: BLE001
            iv = np.nan
        rv = float(c.pct_change().iloc[-20:].std() * sqrt(252))
        sig = iv if np.isfinite(iv) else rv
        sig_d = sig / sqrt(252)
        (r_px, r_src), (s_px, s_src) = near_levels(d, spot)
        row = {
            "ticker": tk, "group": "七大" if tk in MAG7 else ("指数" if tk in EXTRA else "自选"),
            "sector": sectors.get(tk), "price": round(spot, 2),
            "price_as_of": pd.Timestamp(d.index[-1]).date().isoformat(),
            "chg1d": round(float(c.iloc[-1] / c.iloc[-2] - 1), 4), "chg1m": round(float(c.iloc[-1] / c.iloc[-22] - 1), 4),
            "ytd": round(float(ytd), 4), "from_high": round(float(spot / c.iloc[-252:].max() - 1), 4),
            "fg": None if not np.isfinite(fg := pp.fear_greed(d)) else round(fg),
            "iv": None if not np.isfinite(iv) else round(iv * 100), "rv20": round(rv * 100),
            "res": r_px, "res_src": r_src, "sup": s_px, "sup_src": s_src,
        }
        if r_px:
            row["p_res10"] = round(touch_prob(spot, r_px, sig_d) * 100)
        if s_px:
            row["p_sup10"] = round(touch_prob(spot, s_px, sig_d) * 100)
        if r_px and s_px:
            row["p_res_first"] = round(log(spot / s_px) / log(r_px / s_px) * 100)
        for k, name in (("VALUE", "value"), ("MOMENTUM", "momentum"), ("LOWRISK", "lowrisk"), ("MONEYFLOW", "moneyflow"), ("TOTAL", "total")):
            row[name] = pctl(comp[k], tk) if k in comp else None
        row.update(sqm_fields(sqm_results, tk, target_session))
        rows.append(row)

    dp = pp.darkpool_signal(fh[fh["Symbol"].isin(closes)] if not fh.empty else fh, pd.Series(closes))
    for row in rows:
        if len(dp) and row["ticker"] in dp.index:
            r = dp.loc[row["ticker"]]
            row["dp_dir"], row["dp_z"] = r["暗池方向"], round(float(r["偏离z"]), 1)
            row["dp_date"] = str(r["暗池日期"])

    out = {
        "updated": pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d %H:%M"),
        "data_date": str(hist.index[-1].date()), "model_date": str(dte.date()),
        "notes": "分析分数 = 全市场百分位观察值（S&P 500 当前成分股，含幸存者偏差）；正式结论和仓位只读取当日 data/resonance_board.csv 的 SQM 输出；数据日期不匹配时不展示正式结论。概率为随机游走基准，不是预测；仅供研究，不构成投资建议。",
        "rows": sorted(rows, key=lambda r: ({"七大": 0, "指数": 1, "自选": 2}[r["group"]], -(r["total"] or -1))),
    }
    dest = ROOT / "docs"
    dest.mkdir(exist_ok=True)
    (dest / "scorecard.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out["rows"][:3], ensure_ascii=False, indent=1))
    print(f"共 {len(rows)} 只")


if __name__ == "__main__":
    main()
