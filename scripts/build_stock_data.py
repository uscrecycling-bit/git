"""数据中心：给面板里的**全部股票**生成逐日的派生数据，和行情一起发布到 Release data-prices（用户 2026-12-05：全部添加股票数据）。

输出（都是派生数，不含原始授权数据）：
  stock_features.parquet   每只股票每天：恐惧贪婪（自算，同 quant_lab/fear_greed 口径）、短 / 中 / 长期趋势强度
                           （DI 差 × ADX，周期 14 / 50 / 150，学自 W3Data MegaTrend 三档）、OBV 偏离、CMF20、
                           52 周位置、相对 200 日线；近 3 年
  finra_short.parquet      FINRA 每日场外卖空量（CNMS，含暗池）：面板里全部代码，近约 400 个交易日，按天增量
  darkpool_position.parquet  由上表算出的暗池仓位（净卖空 20 日累计，Stockgrid 口径）+ W3 式方向（quant_lab/dp_position.py）；
                           最新一天另存仓库 data/darkpool_position/latest.csv
用法：python scripts/build_stock_data.py <价格面板.pkl> <输出目录> [上一版 finra_short.parquet]
所有字段只用当天及以前的数据。💭 观察数据，不构成投资建议。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
KEEP_DAYS = 756        # 特征保留近 3 年
FINRA_DAYS = 400       # 暗池卖空保留约 400 个交易日（够算 365 天平均）


def _ewm(df: pd.DataFrame, n: int) -> pd.DataFrame:
    return df.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def trend(h: pd.DataFrame, l: pd.DataFrame, c: pd.DataFrame, n: int) -> pd.DataFrame:
    up, dn = h.diff(), -l.diff()
    pdm = up.where((up > dn) & (up > 0), 0.0)
    ndm = dn.where((dn > up) & (dn > 0), 0.0)
    tr = np.maximum(h - l, np.maximum((h - c.shift()).abs(), (l - c.shift()).abs()))
    atr = _ewm(tr, n)
    pdi = 100 * _ewm(pdm, n) / atr
    ndi = 100 * _ewm(ndm, n) / atr
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)
    return (pdi - ndi) * _ewm(dx, n) / 10


def fear_greed(c: pd.DataFrame, v: pd.DataFrame, spy: pd.Series | None) -> pd.DataFrame:
    """和 quant_lab.fear_greed.components + score 同口径，按列向量化。"""
    from quant_lab import fear_greed as fg

    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    hi, lo = c.rolling(252, min_periods=120).max(), c.rolling(252, min_periods=120).min()
    raw = {
        "52周位置": (c - lo) / (hi - lo).replace(0, np.nan),
        "相对200日线": c / c.rolling(200, min_periods=150).mean() - 1,
        "RSI": 100 - 100 / (1 + up / dn.replace(0, np.nan)),
        "20日涨跌": c.pct_change(20, fill_method=None),
        "上涨日成交占比": v.where(delta > 0, 0).rolling(20).sum() / v.rolling(20).sum(),
        "放量方向": (v.rolling(5).mean() / v.rolling(60).mean()) * np.sign(c.pct_change(5, fill_method=None)),
        "波动(反向)": -np.log(c).diff().rolling(20).std(),
    }
    if spy is not None:
        raw["20日风险偏好"] = c.pct_change(20, fill_method=None).sub(spy.reindex(c.index).pct_change(20, fill_method=None), axis=0)
    norm = {k: fg.normalized(x) for k, x in raw.items()}
    total = sum(x.fillna(0) for x in norm.values())
    count = sum(x.notna().astype(int) for x in norm.values())
    core_ok = np.logical_and.reduce([norm[k].notna() for k in ("52周位置", "相对200日线", "RSI", "20日涨跌")])
    return (total / count.replace(0, np.nan) * 100).where(core_ok)


def features(panel: dict) -> pd.DataFrame:
    px = panel.get("prices", panel)
    c, h, l, v = (px[k].sort_index() for k in ("Close", "High", "Low", "Volume"))
    tickers = [t for t in c.columns if not str(t).startswith("^")]
    c, h, l, v = (x[tickers] for x in (c, h, l, v))
    spy = c["SPY"] if "SPY" in c else None
    hi, lo = c.rolling(252, min_periods=120).max(), c.rolling(252, min_periods=120).min()
    obv = (np.sign(c.diff()).fillna(0) * v).cumsum()
    mfm = ((c - l) - (h - c)) / (h - l).replace(0, np.nan)
    feats = {
        "收盘": c,
        "恐惧贪婪": fear_greed(c, v, spy),
        "趋势短": trend(h, l, c, 14),
        "趋势中": trend(h, l, c, 50),
        "趋势长": trend(h, l, c, 150),
        "OBV偏离": (obv - obv.ewm(span=50, adjust=False).mean()) / v.rolling(50).mean().replace(0, np.nan),
        "CMF20": (mfm * v).rolling(20).sum() / v.rolling(20).sum(),
        "52周位置": (c - lo) / (hi - lo).replace(0, np.nan),
        "相对200日": c / c.rolling(200, min_periods=150).mean() - 1,
    }
    keep = c.index[-KEEP_DAYS:]
    long = pd.concat({k: x.loc[keep].stack(future_stack=True) for k, x in feats.items()}, axis=1)
    long.index.names = ["date", "ticker"]
    long = long.dropna(subset=["收盘"]).astype("float32").reset_index()
    return long


def finra(tickers: list[str], prev: Path | None) -> pd.DataFrame:
    from quant_lab import popular as pp

    old = pd.read_parquet(prev) if prev and prev.exists() else pd.DataFrame(columns=["date", "ticker", "short", "total"])
    if len(old):
        old["date"] = pd.to_datetime(old["date"])
    end = pd.Timestamp.today().normalize()
    start = old["date"].max() + pd.Timedelta(days=1) if len(old) else end - pd.tseries.offsets.BDay(FINRA_DAYS)
    want = set(tickers)
    new, misses = [], 0
    for d in pd.bdate_range(start, end):
        df = pp.finra_day(d)
        if df is None:
            misses += 1
            if misses >= 20 and not new:
                print("[数据中心] FINRA 取不到，沿用上一版")
                break
            continue
        df = df[df["Symbol"].isin(want)]
        new.append(pd.DataFrame({"date": d, "ticker": df["Symbol"].values, "short": df["ShortVolume"].values, "total": df["TotalVolume"].values}))
    x = pd.concat([old] + new, ignore_index=True) if new else old
    if len(x):
        x = x.drop_duplicates(["date", "ticker"], keep="last")
        days = sorted(x["date"].unique())[-FINRA_DAYS:]
        x = x[x["date"].isin(days)].sort_values(["date", "ticker"])
        x[["short", "total"]] = x[["short", "total"]].astype("float32")
    print(f"[数据中心] FINRA 新增 {len(new)} 天，共 {x['date'].nunique() if len(x) else 0} 天")
    return x.reset_index(drop=True)


def main(argv: list[str]) -> int:
    panel_path, out = Path(argv[0]), Path(argv[1])
    prev = Path(argv[2]) if len(argv) > 2 else None
    out.mkdir(parents=True, exist_ok=True)
    panel = pd.read_pickle(panel_path)
    f = features(panel)
    f.to_parquet(out / "stock_features.parquet", index=False, compression="zstd")
    print(f"[数据中心] 特征：{f['ticker'].nunique()} 只 × {f['date'].nunique()} 天 = {len(f)} 行")
    tickers = sorted(f["ticker"].unique())
    fs = finra(tickers, prev)
    if len(fs):
        fs.to_parquet(out / "finra_short.parquet", index=False, compression="zstd")
        # 暗池仓位（用户 2026-12-06：“暗池数据太重要了”“接通”）：全部股票逐日 → Release；最新一天 → 仓库 data/darkpool_position/latest.csv
        from quant_lab import dp_position as dpp  # noqa: PLC0415
        dp = dpp.compute(fs, f[["date", "ticker", "收盘"]])
        dp.to_parquet(out / "darkpool_position.parquet", index=False, compression="zstd")
        last = dpp.latest(dp)
        d = ROOT / "data" / "darkpool_position"
        d.mkdir(parents=True, exist_ok=True)
        cols = ["date", "ticker", "收盘", "short", "total", "卖空占比", "净卖空", "净卖空$", "暗池仓位", "暗池仓位$", "卖空均值", "W3方向", "净卖空方向"]
        last[[c for c in cols if c in last]].round(4).to_csv(d / "latest.csv", index=False)
        print(f"[数据中心] 暗池仓位：{last['ticker'].nunique()} 只，最新 {last['date'].max():%Y-%m-%d}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
