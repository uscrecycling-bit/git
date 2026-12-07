"""加密货币数据中心（用户 2026-12-07：“做”）。在 GitHub Actions 上跑，每天全量重取（请求很少）。

来源（全部免费公开接口，不用密钥）：
  Coinbase Exchange   BTC-USD / ETH-USD 日线 + 真实成交量（2015 / 2016 起），UTC 切日
  CoinMetrics 社区版   链上：活跃地址、交易数、算力、市值、MVRV（2010 起；拿不到的指标跳过，不补造）
  Deribit             DVOL（BTC / ETH 30 天隐含波动率指数，2021 起）、永续合约资金费率（按 UTC 日加总）
输出：data/crypto/btc_daily.csv、eth_daily.csv（每天一行，列缺就留空）。
现货 ETF 资金流没有免费可靠来源，暂不做（不用成交量冒充资金流）。
时点：都是 UTC 日收盘后的数；对美股收盘信号，用前一个完整 UTC 日（不用同一天）。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "crypto"
HDR = {"User-Agent": "SQRC research (github actions)"}
CM_METRICS = ["AdrActCnt", "TxCnt", "HashRate", "CapMrktCurUSD", "CapMVRVCur", "SplyCur"]
CM_NAMES = {"AdrActCnt": "活跃地址", "TxCnt": "交易数", "HashRate": "算力", "CapMrktCurUSD": "市值",
            "CapMVRVCur": "MVRV", "SplyCur": "流通量"}


def _get(url, params=None, tries=3):
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers=HDR, timeout=60)
            if r.status_code == 429:
                time.sleep(5 * (i + 1))
                continue
            return r
        except Exception as e:  # noqa: BLE001
            print(f"[加密] {url.split('/')[2]} 异常 {type(e).__name__}")
            time.sleep(3 * (i + 1))
    return None


# ---------- Coinbase ----------
def parse_coinbase(rows: list) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    d = pd.DataFrame(rows, columns=["t", "Low", "High", "Open", "Close", "Volume"])
    d["date"] = pd.to_datetime(d["t"], unit="s").dt.normalize()
    return d.drop(columns="t").drop_duplicates("date").set_index("date").sort_index()


def coinbase(product: str, start: str) -> pd.DataFrame:
    parts, s = [], pd.Timestamp(start)
    end = pd.Timestamp.utcnow().tz_localize(None).normalize()
    while s < end:
        e = min(s + pd.Timedelta(days=299), end)
        r = _get(f"https://api.exchange.coinbase.com/products/{product}/candles",
                 {"granularity": 86400, "start": s.isoformat(), "end": e.isoformat()})
        if r is not None and r.status_code == 200:
            parts.append(parse_coinbase(r.json()))
        else:
            print(f"[Coinbase] {product} {s.date()} HTTP {getattr(r, 'status_code', '—')}")
        s = e + pd.Timedelta(days=1)
        time.sleep(.4)
    x = pd.concat([p for p in parts if len(p)]) if parts else pd.DataFrame()
    x = x[~x.index.duplicated(keep="last")].sort_index() if len(x) else x
    if len(x):
        x = x[x.index < end]                       # 今天还没收完的 UTC 日不要
        print(f"[Coinbase] {product}：{x.index[0].date()} ~ {x.index[-1].date()}，{len(x)} 天")
    return x


# ---------- CoinMetrics ----------
def parse_cm(js: dict) -> pd.DataFrame:
    d = pd.DataFrame(js.get("data", []))
    if d.empty:
        return d
    d["date"] = pd.to_datetime(d["time"]).dt.tz_localize(None).dt.normalize()
    keep = [m for m in CM_METRICS if m in d.columns]
    out = d.set_index("date")[keep].apply(pd.to_numeric, errors="coerce")
    return out.rename(columns=CM_NAMES)


def coinmetrics(asset: str) -> pd.DataFrame:
    url = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
    got = []
    for m in CM_METRICS:                          # 逐个取：社区版没有的指标会 403，跳过
        parts, token = [], None
        while True:
            p = {"assets": asset, "metrics": m, "frequency": "1d", "page_size": 10000, "start_time": "2010-01-01"}
            if token:
                p["next_page_token"] = token
            r = _get(url, p)
            if r is None or r.status_code != 200:
                print(f"[CoinMetrics] {asset} {m} 拿不到（HTTP {getattr(r, 'status_code', '—')}），留空")
                break
            js = r.json()
            parts.append(parse_cm(js))
            token = js.get("next_page_token")
            if not token:
                break
            time.sleep(.7)
        if parts and any(len(p) for p in parts):
            got.append(pd.concat(parts))
        time.sleep(.7)
    if not got:
        return pd.DataFrame()
    x = pd.concat(got, axis=1)
    x = x.groupby(level=0).last().sort_index()
    print(f"[CoinMetrics] {asset}：{list(x.columns)}，{x.index[0].date()} ~ {x.index[-1].date()}")
    return x


# ---------- Deribit ----------
def deribit_dvol(cur: str) -> pd.Series:
    url = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
    end = int(pd.Timestamp.utcnow().timestamp() * 1000)
    start = int(pd.Timestamp("2021-03-01", tz="UTC").timestamp() * 1000)
    rows, e = [], end
    while e > start:
        r = _get(url, {"currency": cur, "start_timestamp": start, "end_timestamp": e, "resolution": "1D"})
        if r is None or r.status_code != 200:
            print(f"[Deribit] DVOL {cur} HTTP {getattr(r, 'status_code', '—')}")
            break
        res = r.json().get("result", {})
        data = res.get("data", [])
        if not data:
            break
        rows += data
        cont = res.get("continuation")
        if not cont or cont >= e:
            break
        e = cont
        time.sleep(.3)
    if not rows:
        return pd.Series(dtype=float, name="DVOL")
    d = pd.DataFrame(rows, columns=["ts", "o", "h", "l", "c"])
    s = pd.Series(d["c"].astype(float).values, index=pd.to_datetime(d["ts"], unit="ms").dt.normalize(), name="DVOL")
    s = s[~s.index.duplicated(keep="last")].sort_index()
    s = s[s.index < pd.Timestamp.utcnow().tz_localize(None).normalize()]   # 今天没收完的不要
    print(f"[Deribit] DVOL {cur}：{s.index[0].date()} ~ {s.index[-1].date()}，{len(s)} 天")
    return s


def deribit_funding(cur: str) -> pd.Series:
    """永续资金费率：按小时记录，加总成 UTC 日（正 = 多头付钱给空头，偏贪婪）。"""
    url = "https://www.deribit.com/api/v2/public/get_funding_rate_history"
    end = pd.Timestamp.utcnow().tz_localize(None).normalize()
    s, rows = pd.Timestamp("2021-01-01"), []
    while s < end:
        e = min(s + pd.Timedelta(days=30), end)
        r = _get(url, {"instrument_name": f"{cur}-PERPETUAL", "start_timestamp": int(s.tz_localize("UTC").timestamp() * 1000),
                       "end_timestamp": int(e.tz_localize("UTC").timestamp() * 1000)})
        if r is not None and r.status_code == 200:
            rows += r.json().get("result", [])
        s = e
        time.sleep(.3)
    if not rows:
        print(f"[Deribit] 资金费率 {cur} 拿不到")
        return pd.Series(dtype=float, name="资金费率日")
    d = pd.DataFrame(rows)
    col = "interest_1h" if "interest_1h" in d else next(c for c in d.columns if "interest" in c)
    d["date"] = pd.to_datetime(d["timestamp"], unit="ms").dt.normalize()
    d = d.drop_duplicates("timestamp")
    out = d.groupby("date")[col].sum().rename("资金费率日")
    out = out[out.index < end]
    print(f"[Deribit] 资金费率 {cur}：{out.index[0].date()} ~ {out.index[-1].date()}")
    return out


def build(product: str, cm_asset: str, cur: str, start: str) -> pd.DataFrame:
    px = coinbase(product, start)
    cm = coinmetrics(cm_asset)
    dv, fu = deribit_dvol(cur), deribit_funding(cur)
    x = pd.concat([px, cm, dv, fu], axis=1).sort_index()
    x = x[x.index >= pd.Timestamp("2010-07-01")]
    x.index.name = "日期"
    return x


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    ok = 0
    for name, product, asset, cur, start in (("btc", "BTC-USD", "btc", "BTC", "2015-07-20"),
                                             ("eth", "ETH-USD", "eth", "ETH", "2016-05-18")):
        x = build(product, asset, cur, start)
        if x.empty:
            print(f"[加密] {name} 什么都没取到，保留旧文件")
            continue
        path = OUT / f"{name}_daily.csv"
        if path.exists():                          # 某个来源这次失败时，保留旧文件里它的列
            old = pd.read_csv(path, index_col=0, parse_dates=True)
            for c in old.columns:
                if c not in x.columns or x[c].notna().sum() < old[c].notna().sum() * .9:
                    x[c] = x[c].combine_first(old[c]) if c in x.columns else old[c]
        x.round(6).to_csv(path)
        ok += 1
        print(f"[加密] {path.name}：{len(x)} 行，列 {list(x.columns)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
