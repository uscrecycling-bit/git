"""机构式多因子股票模型。

结构与机构量化团队一致，分四层：

1. Alpha 模型
   五类因子，每类由多个指标组成（指标需要 SEC 财报时，没有财报就自动跳过）：
     价值 VALUE     盈利收益率 E/P、账面市值比 B/P、销售收益率 S/P
     质量 QUALITY   毛利/总资产（Novy-Marx 毛利能力）、ROE、毛利率稳定性
     成长 GROWTH    营收 1 年增速、营收 3 年年化增速
     动量 MOMENTUM  12 个月收益（跳过最近 1 个月）
     低风险 LOWRISK  −1 年波动率、−1 年 beta
   处理流程（每个调仓日、每个指标）：
     去极值（截到 1%~99% 分位）→ 行业内标准化（行业中性）→ 类内平均 → 再次行业内标准化
   合成：五类等权（默认，最稳健），或按"过去已实现的月度 IC"前进式加权。

2. 风险控制
   - 流动性过滤：剔除股价 < $5、或 3 个月日均成交额处于后 10% 的股票
   - 行业中性：每个行业内部选股，行业权重 = 该行业在可投资池中的占比
   - 单只上限（默认 3%）
   - 可选波动率目标：组合过去 3 个月波动超过目标时按比例降仓

3. 组合构建
   - 每月最后一个交易日出信号，下一交易日开盘调仓
   - 每个行业选分数前 20%；已持有的只要还在前 30% 就继续持有（换手缓冲）
   - 行业内按逆波动率加权（波动越低权重越高）
   - 月内持仓随价格自然漂移，下次调仓时按实际漂移后的权重计算换手

4. 交易成本模型
   按流动性分档：成交额前 1/3 每边 5 个基点，中间 8 个，后 1/3 15 个。

所有计算只使用当时可得的数据。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

UNIVERSE_URL = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"

COMPOSITES = {
    "VALUE": ["E/P", "B/P", "S/P", "股息率"],
    "QUALITY": ["GP/A", "ROE", "GM稳定"],
    "GROWTH": ["营收增速1年", "营收增速3年"],
    "MOMENTUM": ["动量12-1", "52周高点"],
    "LOWRISK": ["低波动", "低beta", "低特质波动", "低MAX"],
    "MONEYFLOW": ["净流入21日", "CMF20", "MFI14", "成交额异常", "非流动性"],
}
# 只做研究报告、不进模型的指标
RESEARCH_ONLY = ["反转1月"]


# ====================== 数据 ======================

def load_universe(url: str = UNIVERSE_URL) -> pd.DataFrame:
    """S&P 500 当前成分股（代码、行业、CIK）。

    注意：这是"今天"的名单，不含历史上被剔除或退市的公司，回测会有幸存者偏差。
    数据来源：datasets/s-and-p-500-companies（整理自 Wikipedia，CC-BY-SA 4.0）。
    """
    df = pd.read_csv(url)
    df = df.rename(columns={"Symbol": "ticker", "GICS Sector": "sector", "CIK": "cik", "Security": "name"})
    df["yf"] = df["ticker"].str.replace(".", "-", regex=False)  # BRK.B → BRK-B（雅虎格式）
    return df[["ticker", "yf", "name", "sector", "cik"]]


def price_source() -> str:
    """Return the configured source, keeping the legacy default when unset."""
    import os

    from quant_lab import alpaca_data as ad

    source = os.getenv("PRICE_SOURCE")
    if source in (None, "", "cache"):
        source = "alpaca_spliced" if ad.has_keys() else "yahoo"
    if source not in {"alpaca", "alpaca_spliced", "yahoo"}:
        raise ValueError(f"未知 PRICE_SOURCE：{source}")
    return source


def download_prices(tickers: list[str], start: str, end: str | None = None, chunk: int = 100,
                    *, use_cache: bool = True) -> dict[str, pd.DataFrame]:
    """批量下载日线，返回宽表：
    Open / Close   复权价（含分红和拆股调整），用来算收益
    RawClose       原始收盘价，用来算股息率和最低股价过滤
    Dividends      每股分红（除息日记录），按历史时点可用
    Volume         成交量
    PRICE_SOURCE=alpaca 只用 Alpaca SIP；alpaca_spliced 允许用 Yahoo 补齐 2016 年以前。
    """
    import os

    from quant_lab import alpaca_data as ad

    source = price_source()
    requested = os.getenv("PRICE_SOURCE")
    cache = os.getenv("PRICE_CACHE") if use_cache else None
    if cache and os.path.exists(cache):
        required = source if requested != "cache" and (requested or ad.has_keys()) else None
        try:
            return _from_cache(cache, tickers, start, end, required)
        except ValueError as exc:
            if source.startswith("alpaca") and not ad.has_keys():
                raise
            print(f"[缓存] {exc}，重新从 {source} 下载")
    if source == "alpaca":
        if not ad.has_keys():
            raise ValueError("Alpaca 单源需要有效的 Alpaca 缓存或 Alpaca 授权")
        print("[数据源] Alpaca SIP 单源（2016 起）")
        return ad.daily_panel(tickers, start, end)
    if source == "alpaca_spliced":
        return _download_alpaca_spliced(tickers, start, end, chunk)
    return _download_yahoo(tickers, start, end, chunk)


def _from_cache(path, tickers, start, end, required_source=None):
    """离线模式（Codex 等无网环境）：从预取的面板缓存里按股票和日期切片。缺的股票会提示。"""
    cached = pd.read_pickle(path)
    metadata = cached.get("metadata", {})
    source = metadata.get("source") if metadata.get("version") == 1 else None
    if not metadata:
        import json
        from pathlib import Path

        try:
            with Path(path).with_suffix(".meta.json").open(encoding="utf-8") as sidecar:
                legacy = json.load(sidecar)
            legacy_source = legacy.get("source") if isinstance(legacy, dict) else None
        except (OSError, ValueError):
            legacy_source = None
        # v3.1 used the name `alpaca` for a history that could include Yahoo.
        source = {"alpaca": "alpaca_spliced", "yahoo": "yahoo"}.get(legacy_source)
    if required_source and source != required_source:
        raise ValueError(f"缓存来源为 {source or '未知'}，需要 {required_source}")
    panel = cached.get("prices", cached)
    if required_source == "alpaca":
        from quant_lab.alpaca_data import ALPACA_START

        if (metadata.get("feed") != "SIP" or metadata.get("adjustment") != "splits_and_dividends"
                or panel["Close"].empty or panel["Close"].index.min() < ALPACA_START):
            raise ValueError("缓存的 Alpaca feed、复权口径或历史区间无法验证")
    have = [t for t in tickers if t in panel["Close"].columns]
    miss = sorted(set(tickers) - set(have))
    if miss:
        print(f"[缓存] 缺 {len(miss)} 只：{miss[:10]}{' …' if len(miss) > 10 else ''}")
    out = {}
    for k, df in panel.items():
        df = df.loc[pd.Timestamp(start):, have]
        if end is not None:
            df = df.loc[:pd.Timestamp(end)]
        out[k] = df
    print(f"[数据源] 缓存 {source or '来源未标记'}：{len(have)}/{len(tickers)} 只")
    return out


def _download_alpaca_spliced(tickers, start, end, chunk):
    """2016 起用 Alpaca（官方 SIP 数据，含部分退市股）；更早的部分用雅虎补，并在衔接日按比例对齐。"""
    from quant_lab import alpaca_data as ad

    alp = ad.daily_panel(list(tickers), start, end)
    print(f"[数据源] Alpaca：{alp['Close'].shape[1]}/{len(tickers)} 只有数据，"
          f"{alp['Close'].index.min():%Y-%m-%d} 起")
    if pd.Timestamp(start) >= ad.ALPACA_START:
        return alp
    cut = ad.ALPACA_START
    try:
        yh = _download_yahoo(tickers, start, (cut + pd.Timedelta(days=10)).strftime("%Y-%m-%d"), chunk)
    except Exception as e:  # noqa: BLE001
        print(f"[数据源] 雅虎补 {start}~2016 失败（{e}），只用 Alpaca")
        return alp
    out = {}
    for k in alp:
        a = alp[k]
        y = yh.get(k, pd.DataFrame()).reindex(columns=a.columns.union(yh.get(k, pd.DataFrame()).columns))
        a = a.reindex(columns=y.columns)
        if k in ("Open", "High", "Low", "Close", "RawClose"):
            base = "Close" if k != "RawClose" else "RawClose"
            ya, aa = yh[base].reindex(columns=a.columns), alp[base].reindex(columns=a.columns)
            common = ya.index.intersection(aa.index)
            ratio = (aa.loc[common] / ya.loc[common]).median() if len(common) else pd.Series(1.0, index=a.columns)
            y = y.mul(ratio.fillna(1.0), axis=1)
        out[k] = pd.concat([y[y.index < cut], a[a.index >= cut]]).sort_index()
    print(f"[数据源] 2016 年以前用雅虎补齐，共 {out['Close'].shape[1]} 只")
    return out


def _download_yahoo(tickers, start, end, chunk):
    import yfinance as yf

    keys = ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends"]
    parts = {k: [] for k in keys}
    for i in range(0, len(tickers), chunk):
        batch = tickers[i : i + chunk]
        raw = yf.download(batch, start=start, end=end, auto_adjust=False, actions=True,
                          progress=False, group_by="column", threads=True)
        for k in keys:
            if k not in raw.columns.get_level_values(0):
                continue
            block = raw[k]
            if isinstance(block, pd.Series):
                block = block.to_frame(batch[0])
            parts[k].append(block)
    out = {k: pd.concat(v, axis=1).sort_index() for k, v in parts.items() if v}
    adj = out["Adj Close"] / out["Close"]
    return {
        "Open": out["Open"] * adj,
        "High": out["High"] * adj,
        "Low": out["Low"] * adj,
        "Close": out["Adj Close"],
        "RawClose": out["Close"],
        "Dividends": out.get("Dividends", pd.DataFrame(0.0, index=adj.index, columns=adj.columns)).fillna(0.0),
        "Volume": out["Volume"],
    }


# ====================== 因子 ======================

def price_factors(close: pd.DataFrame, market: pd.Series, volume: pd.DataFrame | None = None,
                  raw_close: pd.DataFrame | None = None, dividends: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """只用价格、成交量和分红就能算的因子，全部按历史时点可得。"""
    ret = close.pct_change(fill_method=None)
    mret = market.reindex(close.index).pct_change(fill_method=None)
    w = 252
    mean_x = ret.rolling(w, min_periods=126).mean()
    mean_m = mret.rolling(w, min_periods=126).mean()
    cov = ret.mul(mret, axis=0).rolling(w, min_periods=126).mean() - mean_x.mul(mean_m, axis=0)
    var_m = mret.rolling(w, min_periods=126).var(ddof=0)
    var_x = ret.rolling(w, min_periods=126).var(ddof=0)
    beta = cov.div(var_m, axis=0)
    idio_var = (var_x - beta.pow(2).mul(var_m, axis=0)).clip(lower=0)
    out = {
        "动量12-1": close.shift(21) / close.shift(252) - 1,
        "52周高点": close / close.rolling(w, min_periods=126).max(),  # 越接近一年高点越强
        "低波动": -ret.rolling(w, min_periods=126).std(),
        "低beta": -beta,
        "低特质波动": -np.sqrt(idio_var),                            # 扣掉市场部分后的波动
        "低MAX": -ret.rolling(21, min_periods=15).max(),              # 上个月最大单日涨幅（彩票型股票）
        "反转1月": -(close / close.shift(21) - 1),
    }
    if raw_close is not None and dividends is not None:
        ttm = dividends.reindex_like(raw_close).fillna(0.0).rolling(w, min_periods=1).sum()
        out["股息率"] = ttm / raw_close.where(raw_close > 0)       # 过去 12 个月分红 / 当前股价
    if volume is not None and raw_close is not None:
        dollar = (raw_close * volume).where(lambda x: x > 0)
        out["非流动性"] = (ret.abs() / dollar).rolling(63, min_periods=40).mean() * 1e9  # Amihud
    return out


def money_flow_factors(close: pd.DataFrame, volume: pd.DataFrame, high: pd.DataFrame | None = None,
                       low: pd.DataFrame | None = None, raw_close: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """资金流（6A 里的 MA）：成交量和价格结合，衡量资金是在流入还是流出。约定：数值越大 = 流入越多。

    净流入21日  过去 21 天"上涨日成交量 − 下跌日成交量"占总成交量的比例（OBV 的标准化版本）
    CMF20       蔡金资金流：收盘价在当天高低区间的位置 × 成交量，20 天累计后除以总成交量
    MFI14       资金流量指数：典型价格上涨日的成交额占比，0~100
    成交额异常   近 21 天日均成交额相对过去一年的对数比（放量为正）
    非流动性     Amihud：|收益| ÷ 成交额，流动性越差数值越大（学术上有流动性溢价）
    """
    out = {}
    vol = volume.reindex_like(close).astype(float)
    ret = close.pct_change(fill_method=None)
    signed = np.sign(ret) * vol
    out["净流入21日"] = signed.rolling(21, min_periods=15).sum() / vol.rolling(21, min_periods=15).sum().replace(0, np.nan)
    px_for_value = raw_close.reindex_like(close) if raw_close is not None else close
    dollar = (px_for_value * vol).where(lambda x: x > 0)
    out["成交额异常"] = np.log(dollar.rolling(21, min_periods=15).mean() / dollar.rolling(252, min_periods=126).mean())
    out["非流动性"] = (ret.abs() / dollar).rolling(63, min_periods=40).mean() * 1e9
    if high is not None and low is not None:
        h, l = high.reindex_like(close), low.reindex_like(close)
        rng = (h - l).where(lambda x: x > 0)
        mfm = ((close - l) - (h - close)) / rng  # 收盘位置：+1 收在最高，−1 收在最低
        out["CMF20"] = (mfm * vol).rolling(20, min_periods=15).sum() / vol.rolling(20, min_periods=15).sum().replace(0, np.nan)
        tp = (h + l + close) / 3
        flow = tp * vol
        up = flow.where(tp > tp.shift(1), 0.0)
        dn = flow.where(tp < tp.shift(1), 0.0)
        pos, neg = up.rolling(14, min_periods=10).sum(), dn.rolling(14, min_periods=10).sum()
        out["MFI14"] = 100 * pos / (pos + neg).replace(0, np.nan)
    return out


def fundamental_factors(
    annual_by_ticker: dict[str, pd.DataFrame], close: pd.DataFrame, dates: pd.DatetimeIndex
) -> dict[str, pd.DataFrame]:
    """由年报计算估值、质量、成长指标。只在 dates（调仓日）上计算，按申报日次日起可用。"""
    names = ["E/P", "B/P", "S/P", "GP/A", "ROE", "GM稳定", "营收增速1年", "营收增速3年"]
    out = {n: pd.DataFrame(np.nan, index=dates, columns=close.columns) for n in names}
    px = close.reindex(dates)
    for tk, a in annual_by_ticker.items():
        if tk not in close.columns or a is None or a.empty or "filed" not in a:
            continue
        a = a.dropna(subset=["filed"]).sort_values("fiscal_end").copy()
        for col in ["revenue", "gross_profit", "net_income", "equity", "assets", "shares"]:
            if col not in a:
                a[col] = np.nan
        gm = a["gross_profit"] / a["revenue"]
        a["gm_std"] = -gm.rolling(3, min_periods=3).std()
        a["roe"] = a["net_income"] / ((a["equity"] + a["equity"].shift(1)) / 2).where(lambda x: x > 0)
        a["gpa"] = a["gross_profit"] / a["assets"].where(a["assets"] > 0)
        a["g1"] = a["revenue"] / a["revenue"].shift(1) - 1
        a["g3"] = (a["revenue"] / a["revenue"].shift(3)) ** (1 / 3) - 1
        a = a.sort_values("filed")
        pit = a.set_index(a["filed"] + pd.Timedelta(days=1))
        pit = pit[~pit.index.duplicated(keep="last")]
        pit = pit.reindex(pit.index.union(dates)).ffill().reindex(dates)
        mcap = px[tk] * pit["shares"]
        mcap = mcap.where(mcap > 0)
        out["E/P"][tk] = pit["net_income"] / mcap
        out["B/P"][tk] = pit["equity"] / mcap
        out["S/P"][tk] = pit["revenue"] / mcap
        out["GP/A"][tk] = pit["gpa"]
        out["ROE"][tk] = pit["roe"]
        out["GM稳定"][tk] = pit["gm_std"]
        out["营收增速1年"][tk] = pit["g1"]
        out["营收增速3年"][tk] = pit["g3"]
    return out


# ====================== 标准化 ======================

def winsorize(df: pd.DataFrame, lo: float = 0.01, hi: float = 0.99) -> pd.DataFrame:
    q_lo = df.quantile(lo, axis=1)
    q_hi = df.quantile(hi, axis=1)
    return df.clip(lower=q_lo, upper=q_hi, axis=0)


def sector_neutral_z(df: pd.DataFrame, sectors: pd.Series, min_names: int = 3) -> pd.DataFrame:
    """每个日期、每个行业内部做标准化：减行业均值、除以行业标准差。"""
    out = pd.DataFrame(np.nan, index=df.index, columns=df.columns)
    for sec, cols in sectors.groupby(sectors).groups.items():
        cols = [c for c in cols if c in df.columns]
        if not cols:
            continue
        sub = df[cols]
        n = sub.notna().sum(axis=1)
        z = sub.sub(sub.mean(axis=1), axis=0).div(sub.std(axis=1), axis=0)
        out[cols] = z.where(n >= min_names, axis=0)
    return out.clip(-3, 3)


def build_alpha(
    raw: dict[str, pd.DataFrame],
    sectors: pd.Series,
    composite_weights: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """原始指标 → 各类综合分 → 总分（都是行业中性的 z 值）。"""
    comps = {}
    for comp, members in COMPOSITES.items():
        zs = [sector_neutral_z(winsorize(raw[m]), sectors) for m in members if m in raw and raw[m].notna().any().any()]
        if not zs:
            continue
        avg = pd.concat(zs).groupby(level=0).mean().reindex(zs[0].index)
        comps[comp] = sector_neutral_z(avg, sectors)
    if not comps:
        raise ValueError("没有可用的因子")
    weights = composite_weights or {k: 1.0 for k in comps}
    total, wsum = None, None
    for k, z in comps.items():
        w = weights.get(k, 0.0)
        if isinstance(w, pd.Series):  # 随时间变化的权重
            c, n = z.fillna(0).mul(w, axis=0), z.notna().astype(float).mul(w, axis=0)
        else:
            c, n = z.fillna(0) * w, z.notna().astype(float) * w
        total = c if total is None else total + c
        wsum = n if wsum is None else wsum + n
    alpha = sector_neutral_z(total / wsum.replace(0, np.nan), sectors)
    return alpha, comps


# ====================== 评估工具 ======================

def period_returns(open_px: pd.DataFrame, rebal_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """每个调仓日 → 下一个调仓周期的收益（次日开盘买入，下一次调仓次日开盘卖出）。"""
    idx = open_px.index
    pos = idx.searchsorted(rebal_dates, side="right")  # 调仓日的下一个交易日
    rows = {}
    for i, d in enumerate(rebal_dates[:-1]):
        a, b = pos[i], pos[i + 1]
        if b < len(idx):
            rows[d] = open_px.iloc[b] / open_px.iloc[a] - 1
    return pd.DataFrame(rows).T


def monthly_ic(score: pd.DataFrame, fwd: pd.DataFrame) -> pd.Series:
    common = score.index.intersection(fwd.index)
    ic = {}
    for d in common:
        x, y = score.loc[d], fwd.loc[d]
        ok = x.notna() & y.notna()
        if ok.sum() >= 30:
            ic[d] = x[ok].rank().corr(y[ok].rank())
    return pd.Series(ic, dtype=float)


def ic_summary(tables: dict[str, pd.DataFrame], fwd: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for k, t in tables.items():
        ic = monthly_ic(t, fwd)
        if len(ic) < 6:
            continue
        rows[k] = {"月度IC均值": ic.mean(), "IC标准差": ic.std(), "ICIR(年化)": ic.mean() / ic.std() * np.sqrt(12),
                   "t值": ic.mean() / ic.std() * np.sqrt(len(ic)), "IC>0比例": (ic > 0).mean(), "月数": len(ic)}
    return pd.DataFrame(rows).T


def quintile_returns(score: pd.DataFrame, fwd: pd.DataFrame, sectors: pd.Series, q: int = 5) -> pd.DataFrame:
    """行业内分五组，每组等权，返回每月各组收益和"第 5 组 − 第 1 组"多空收益。"""
    rows = {}
    for d in score.index.intersection(fwd.index):
        s, r = score.loc[d], fwd.loc[d]
        ok = s.notna() & r.notna()
        if ok.sum() < q * 10:
            continue
        s, r = s[ok], r[ok]
        grp = pd.Series(np.nan, index=s.index)
        for sec, cols in sectors.reindex(s.index).groupby(sectors.reindex(s.index)).groups.items():
            ss = s[cols]
            if len(ss) >= q:
                grp[cols] = pd.qcut(ss.rank(method="first"), q, labels=False) + 1
        rows[d] = r.groupby(grp).mean()
    out = pd.DataFrame(rows).T.sort_index()
    out.columns = [f"Q{int(c)}" for c in out.columns]
    out = out.reindex(columns=[f"Q{i}" for i in range(1, q + 1)])  # 数据少时某组可能缺失
    out["多空Q5-Q1"] = out[f"Q{q}"] - out["Q1"]
    return out


def quintile_summary(qr: pd.DataFrame) -> pd.Series:
    ls = qr["多空Q5-Q1"].dropna()
    return pd.Series({
        **{f"{c}年化": (1 + qr[c].mean()) ** 12 - 1 for c in qr.columns if c.startswith("Q")},
        "多空年化": (1 + ls.mean()) ** 12 - 1,
        "多空t值": ls.mean() / ls.std() * np.sqrt(len(ls)) if ls.std() > 0 else np.nan,
        "多空胜率": (ls > 0).mean(),
        "单调性": qr[[c for c in qr.columns if c.startswith("Q")]].mean().rank().corr(
            pd.Series(range(1, sum(c.startswith("Q") for c in qr.columns) + 1),
                      index=[c for c in qr.columns if c.startswith("Q")])),
    })


def walk_forward_weights(comps: dict[str, pd.DataFrame], fwd: pd.DataFrame, min_months: int = 24) -> dict[str, pd.Series]:
    """前进式权重：每个调仓日，只用"之前已经实现"的月度 IC 均值（负数记 0）。"""
    ics = pd.DataFrame({k: monthly_ic(v, fwd) for k, v in comps.items()})
    dates = next(iter(comps.values())).index
    ics = ics.reindex(dates)
    # 第 d 期的收益要到下一个调仓日的"次日开盘"才实现，而下一个信号在调仓日收盘就要出，
    # 所以要再多等一期：用 shift(2)
    known = ics.shift(2)
    mean_ic = known.expanding(min_periods=min_months).mean().clip(lower=0)
    ready = mean_ic.notna().any(axis=1)
    mean_ic = mean_ic.fillna(0.0)  # 没有 IC 的类别（如数据缺失）权重为 0
    total = mean_ic.sum(axis=1).where(ready, 0.0)
    eq = 1.0 / len(comps)
    w = mean_ic.div(total.replace(0, np.nan), axis=0)
    w = w.where(total > 0).fillna(eq)
    return {k: w[k] for k in comps}


# ====================== 组合构建 ======================

@dataclass
class ProConfig:
    select_pct: float = 0.20       # 每个行业选前 20%
    keep_pct: float = 0.30         # 已持有的在前 30% 内就保留
    max_weight: float = 0.03       # 单只上限
    min_price: float = 5.0
    liquidity_cut: float = 0.10    # 剔除成交额最低的 10%
    vol_target: float | None = None  # 如 0.15 表示年化 15% 波动目标
    composite_weights: dict = field(default_factory=dict)  # 空 = 等权
    walk_forward: bool = False     # True = 按已实现 IC 前进式加权


def eligible_mask(close: pd.DataFrame, volume: pd.DataFrame, dates, cfg: ProConfig) -> pd.DataFrame:
    dv = (close * volume).rolling(63, min_periods=40).mean().reindex(dates)
    px = close.reindex(dates)
    cut = dv.quantile(cfg.liquidity_cut, axis=1)
    return (px >= cfg.min_price) & dv.ge(cut, axis=0) & dv.notna()


def cost_bps_table(close: pd.DataFrame, volume: pd.DataFrame, dates) -> pd.DataFrame:
    dv = (close * volume).rolling(63, min_periods=40).mean().reindex(dates)
    rank = dv.rank(axis=1, pct=True)
    return pd.DataFrame(np.select([rank >= 2 / 3, rank >= 1 / 3], [5.0, 8.0], 15.0),
                        index=dates, columns=close.columns).where(dv.notna(), 15.0)


def _cap(w: pd.Series, cap: float) -> pd.Series:
    """把超过上限的权重截到上限，多出来的按比例分给同组其他股票，反复直到都不超限。
    保持总和不变（行业内调用时，就不会改变行业总权重）。"""
    total = w.sum()
    if total <= 0:
        return w
    if cap * len(w) <= total:  # 股票太少，不可能全部满足上限，只能等权
        return pd.Series(total / len(w), index=w.index)
    w = w.copy()
    for _ in range(500):
        over = w > cap + 1e-12
        if not over.any():
            break
        excess = (w[over] - cap).sum()
        w[over] = cap
        under = w < cap - 1e-12
        if not under.any():
            break
        w[under] += excess * w[under] / w[under].sum()
    return w


def target_weights(alpha: pd.DataFrame, elig: pd.DataFrame, vol: pd.DataFrame,
                   sectors: pd.Series, cfg: ProConfig) -> pd.DataFrame:
    out = pd.DataFrame(0.0, index=alpha.index, columns=alpha.columns)
    held: set = set()
    for d in alpha.index:
        s = alpha.loc[d].where(elig.loc[d]).dropna()
        if len(s) < 50:
            held = set()
            continue
        sec = sectors.reindex(s.index)
        chosen = []
        sector_w = sec.value_counts(normalize=True)
        weights = {}
        for name, cols in sec.groupby(sec).groups.items():
            ss = s[cols]
            pct = ss.rank(pct=True, ascending=False)  # 1 名 = 最小值
            pick = set(pct[pct <= cfg.select_pct].index)
            keep = {t for t in held if t in pct.index and pct[t] <= cfg.keep_pct}
            names = set(pick | keep)
            # 最低分散度：行业里至少要选够能满足单只上限的数量
            need = int(np.ceil(sector_w[name] / cfg.max_weight)) + 1
            if len(names) < need:
                names |= set(pct.nsmallest(min(need, len(pct))).index)
            names = sorted(names)
            if not names:
                continue
            iv = 1 / vol.loc[d, names].replace(0, np.nan)
            iv = iv.fillna(iv.median() if iv.notna().any() else 1.0)
            # 行业内逆波动加权，并在行业内执行单只上限，保持行业权重不变
            for t, x in _cap(iv / iv.sum() * sector_w[name], cfg.max_weight).items():
                weights[t] = x
            chosen += names
        w = pd.Series(weights)
        out.loc[d, w.index] = w / w.sum()
        held = set(chosen)
    return out


def simulate(open_px: pd.DataFrame, targets: pd.DataFrame, cost_bps: pd.DataFrame,
             vol_target: float | None = None) -> tuple[pd.Series, pd.Series, pd.Series]:
    """按月持有、月内权重自然漂移的真实模拟。返回 (日收益, 每次调仓换手, 每期仓位比例)。"""
    idx = open_px.index
    r = (open_px.shift(-1) / open_px - 1)  # 第 t 天开盘 → 第 t+1 天开盘
    rebal = targets.index
    starts = idx.searchsorted(rebal, side="right")
    daily = pd.Series(0.0, index=idx)
    turnover, scales = {}, {}
    current = pd.Series(0.0, index=open_px.columns)
    hist = []
    for i, d in enumerate(rebal):
        a = starts[i]
        b = starts[i + 1] if i + 1 < len(rebal) else len(idx) - 1
        if a >= len(idx) - 1 or b <= a:
            continue
        tgt = targets.loc[d].fillna(0.0)
        scale = 1.0
        if vol_target and len(hist) >= 63:
            realized = np.std(hist[-63:]) * np.sqrt(252)
            scale = float(np.clip(vol_target / realized, 0.3, 1.0)) if realized > 0 else 1.0
        tgt = tgt * scale
        c_rate = cost_bps.loc[d].reindex(tgt.index).fillna(15.0) / 10_000
        # 实际成交额 = |扣费后净值 × 目标权重 − 现有持仓|，手续费从现金付；
        # 扣费后净值 E 满足 E = 1 − Σ c·|E·w − 现有|，迭代求解（买入、卖出、换仓都适用；Codex v3 复核）
        eq = 1.0
        for _ in range(8):
            eq = 1.0 - float((c_rate * (tgt * eq - current).abs()).sum())
        trade = (tgt * eq - current).abs()
        tc = 1.0 - eq
        turnover[d] = float(trade.sum()) / 2
        scales[d] = scale
        seg = r.iloc[a:b].fillna(0.0)
        growth = (1 + seg).cumprod()
        values = growth.mul(tgt * eq, axis=1)
        cash = eq * (1 - tgt.sum())
        port = values.sum(axis=1) + cash
        prev = pd.concat([pd.Series([1.0]), port.iloc[:-1].reset_index(drop=True)]).values
        dret = port.values / prev - 1
        daily.iloc[a:b] = dret
        hist.extend(dret.tolist())
        current = values.iloc[-1] / port.iloc[-1]
    first = idx[starts[0]] if len(starts) else idx[0]
    return daily.loc[first:].iloc[:-1], pd.Series(turnover), pd.Series(scales)


def performance(ret: pd.Series, bench: pd.Series | None = None) -> pd.Series:
    ret = ret.dropna()
    n = len(ret)
    eq = (1 + ret).cumprod()
    cagr = eq.iloc[-1] ** (252 / n) - 1
    vol = ret.std() * np.sqrt(252)
    out = {"年化收益": cagr, "年化波动": vol, "夏普": ret.mean() / ret.std() * np.sqrt(252),
           "最大回撤": (eq / eq.cummax() - 1).min(), "卡玛比率": cagr / abs((eq / eq.cummax() - 1).min())}
    if bench is not None:
        b = bench.reindex(ret.index).fillna(0)
        act = ret - b
        out["超额年化"] = act.mean() * 252
        out["跟踪误差"] = act.std() * np.sqrt(252)
        out["信息比率IR"] = act.mean() / act.std() * np.sqrt(252) if act.std() > 0 else np.nan
        cov = np.cov(ret, b)
        out["beta"] = cov[0, 1] / cov[1, 1] if cov[1, 1] > 0 else np.nan
    return pd.Series(out)


def yearly(rets: dict[str, pd.Series]) -> pd.DataFrame:
    return pd.DataFrame({k: (1 + v).groupby(v.index.year).prod() - 1 for k, v in rets.items()})


# ====================== 一键运行 ======================

@dataclass
class ProResult:
    raw: dict
    composites: dict
    alpha: pd.DataFrame
    eligible: pd.DataFrame
    targets: pd.DataFrame
    returns: pd.Series
    turnover: pd.Series
    scale: pd.Series
    fwd: pd.DataFrame
    rebal: pd.DatetimeIndex
    weights_used: dict


def run(px: dict[str, pd.DataFrame], market: pd.Series, sectors: pd.Series,
        annual_by_ticker: dict | None = None, cfg: ProConfig | None = None) -> ProResult:
    cfg = cfg or ProConfig()
    close, open_px, volume = px["Close"], px["Open"], px["Volume"]
    cols = [c for c in close.columns if c in sectors.index]
    close, open_px, volume = close[cols], open_px[cols], volume[cols]
    raw_close = px["RawClose"][cols] if "RawClose" in px else None
    dividends = px["Dividends"].reindex(columns=cols) if "Dividends" in px else None
    sectors = sectors.reindex(cols)

    last_day = close.index.to_series().groupby(close.index.to_period("M")).max()
    rebal = pd.DatetimeIndex(last_day.values)
    rebal = rebal[rebal >= close.index[0] + pd.Timedelta(days=380)]  # 至少一年历史后才开始

    pf = price_factors(close, market, volume, raw_close, dividends)
    high = px["High"][cols] if "High" in px else None
    low = px["Low"][cols] if "Low" in px else None
    pf.update(money_flow_factors(close, volume, high, low, raw_close))
    raw = {k: v.reindex(rebal) for k, v in pf.items()}
    if annual_by_ticker:
        raw.update(fundamental_factors(annual_by_ticker, close, rebal))
    elig = eligible_mask(raw_close if raw_close is not None else close, volume, rebal, cfg)
    raw = {k: v.where(elig) for k, v in raw.items()}

    fwd = period_returns(open_px, rebal)
    _, comps = build_alpha(raw, sectors)
    if cfg.composite_weights:
        weights = cfg.composite_weights
    elif cfg.walk_forward:
        weights = walk_forward_weights(comps, fwd)
    else:
        weights = {k: 1.0 for k in comps}
    alpha, comps = build_alpha(raw, sectors, weights)

    vol = (-pf["低波动"]).reindex(rebal)
    targets = target_weights(alpha, elig, vol, sectors, cfg)
    costs = cost_bps_table(raw_close if raw_close is not None else close, volume, rebal)
    rets, turnover, scale = simulate(open_px, targets, costs, cfg.vol_target)
    return ProResult(raw, comps, alpha, elig, targets, rets, turnover, scale, fwd, rebal, weights)


def equal_weight_benchmark(open_px: pd.DataFrame, elig: pd.DataFrame, cost_bps: float = 5.0) -> pd.Series:
    """基准：可投资池等权，每月再平衡（同样的流动性过滤、同样的模拟方式）。"""
    t = elig.astype(float)
    t = t.div(t.sum(axis=1), axis=0).fillna(0.0)
    costs = pd.DataFrame(cost_bps, index=t.index, columns=t.columns)
    return simulate(open_px[t.columns], t, costs)[0]
