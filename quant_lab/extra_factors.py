"""价格以外的候选因子：暗池（FINRA 场外卖空，2010 起）和 SEC 基本面（按申报日）。
给每月因子检验（examples/monthly_ic_data_center.py --finra --fundamentals）用，全部是候选，检验通过才有权重。

时点规则：
- FINRA 场外卖空 t 日晚上发布 → t 日收盘信号可用（与价格同一天截面），t+1 开盘入场。
- SEC 申报：只用申报日 **早于** 信号日的数据（申报当天不算，保守），超过 400 天没有新申报视为缺失。
注意：这里的“卖空”是场外卖空**成交量**，不是卖空持仓；净卖空是代理指标，不是机构仓位。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DP_NAMES = ["场外卖空占比20", "卖空占比变化5-60", "场外成交占比20", "场外占比变化20-120",
            "净卖空代理20", "暗池量异常z", "卖空占比价格相关60"]
FA_NAMES = ["SUE", "应计质量", "资产增长(低更好)", "盈利能力", "回购(股数减少)"]


def _wide(fin: pd.DataFrame, col: str, index, columns) -> pd.DataFrame:
    w = fin.pivot_table(index="date", columns="ticker", values=col, aggfunc="sum")
    w.columns = w.columns.str.replace(".", "-", regex=False)
    return w.reindex(index=index, columns=columns).astype("float32")


def darkpool_factors(fin: pd.DataFrame, close: pd.DataFrame, volume: pd.DataFrame) -> dict[str, pd.DataFrame]:
    fin = fin.copy()
    fin["date"] = pd.to_datetime(fin["date"])
    idx, cols = close.index, close.columns
    short = _wide(fin, "short", idx, cols)
    total = _wide(fin, "total", idx, cols)
    seen = total.notna()
    s20, t20 = short.rolling(20, min_periods=15).sum(), total.rolling(20, min_periods=15).sum()
    v20 = volume.where(seen).rolling(20, min_periods=15).sum()
    ratio = short / total.replace(0, np.nan)
    off = total / volume.replace(0, np.nan)
    ret = close.pct_change(fill_method=None)
    z_base = np.log(off.clip(lower=1e-4))
    return {
        "场外卖空占比20": s20 / t20.replace(0, np.nan),
        "卖空占比变化5-60": ratio.rolling(5, min_periods=4).mean() - ratio.rolling(60, min_periods=40).mean(),
        "场外成交占比20": t20 / v20.replace(0, np.nan),
        "场外占比变化20-120": off.rolling(20, min_periods=15).mean() - off.rolling(120, min_periods=80).mean(),
        "净卖空代理20": (2 * s20 - t20) / v20.replace(0, np.nan),
        "暗池量异常z": (z_base.rolling(5, min_periods=4).mean() - z_base.rolling(252, min_periods=120).mean())
                     / z_base.rolling(252, min_periods=120).std(),
        "卖空占比价格相关60": ratio.rolling(60, min_periods=40).corr(ret),
    }


def _asof(fund: pd.DataFrame, field: str, dates: pd.DatetimeIndex, columns, stale_days: int = 400) -> pd.DataFrame:
    """Use next-session availability when supplied; legacy rows retain strict filed < signal."""
    dates = pd.DatetimeIndex(dates)
    use_cols = ["ticker", "filed", "value"]
    use_cols += [c for c in ("period_end", "accession", "usable_from_session") if c in fund.columns]
    x = fund.loc[fund["field"].eq(field), use_cols].dropna(subset=["ticker", "filed", "value"]).copy()
    if x.empty:
        return pd.DataFrame(np.nan, index=dates, columns=columns, dtype="float32")
    x["filed"] = pd.to_datetime(x["filed"])
    if "usable_from_session" in x:
        usable = pd.to_datetime(x["usable_from_session"], errors="coerce")
        # Old cached rows have no acceptance/session provenance. Shift their filed date one
        # calendar day to preserve the existing strict '< signal date' rule on daily sessions.
        x["available"] = usable.fillna(x["filed"] + pd.Timedelta(days=1))
    else:
        x["available"] = x["filed"] + pd.Timedelta(days=1)
    ordering = ["ticker", "available", "filed"]
    if "period_end" in x:
        x["period_end"] = pd.to_datetime(x["period_end"], errors="coerce")
        ordering.append("period_end")
    if "accession" in x:
        ordering.append("accession")
    x = x.sort_values(ordering).drop_duplicates(["ticker", "available"], keep="last")
    val = x.pivot(index="available", columns="ticker", values="value")
    reported = x.pivot(index="available", columns="ticker", values="filed")
    v = val.sort_index().ffill().reindex(dates, method="ffill")
    w = reported.sort_index().ffill().reindex(dates, method="ffill")
    v.index = w.index = dates
    age = pd.DataFrame(np.repeat(dates.values[:, None], w.shape[1], 1), index=dates, columns=w.columns) - w
    v = v.where(age.le(pd.Timedelta(days=stale_days)))
    return v.reindex(columns=columns).astype("float32")


def fundamental_factors(fund: pd.DataFrame, dates: pd.DatetimeIndex, columns) -> dict[str, pd.DataFrame]:
    fund = fund.copy()
    fund["filed"] = pd.to_datetime(fund["filed"])
    out = {
        "SUE": _asof(fund, "SUE", dates, columns),
        "应计质量": _asof(fund, "应计质量", dates, columns),
        "资产增长(低更好)": _asof(fund, "资产增长", dates, columns),   # 源数据已取负
        "盈利能力": _asof(fund, "盈利能力", dates, columns),
    }
    sh = _asof(fund, "股数", dates, columns)
    sh_1y = _asof(fund, "股数", dates - pd.DateOffset(years=1), columns)
    sh_1y.index = dates
    out["回购(股数减少)"] = -np.log(sh / sh_1y.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
    return out

