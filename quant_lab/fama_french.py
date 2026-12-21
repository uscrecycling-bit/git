"""Fama-French 因子归因（机构评估业绩的标准做法）。

把策略的日收益对这些常见因子做回归：
  Mkt-RF 市场   SMB 小盘   HML 价值   RMW 盈利能力   CMA 保守投资   Mom 动量
回归的截距 alpha 就是"扣掉这些常见风格之后，剩下的真正选股能力"。
各因子的系数（暴露）告诉你策略其实押了哪些风格。

数据：Kenneth R. French Data Library（达特茅斯大学，免费公开）
https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
"""
from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd

BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FILES = {
    "ff5": "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
    "mom": "F-F_Momentum_Factor_daily_CSV.zip",
    "ind12": "12_Industry_Portfolios_daily_CSV.zip",
}
# French missing-value codes in the raw percent tables.
_MISSING = {-99.99, -999.0}


def parse_ff_csv(text: str) -> pd.DataFrame:
    """French 的 CSV 前面有几行说明文字，表头行以逗号开头；数据行第一列是 YYYYMMDD。单位是百分比。"""
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith(",") or l.lower().startswith("date,"))
    rows = []
    for l in lines[start + 1 :]:
        parts = [p.strip() for p in l.split(",")]
        if not parts or not parts[0].isdigit() or len(parts[0]) != 8:
            if rows:
                break  # 日度数据块结束
            continue
        rows.append(parts)
    header = [h.strip() for h in lines[start].split(",")][1:]
    raw = pd.DataFrame([r[1:] for r in rows], index=pd.to_datetime([r[0] for r in rows], format="%Y%m%d"),
                       columns=header).astype(float)
    raw = raw.mask(raw.isin(_MISSING) | (raw <= -99.99))
    return raw / 100


def load(kind: str = "ff5") -> pd.DataFrame:
    import urllib.request

    with urllib.request.urlopen(BASE + FILES[kind], timeout=60) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    name = z.namelist()[0]
    return parse_ff_csv(z.read(name).decode("latin-1"))


def load_all() -> pd.DataFrame:
    ff = load("ff5")
    mom = load("mom")
    mom.columns = ["Mom"]
    return ff.join(mom, how="inner")


def load_industry_12() -> pd.DataFrame:
    """12 个行业组合的日度市值加权收益（小数）。文件里第一块是 value-weighted。"""
    df = load("ind12")
    if df.shape[1] != 12:
        raise ValueError(f"French 12 行业列数异常：{list(df.columns)}")
    return df


def to_monthly(daily: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """日收益复利成月收益。"""
    return (1 + daily).resample("ME").prod() - 1


def regress(ret: pd.Series, factors: pd.DataFrame, cols: list[str] | None = None, freq: str = "M") -> pd.DataFrame:
    """OLS：策略超额收益（减无风险利率）= alpha + Σ 暴露 × 因子。返回系数、t 值，alpha 年化。

    freq="M"（默认）：先把策略和因子都复利成月收益再回归。
      策略收益是"开盘到开盘"，因子是"收盘到收盘"，按日对齐会错开半天，
      导致 beta 和 R² 被严重低估、alpha 虚高；按月回归基本消除这个错位，也是学术界的标准做法。
    freq="D"：按日回归（只在两边时间口径一致时使用）。
    标准误用 Newey-West（月度 3 期、日度 5 期滞后）。
    """
    cols = cols or [c for c in ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"] if c in factors]
    df = pd.concat([ret.rename("r"), factors], axis=1, join="inner").dropna()
    if freq == "M":
        first, last = df.index[0], df.index[-1]
        df = to_monthly(df)
        # 去掉首尾不完整的月份
        if first.day > 5:
            df = df.iloc[1:]
        if last.day < 25:
            df = df.iloc[:-1]
        periods, lags = 12, 3
    else:
        periods, lags = 252, 5
    y = (df["r"] - df["RF"]).values if "RF" in df else df["r"].values
    X = np.column_stack([np.ones(len(df)), df[cols].values])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    XtX_inv = np.linalg.inv(X.T @ X)
    S = (X * resid[:, None]).T @ (X * resid[:, None])
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        G = (X[l:] * resid[l:, None]).T @ (X[:-l] * resid[:-l, None])
        S += w * (G + G.T)
    se = np.sqrt(np.diag(XtX_inv @ S @ XtX_inv))
    names = ["alpha(年化)"] + cols
    coef = beta.copy()
    coef[0] *= periods
    r2 = 1 - resid.var() / y.var()
    out = pd.DataFrame({"系数": coef, "t值": beta / se}, index=names)
    out.loc["R²", "系数"] = r2
    out.loc["月数" if freq == "M" else "天数", "系数"] = len(df)
    return out
