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
}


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
    df = pd.DataFrame([r[1:] for r in rows], index=pd.to_datetime([r[0] for r in rows], format="%Y%m%d"),
                      columns=header).astype(float) / 100
    return df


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


def regress(ret: pd.Series, factors: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """OLS：策略超额收益（减无风险利率）= alpha + Σ 暴露 × 因子。返回系数、t 值，alpha 年化。

    用 Newey-West（5 天滞后）标准误，避免日收益自相关导致 t 值虚高。
    """
    cols = cols or [c for c in ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"] if c in factors]
    df = pd.concat([ret.rename("r"), factors], axis=1, join="inner").dropna()
    y = (df["r"] - df["RF"]).values if "RF" in df else df["r"].values
    X = np.column_stack([np.ones(len(df)), df[cols].values])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    # Newey-West
    lags = 5
    S = (X * resid[:, None]).T @ (X * resid[:, None])
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        G = (X[l:] * resid[l:, None]).T @ (X[:-l] * resid[:-l, None])
        S += w * (G + G.T)
    cov = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.diag(cov))
    names = ["alpha(年化)"] + cols
    coef = beta.copy()
    coef_se = se.copy()
    coef[0] *= 252
    coef_se[0] *= 252
    r2 = 1 - resid.var() / y.var()
    out = pd.DataFrame({"系数": coef, "t值": beta / se}, index=names)
    out.loc["R²", "系数"] = r2
    out.loc["天数", "系数"] = n
    return out
