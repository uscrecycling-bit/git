"""MATH01: research-only incremental cross-sectional linear information.

No trading, fitting on future labels, or production weights. Each date is
evaluated after its forward return matures. Partial rank IC is not CMI.
"""
import numpy as np
import pandas as pd


def incremental_ic(candidate, controls, forward, min_n=30, tol=1e-10):
    """Same complete-case universe; per-date rank residual correlation.

    Inputs: candidate/forward wide DataFrames, controls mapping of wide frames.
    Returns coverage, raw and partial rank IC, residual fraction, control rank.
    Controls must be pre-registered and available at signal time. No imputation.
    """
    if min_n < 3 or not 0 < tol < 1:
        raise ValueError("invalid min_n or tolerance")
    frames = [candidate, forward, *controls.values()]
    for f in frames:
        if not f.index.is_unique or not f.columns.is_unique:
            raise ValueError("duplicate date or ticker")
    rows = []
    for date in candidate.index.sort_values():
        a = pd.concat([f.reindex(index=[date], columns=candidate.columns)
                       .iloc[0] for f in frames], axis=1)
        a = a.astype(float).replace([np.inf, -np.inf], np.nan).dropna()
        n = len(a)
        row = dict(date=date, n=n, coverage=n / max(1, len(candidate.columns)),
                   raw_ic=np.nan, partial_ic=np.nan, residual_fraction=np.nan,
                   control_rank=np.nan, status="insufficient")
        rows.append(row)
        if n < min_n:
            continue
        z = a.rank(method="average").to_numpy(dtype=float)
        z -= z.mean(axis=0)
        x, y, c = z[:, 0], z[:, 1], z[:, 2:]
        nx, ny = np.linalg.norm(x), np.linalg.norm(y)
        if nx == 0 or ny == 0:
            row["status"] = "constant"
            continue
        row["raw_ic"] = float(np.clip(x @ y / (nx * ny), -1, 1))
        if c.shape[1]:
            u, s, _ = np.linalg.svd(c, full_matrices=False)
            rank = int(np.sum(s > tol * s[0])) if s[0] > 0 else 0
            q = u[:, :rank]
            xr, yr = x - q @ (q.T @ x), y - q @ (q.T @ y)
        else:
            rank, xr, yr = 0, x, y
        row["control_rank"] = rank
        rx, ry = np.linalg.norm(xr), np.linalg.norm(yr)
        row["residual_fraction"] = float((rx / nx)**2)
        if n <= rank + 2:
            row["status"] = "insufficient_dof"
        elif rx <= tol * nx:
            row["status"] = "redundant"
        elif ry <= tol * ny:
            row["status"] = "target_explained"
        else:
            row["partial_ic"] = float(np.clip(xr @ yr / (rx * ry), -1, 1))
            row["status"] = "ok"
    return pd.DataFrame(rows, columns=["date", "n", "coverage", "raw_ic",
        "partial_ic", "residual_fraction", "control_rank", "status"]).set_index("date")
