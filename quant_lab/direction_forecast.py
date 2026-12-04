"""Date-aligned direction labels, baselines, and chronological evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


MODELS = ("上行频率", "20/60日动量", "价格逻辑回归")
SYMBOLS = ("SPY", "QQQ", "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA")
HORIZONS = (1, 5, 20)


def price_features(close: pd.Series) -> pd.DataFrame:
    close = close.where(close.gt(0))
    daily = np.log(close).diff()
    return pd.DataFrame({
        **{f"过去收益{n}": close.pct_change(n, fill_method=None) for n in (5, 20, 60)},
        **{f"相对均线{n}": close / close.rolling(n).mean() - 1 for n in (50, 200)},
        "过去波动20": daily.rolling(20).std() * np.sqrt(252),
    })


def latest_probabilities(price: pd.DataFrame, target: pd.DataFrame, horizon: int) -> pd.Series:
    dates = price.index[-1:]
    block = predict_block(price, {}, target, dates[0], dates, horizon)
    return block.reindex(columns=list(MODELS)).iloc[0] if not block.empty else pd.Series(np.nan, index=MODELS)


def labels(opening: pd.Series, horizon: int) -> pd.DataFrame:
    price = opening.where(np.isfinite(opening) & opening.gt(0))
    entry, exit_price = price.shift(-1), price.shift(-(horizon + 1))
    returns = exit_price / entry - 1
    return pd.DataFrame({"return": returns, "up": returns.gt(0).astype(float).where(returns.notna()),
                         "exit": price.index.to_series().shift(-(horizon + 1)).where(returns.notna())})


def available(frame: pd.DataFrame, sessions: pd.DatetimeIndex, lag_days: int, max_age: int) -> pd.DataFrame:
    """Date-only records become usable after the lag, with bounded staleness."""
    left = pd.DataFrame({"time": sessions.astype("datetime64[ns]")})
    right = frame.copy()
    right["time"] = (right.index + pd.Timedelta(days=lag_days)).astype("datetime64[ns]")
    right = right.sort_values("time").drop_duplicates("time", keep="last")
    aligned = pd.merge_asof(left, right, on="time", direction="backward", tolerance=pd.Timedelta(days=max_age))
    return aligned.drop(columns="time").set_axis(sessions)


def train_rows(target: pd.DataFrame, cutoff: pd.Timestamp, horizon: int) -> pd.Series:
    """Require a mature label and an additional horizon-sized trading-session embargo."""
    sessions = target.index
    i = sessions.searchsorted(cutoff)
    if i < horizon:
        return pd.Series(False, index=sessions)
    return target["exit"].lt(sessions[i - horizon]) & target["up"].notna()


def predict_block(price: pd.DataFrame, families: dict[str, pd.DataFrame], target: pd.DataFrame,
                  cutoff: pd.Timestamp, evaluation: pd.DatetimeIndex, horizon: int, min_train: int = 252) -> pd.DataFrame:
    price = price.replace([np.inf, -np.inf], np.nan)
    ready = price.notna().all(axis=1)
    train = target.index[train_rows(target, cutoff, horizon) & ready]
    test = evaluation[ready.reindex(evaluation, fill_value=False)]
    if len(train) < min_train or len(test) == 0 or target.loc[train, "up"].nunique() < 2:
        return pd.DataFrame()
    y = target.loc[train, "up"]
    out = target.loc[test, ["return", "up"]].copy()
    out[MODELS[0]] = y.mean()

    # Empirical, training-only probabilities for the three 20/60-day momentum states.
    state = price[["过去收益20", "过去收益60"]].gt(0).sum(axis=1)
    freq = y.groupby(state.loc[train]).agg(["sum", "count"])
    rate = (freq["sum"] + 1) / (freq["count"] + 2)
    out[MODELS[1]] = state.loc[test].map(rate).fillna(y.mean())

    def fit(x: pd.DataFrame, tr: pd.DatetimeIndex, te: pd.DatetimeIndex) -> np.ndarray:
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))
        model.fit(x.loc[tr], y.loc[tr])
        return model.predict_proba(x.loc[te])[:, 1]

    out[MODELS[2]] = fit(price, train, test)
    for name, family in families.items():
        x = family.reindex(price.index).replace([np.inf, -np.inf], np.nan)
        columns = x.columns[x.loc[train].notna().sum().ge(min_train)]
        x = x[columns]
        covered_train = train[x.loc[train].notna().any(axis=1)]
        covered_test = test[x.loc[test].notna().any(axis=1)]
        if len(covered_train) < min_train or len(covered_test) == 0 or y.loc[covered_train].nunique() < 2:
            continue
        # Same training coverage for all three legs of the ablation.
        out.loc[covered_test, f"{name}·同期价格"] = fit(price, covered_train, covered_test)
        out.loc[covered_test, f"{name}·单独"] = fit(x, covered_train, covered_test)
        out.loc[covered_test, f"{name}·叠加"] = fit(pd.concat([price, x], axis=1), covered_train, covered_test)
    return out.assign(fit_cutoff=cutoff, last_train_exit=target.loc[train, "exit"].max())


def walk_forward(price: pd.DataFrame, families: dict[str, pd.DataFrame], target: pd.DataFrame, horizon: int,
                 first_test: str, holdout: str, min_train: int = 252) -> pd.DataFrame:
    split = pd.Timestamp(holdout)
    sessions = target.index
    research = sessions[(sessions >= pd.Timestamp(first_test)) & (sessions < split) & target["exit"].lt(split)]
    blocks = [(q.start_time, research[research.to_period("Q") == q], "研究") for q in research.to_period("Q").unique()]
    blocks.append((split, sessions[sessions >= split], "留出"))
    scores = []
    for cutoff, dates, phase in blocks:
        block = predict_block(price, families, target, cutoff, dates, horizon, min_train)
        if not block.empty:
            scores.append(block.assign(phase=phase))
    return pd.concat(scores) if scores else pd.DataFrame()


def metrics(frame: pd.DataFrame, model: str) -> dict[str, float]:
    s = frame[[model, "up", "return"]].dropna()
    if s.empty:
        return {}
    p, y = s[model], s["up"]
    correct = p.ge(0.5).eq(y)
    has_variation = p.nunique() > 1 and s["return"].nunique() > 1
    return {"n": len(s), "accuracy": correct.mean(), "balanced": correct.groupby(y).mean().mean() if y.nunique() == 2 else np.nan,
            "brier": (p - y).pow(2).mean(), "log_loss": log_loss(y, p, labels=[0, 1]),
            "ic": p.corr(s["return"]) if has_variation else np.nan,
            "rank_ic": p.corr(s["return"], method="spearman") if has_variation else np.nan}


def brier_delta(frame: pd.DataFrame, model: str, baseline: str, horizon: int, reps: int = 300) -> tuple[float, float, float]:
    s = frame[[model, baseline, "up"]].dropna().sort_index()
    loss = (s[baseline] - s["up"]).pow(2) - (s[model] - s["up"]).pow(2)
    grouped = loss.groupby(level=0).agg(["sum", "size"]).to_numpy()
    size = len(grouped)
    block = max(horizon, 20)
    if size < 2 * block:
        return loss.mean(), np.nan, np.nan
    rng = np.random.default_rng(37)
    start = rng.integers(0, size - block + 1, size=(reps, (size + block - 1) // block))
    selections = (start[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :size]
    sums = grouped[selections].sum(axis=1)
    lo, hi = np.quantile(sums[:, 0] / sums[:, 1], [0.025, 0.975])
    return loss.mean(), float(lo), float(hi)
