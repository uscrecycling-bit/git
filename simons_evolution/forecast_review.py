"""Maturity-gated evaluation of the repository's existing SPY OOS forecasts."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


HORIZON_SESSIONS = 20
PREDICTION = "预测上涨20"
BASELINE = "基准上涨20"
LABEL = "上涨20"
RETURN = "收益20"


class ForecastDataError(ValueError):
    """Raised when the stored forecast table cannot be evaluated safely."""


def load_forecasts(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    if frame.empty:
        raise ForecastDataError("forecast table is empty")
    frame.index = pd.DatetimeIndex(frame.index).tz_localize(None).normalize()
    if frame.index.has_duplicates:
        raise ForecastDataError("duplicate forecast dates")
    frame = frame.sort_index()
    required = {PREDICTION, BASELINE, LABEL, RETURN}
    missing = required - set(frame.columns)
    if missing:
        raise ForecastDataError(f"missing required columns: {', '.join(sorted(missing))}")
    for col in (PREDICTION, BASELINE):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
        if (frame[col].dropna().lt(0) | frame[col].dropna().gt(1)).any():
            raise ForecastDataError(f"probability outside [0, 1]: {col}")
    frame[LABEL] = pd.to_numeric(frame[LABEL], errors="coerce")
    frame[RETURN] = pd.to_numeric(frame[RETURN], errors="coerce")
    return frame


def matured_rows(frame: pd.DataFrame, *, horizon_sessions: int = HORIZON_SESSIONS) -> pd.DataFrame:
    """Exclude at least H+1 trailing sessions to honor next-open H-session labels.

    Also require non-null realized label/return. That guards truncated data and
    partial market calendars from accidentally treating pending forecasts as hits.
    """
    if horizon_sessions < 1:
        raise ValueError("horizon_sessions must be positive")
    if len(frame) <= horizon_sessions + 1:
        return frame.iloc[0:0].copy()
    mature = frame.iloc[: -(horizon_sessions + 1)].copy()
    return mature.dropna(subset=[PREDICTION, BASELINE, LABEL, RETURN])


def _brier(p: pd.Series, y: pd.Series) -> float:
    return float(np.mean(np.square(p.to_numpy(dtype=float) - y.to_numpy(dtype=float))))


def review(frame: pd.DataFrame, *, horizon_sessions: int = HORIZON_SESSIONS, recent_n: int = 252) -> dict:
    """Create reproducible historical and recent diagnostics; no fitting occurs."""
    valid = matured_rows(frame, horizon_sessions=horizon_sessions)
    if len(valid) < 60:
        return {"status": "insufficient_data", "horizon_sessions": horizon_sessions,
                "matured_n": int(len(valid)), "errors": [], "bins": [], "alert": None}
    p, b, y = valid[PREDICTION], valid[BASELINE], valid[LABEL]
    recent = valid.tail(recent_n)

    def metrics(sample: pd.DataFrame) -> dict:
        if sample.empty:
            return {"n": 0, "brier": None, "baseline_brier": None, "brier_skill": None,
                    "accuracy": None, "baseline_accuracy": None}
        yy = sample[LABEL]
        bp = _brier(sample[PREDICTION], yy)
        bb = _brier(sample[BASELINE], yy)
        return {"n": int(len(sample)), "brier": bp, "baseline_brier": bb,
                "brier_skill": (1 - bp / bb) if bb > 0 else None,
                "accuracy": float((sample[PREDICTION].ge(0.5) == yy.eq(1)).mean()),
                "baseline_accuracy": float((sample[BASELINE].ge(0.5) == yy.eq(1)).mean()),
                "mean_return": float(sample[RETURN].mean()),
                "win_rate": float(sample[RETURN].gt(0).mean())}

    bins = []
    assigned = pd.cut(p, bins=[-np.inf, 0.4, 0.5, 0.6, np.inf], right=False,
                      labels=["<40%", "40–50%", "50–60%", "≥60%"])
    for label, group in valid.groupby(assigned, observed=False):
        if len(group):
            bins.append({"probability_bin": str(label), "n": int(len(group)),
                         "mean_probability": float(group[PREDICTION].mean()),
                         "observed_up_rate": float(group[LABEL].mean()),
                         "mean_return": float(group[RETURN].mean())})
    residual = valid[PREDICTION] - valid[LABEL]
    errors = []
    for year, group in valid.assign(_year=valid.index.year).groupby("_year"):
        errors.append({"year": int(year), "n": int(len(group)),
                       "brier": _brier(group[PREDICTION], group[LABEL]),
                       "mean_probability_error": float((group[PREDICTION] - group[LABEL]).mean()),
                       "mean_return": float(group[RETURN].mean())})
    current = metrics(recent)
    alert = None
    if current["n"] >= 60 and current["brier_skill"] is not None and current["brier_skill"] <= 0:
        alert = {"kind": "forecast_skill_nonpositive", "window_n": current["n"],
                 "brier_skill": current["brier_skill"],
                 "message": "Recent mature OOS probabilities do not beat the stored baseline; review data, calibration, and model stability."}
    return {"status": "ok", "horizon_sessions": horizon_sessions,
            "maturity_rule": "exclude trailing H+1 sessions and require realized label/return",
            "as_of": str(valid.index.max().date()), "matured_n": int(len(valid)),
            "all_matured": metrics(valid), "recent": current,
            "calibration_bins": bins, "yearly_error_summary": errors,
            "mean_probability_error": float(residual.mean()), "alert": alert}


def render_markdown(result: dict) -> str:
    """Human-readable report; explicitly labels small or pending samples."""
    lines = ["# SEE 每日预测复盘", "", f"状态：{result['status']}", ""]
    if result["status"] != "ok":
        lines += ["成熟的样本外结果不足；SEE 不生成预测质量结论。", ""]
        return "\n".join(lines)
    lines += [f"- 结果截止：{result['as_of']}", f"- 成熟样本：{result['matured_n']}",
              f"- 成熟规则：{result['maturity_rule']}", "",
              "| 区间 | n | Brier | 基准 Brier | Brier 技能分 | 胜率 | 平均收益 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for label, key in (("全部成熟样本", "all_matured"), ("最近样本", "recent")):
        m = result[key]
        skill = "—" if m["brier_skill"] is None else f"{m['brier_skill']:+.3f}"
        lines.append(f"| {label} | {m['n']} | {m['brier']:.4f} | {m['baseline_brier']:.4f} | {skill} | {m['win_rate']:.1%} | {m['mean_return']:+.2%} |")
    lines += ["", "## 校准分箱", "", "| 预测区间 | n | 平均预测概率 | 实际上涨率 | 平均收益 |", "|---|---:|---:|---:|---:|"]
    for row in result["calibration_bins"]:
        lines.append(f"| {row['probability_bin']} | {row['n']} | {row['mean_probability']:.1%} | {row['observed_up_rate']:.1%} | {row['mean_return']:+.2%} |")
    if result["alert"]:
        lines += ["", "> 研究提醒：近期成熟样本的概率技能分未超过既有基准。该提醒是诊断触发器，不是交易信号或模型晋级/降级结论。"]
    else:
        lines += ["", "未触发预注册诊断阈值；不代表模型有效。"]
    lines += ["", "数据源：data/forecast/spy_oos.csv。只评估已成熟样本外预测，不重训、不回写预测文件、不修改正式模型。", ""]
    return "\n".join(lines)

