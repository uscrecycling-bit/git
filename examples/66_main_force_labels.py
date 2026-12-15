"""Rebuild and test the main-force board's price/flow labels from historical data."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import main_force_study as study  # noqa: E402


def _sha_folder(folder: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(folder.glob("*.csv")):
        digest.update(path.name.encode("utf-8"))
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


def _load(folder: Path) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    features, dates = [], []
    for path in sorted(folder.glob("*.csv")):
        try:
            k = pd.read_csv(path)
        except (OSError, pd.errors.ParserError, UnicodeDecodeError):
            continue
        required = {"日期", "Open", "High", "Low", "Close", "Volume"}
        if not required.issubset(k.columns):
            continue
        k["date"] = pd.to_datetime(k["日期"], errors="coerce").dt.tz_localize(None).dt.normalize()
        k = k.dropna(subset=["date"]).sort_values("date")
        ticker = path.stem.upper()
        feat = study.kline_features(k.drop(columns=["日期"]), ticker)
        feat = feat[["date", "ticker", "ud_score", "cmf_score", "obv_score", "inst_score", "score", "up50", "Open"]]
        for col in ("ud_score", "cmf_score", "obv_score", "inst_score", "score"):
            feat[col] = pd.to_numeric(feat[col], errors="coerce").astype("float32")
        features.append(feat)
        dates.append(k.date)
    if not features:
        return pd.DataFrame(), pd.DatetimeIndex([])
    result = pd.concat(features, ignore_index=True)
    result["ticker"] = result.ticker.astype("category")
    return result, pd.DatetimeIndex(pd.concat(dates).unique()).sort_values()


def _flow(folder: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(folder.glob("*.csv")):
        try:
            f = pd.read_csv(path)
        except (OSError, pd.errors.ParserError, UnicodeDecodeError):
            continue
        required = {"日期", "收盘", "大单净买", "拆单净买", "主动净流入", "成交额"}
        if not required.issubset(f.columns):
            continue
        f = f.rename(columns={"日期": "date"})
        f["date"] = pd.to_datetime(f["date"], errors="coerce").dt.tz_localize(None).dt.normalize()
        f["ticker"] = path.stem.upper()
        rows.append(f[["date", "ticker", "收盘", "大单净买", "拆单净买", "主动净流入", "成交额"]])
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _p(v: float) -> str:
    return f"{v:.4g}" if np.isfinite(v) else "—"


def _pct(v: float) -> str:
    return f"{v:+.3%}" if np.isfinite(v) else "—"


def _sample_line(label: str, data: pd.DataFrame, mask: pd.Series | np.ndarray,
                 horizon: int, cohort: str) -> str:
    r = study.group_result(data, mask, horizon, cohort)
    return f"| {label} | {r['n']:,} | {r['dates']} | {_pct(r['mean'])} | {r['win']:.1%} | {_p(r['nw_t'])} | {_p(r['p'])} |"


def _audit_current(features: pd.DataFrame) -> tuple[str, str]:
    counts = []
    path = ROOT / "data/main_force_kline.csv"
    if path.is_file():
        truth = pd.read_csv(path).rename(columns={"代码": "ticker"})
        truth["ticker"] = truth.ticker.astype(str).str.upper()
        today = features.sort_values("date").groupby("ticker").tail(1)
        merged = truth.merge(today[["ticker", "score"]], on="ticker", how="inner")
        if "量价分" in truth and len(merged):
            # Correct duplicate column from merge (truth has the authoritative label).
            observed = pd.to_numeric(merged["量价分"], errors="coerce")
            rebuilt = pd.to_numeric(merged["score"], errors="coerce")
            counts.append(f"量价分 {int(observed.eq(rebuilt).sum())}/{int(observed.notna().sum())} 相同")
    flow_text = "未比较逐笔榜当前标签。"
    path = ROOT / "data/main_force_board.csv"
    if path.is_file():
        truth = pd.read_csv(path).rename(columns={"代码": "ticker"})
        flow = _flow(ROOT / "data/flow")
        if not flow.empty:
            ff = study.flow_features(flow, features)
            latest = ff.sort_values("date").groupby("ticker").tail(1)
            rebuilt = latest.merge(truth[["ticker", "判断"]].rename(columns={"判断": "board_label"}), on="ticker")
            comparable = rebuilt.loc[rebuilt.flow_label.ne("")]
            if len(comparable):
                agreement = comparable.flow_label.eq(comparable.board_label.str.replace("🟢 ", "", regex=False)
                                                       .str.replace("✅ ", "", regex=False)
                                                       .str.replace("🟡 ", "", regex=False)
                                                       .str.replace("🟠 ", "", regex=False)
                                                       .str.replace("🔴 ", "", regex=False)
                                                       .str.replace("⚠️ ", "", regex=False)
                                                       .str.replace("➖ ", "", regex=False)).mean()
                flow_text = f"逐笔标签直接重建与榜单文字一致率 {agreement:.1%}（{len(comparable)} 只交集；快照对齐日期需以流数据日期为准）。"
    return ("；".join(counts) if counts else "当前量价榜无可核对交集。", flow_text)


def _report(features: pd.DataFrame, flow_features: pd.DataFrame,
            cohort_prices: pd.DatetimeIndex, kline_split: pd.Timestamp,
            flow_split: pd.Timestamp, input_info: str, snapshots: dict[str, str]) -> str:
    price_long = features[["date", "ticker", "Open"]]
    score_results, component_results = {}, {}
    for h in study.HORIZONS:
        print(f"[任务42] 正在计算 {h} 日收益与量价分组…", flush=True)
        r = study.label_returns(price_long, h)
        r = study.attach_excess(r)
        # Both frames share the same ticker/date sort order; assign the label array directly
        # instead of making a second multi-million-row merge copy.
        k = features[["date", "ticker", "score", "ud_score", "cmf_score", "obv_score", "inst_score"]].copy()
        k["excess"] = r.excess.to_numpy()
        k = study.cohort(k, cohort_prices, kline_split, h)
        grouped = study.batch_group_results(
            k, ("score", "ud_score", "cmf_score", "obv_score", "inst_score"), h)
        score_results[h] = {(grade, phase): grouped.get(("score", float(grade), phase),
                            grouped.get(("score", grade, phase), {"n": 0, "dates": 0, "mean": np.nan,
                                                                   "win": np.nan, "nw_t": np.nan, "p": np.nan}))
                            for grade in range(-4, 5) for phase in ("discovery", "validation")}
        component_results[h] = {}
        for col, label in (("ud_score", "量比 U/D"), ("cmf_score", "CMF"),
                           ("obv_score", "OBV 背离"), ("inst_score", "机构日")):
            for grade in (-1, 0, 1):
                for phase in ("discovery", "validation"):
                    component_results[h][(label, grade, phase)] = grouped.get(
                        (col, float(grade), phase), grouped.get((col, grade, phase),
                        {"n": 0, "dates": 0, "mean": np.nan, "win": np.nan,
                         "nw_t": np.nan, "p": np.nan}))
        del r, k
        print(f"[任务42] {h} 日量价分组完成。", flush=True)

    lines = ["# 主力资金榜标签历史验证（任务 42）", "",
             "全部结果仅研究用途；标签继续观察、正式 0 票，不修改 `data/model_registry.json`。", "",
             "## 方法与数据边界", "",
             "量价分及四个分项按 `scripts/main_force_board.py::footprint` 的原规则逐日重建。信号 t 日收盘后可见，t+1 开盘买入，第 H 个后续交易日开盘退出，买卖各扣 0.10%；超额相对同日研究池等权。发现/验证各自按价格日历 70/30 日期切分，并用 `split_cohorts` 按实际成交日排除跨界样本。Newey–West 滞后 H−1；p 为正态近似双尾，至少 30 条信号且 30 个信号日才计算。p 值未做多重检验校正，全部仍是探索性观察，不能据此晋级。", "",
             f"历史日 K 覆盖 {features.ticker.nunique()} 只，{features.date.min().date()}–{features.date.max().date()}；研究池取当前有文件的股票，**有幸存者偏差**。流量信号只用 `data/flow/` 实际有记录且具备字段的日期，覆盖 {flow_features.ticker.nunique() if not flow_features.empty else 0} 只；发现/验证切点 {flow_split.date()}。{input_info}", "",
             f"发现期/验证期日 K 切点：{kline_split.date()}。逐笔/双确认不外推到资金文件覆盖期之前。", "",
             "## 量价分档（同池等权超额）", ""]
    for h in study.HORIZONS:
        lines += [f"### {h} 日", "", "| 分数 | 信号数 | 信号日 | 平均超额 | 胜率 | NW-t | p |", "|---:|---:|---:|---:|---:|---:|---:|"]
        for grade in range(-4, 5):
            for cohort in ("discovery", "validation"):
                r0 = score_results[h][(grade, cohort)]
                lines.append(f"| {cohort} {grade:+d} | {r0['n']:,} | {r0['dates']} | {_pct(r0['mean'])} | {r0['win']:.1%} | {_p(r0['nw_t'])} | {_p(r0['p'])} |")
        lines.append("")

    lines += ["## 四个量价分项（单独分档）", "",
              "以下按分项 −1 / 0 / +1 分别统计，便于看合成分中哪个分项提供信息；分档仍是探索性结果。", ""]
    for h in study.HORIZONS:
        lines += [f"### {h} 日", "", "| 阶段 | 分项 | 档位 | 信号数 | 信号日 | 平均超额 | 胜率 | NW-t | p |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for col, label in (("ud_score", "量比 U/D"), ("cmf_score", "CMF"),
                           ("obv_score", "OBV 背离"), ("inst_score", "机构日")):
            for grade in (-1, 0, 1):
                for phase in ("discovery", "validation"):
                    r = component_results[h][(label, grade, phase)]
                    lines.append(f"| {phase} | {label} | {grade:+d} | {r['n']:,} | {r['dates']} | {_pct(r['mean'])} | {r['win']:.1%} | {_p(r['nw_t'])} | {_p(r['p'])} |")
        lines.append("")

    if flow_features.empty:
        lines += ["## 逐笔资金标签、双确认及因子对比", "", "无符合条件的资金样本，无法判断。", ""]
    else:
        flow_base = flow_features.dropna(subset=["date", "ticker"])
        flow_sessions = cohort_prices
        lines += ["## 逐笔资金标签、双确认及因子对比", "",
                  "逐笔类别来自现有五日资金分类；双确认要求逐笔方向与量价分同向（买：逐笔买类且量价分 ≥2；卖：逐笔卖类且量价分 ≤−2）。指标按数据实际日期，不以空白推断无交易。", ""]
        for h in study.HORIZONS:
            r = study.attach_excess(study.label_returns(price_long, h))
            f = flow_base.merge(r[["date", "ticker", "excess"]], on=["date", "ticker"], how="inner")
            f = study.cohort(f, flow_sessions, flow_split, h)
            lines += [f"### {h} 日逐笔标签与双确认", "", "| 阶段 | 类别 | 信号数 | 信号日 | 平均超额 | 胜率 | NW-t | p |", "|---|---|---:|---:|---:|---:|---:|---:|"]
            for col, labels in (("flow_label", ["吸筹", "拉升", "资金先行", "派发", "出逃", "流出"]),
                                ("double_confirm", ["买", "卖"])):
                for label in labels:
                    if label not in set(f[col]):
                        continue
                    for phase in ("discovery", "validation"):
                        r0 = study.group_result(f, f[col].eq(label), h, phase)
                        lines.append(f"| {phase} | {col}={label} | {r0['n']:,} | {r0['dates']} | {_pct(r0['mean'])} | {r0['win']:.1%} | {_p(r0['nw_t'])} | {_p(r0['p'])} |")
            lines.append("")
            common = f.dropna(subset=["resonance_money", "large_only", "split_only", "combined"])
            lines += [f"#### {h} 日资金分位（大单榜 / 任务 41 拆单候选）", "",
                      "| 阶段 | 因子 | Q1 低值超额 | Q5 高值超额 | Q5−Q1 | NW-t | p |", "|---|---|---:|---:|---:|---:|---:|"]
            for factor, label in (("resonance_money", "共振榜大单/5日成交额"),
                                   ("large_only", "大单/20日成交额"),
                                   ("split_only", "拆单/20日成交额"),
                                   ("combined", "大单+拆单/20日成交额")):
                blocks = []
                for _, day in common.groupby("date", sort=True):
                    if len(day) < 10:
                        continue
                    q = day[factor].rank(method="first", pct=True).mul(5).apply(np.ceil).clip(1, 5)
                    blocks.append(day.assign(_q=q))
                qpanel = pd.concat(blocks, ignore_index=True) if blocks else common.iloc[:0].assign(_q=[])
                for phase in ("discovery", "validation"):
                    phase_panel = qpanel.loc[qpanel.cohort.eq(phase)]
                    daily = phase_panel.groupby(["date", "_q"]).excess.mean().unstack()
                    if 1 in daily and 5 in daily:
                        spread = (daily[5] - daily[1]).dropna()
                        t = study.newey_west_t(spread, h - 1) if len(spread) >= 30 else np.nan
                        lines.append(f"| {phase} | {label} | {_pct(daily[1].mean())} | {_pct(daily[5].mean())} | {_pct(spread.mean())} | {_p(t)} | {_p(study._p(t))} |")
            lines.append("")

    lines += ["## 建议", "",
              "目前将所有逐笔标签、量价分档、四分项、双确认及资金分位保留为观察记录；只有验证期信号数和覆盖满足要求、方向在发现/验证一致且验证增量达到 p<0.01 的具体规则，才交独立复核并考虑后续改权重。当前研究未满足即自动晋级条件；不建议改任何正式权重。", "",
              "## 可复现输入 SHA-256", "", "| 输入 | SHA-256 |", "|---|---|"]
    lines += [f"| {name} | {digest} |" for name, digest in snapshots.items()]
    lines += ["", "不构成投资建议。", ""]
    return "\n".join(lines)


def main() -> None:
    print("[任务42] 读取日 K…", flush=True)
    features, price_sessions = _load(ROOT / "data/kline")
    print(f"[任务42] 量价历史完成：{features.ticker.nunique()} 只。", flush=True)
    flow = _flow(ROOT / "data/flow")
    if features.empty or price_sessions.empty:
        raise SystemExit("data/kline 缺少可读的日 K 数据")
    flow_features = study.flow_features(flow, features) if not flow.empty else pd.DataFrame()
    print(f"[任务42] 资金历史完成：{flow_features.ticker.nunique() if not flow_features.empty else 0} 只。", flush=True)
    kline_split = price_sessions[int(.70 * len(price_sessions))]
    active_flow_dates = (pd.DatetimeIndex(flow_features.loc[flow_features.active, "date"].unique()).sort_values()
                         if not flow_features.empty else pd.DatetimeIndex([]))
    flow_split = active_flow_dates[int(.70 * len(active_flow_dates))] if len(active_flow_dates) > 5 else kline_split
    coverage = (f"每只文件覆盖日期数中位数 {int(features.groupby('ticker', observed=True).date.nunique().median())}；"
                f"共同日期区间 {price_sessions.min().date()}–{price_sessions.max().date()}。")
    snapshots = {"data/kline/*.csv": _sha_folder(ROOT / "data/kline"),
                 "data/flow/*.csv": _sha_folder(ROOT / "data/flow")}
    output = _report(features, flow_features, price_sessions, kline_split, flow_split,
                     coverage, snapshots)
    out = ROOT / "backtests/主力资金标签验证.md"
    out.write_text(output, encoding="utf-8")
    print(f"报告：{out}；日K {features.ticker.nunique()} 只；逐笔流量 {flow_features.ticker.nunique() if not flow_features.empty else 0} 只；切点 K={kline_split.date()} / flow={flow_split.date()}。")


if __name__ == "__main__":
    main()

