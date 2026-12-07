"""Read-only quality audit for the FINRA Reg SHO off-exchange short-volume panel."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _date(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce").dt.tz_localize(None).dt.normalize()


def load_volume_panel(path: str | Path) -> pd.DataFrame:
    payload = pd.read_pickle(path)
    if not isinstance(payload, dict) or "prices" not in payload or "Volume" not in payload["prices"]:
        raise ValueError("price pickle must contain prices['Volume'] wide DataFrame")
    volume = payload["prices"]["Volume"]
    if not isinstance(volume, pd.DataFrame):
        raise ValueError("prices['Volume'] must be a DataFrame")
    volume = volume.copy()
    volume.index = pd.to_datetime(volume.index).tz_localize(None).normalize()
    return volume


def _member_coverage(path: str | Path | None, finra_tickers: set[str]) -> dict:
    if not path:
        return {"available": False, "note": "members panel not supplied"}
    members = pd.read_pickle(path)
    if "set" not in members:
        raise ValueError("members panel must contain a 'set' column")
    members = members.loc[pd.to_datetime(members.index) >= "2010-01-01"].sort_index()
    if members.empty:
        return {"available": True, "snapshots": 0, "ever_constituents": 0, "former_constituents": 0}
    sets = [set(v) for v in members["set"]]
    ever = set().union(*sets)
    current = sets[-1]
    former = ever - current
    return {
        "available": True,
        "snapshots": int(len(sets)),
        "ever_constituents": len(ever),
        "ever_constituents_with_finra": len(ever & finra_tickers),
        "former_constituents_proxy": len(former),
        "former_constituents_with_finra": len(former & finra_tickers),
        "coverage_rate_former_proxy": len(former & finra_tickers) / len(former) if former else None,
        "note": "former constituents are inferred from historical S&P membership snapshots, not an authoritative delisting list",
    }


def audit(finra: pd.DataFrame, volume: pd.DataFrame, members_path: str | Path | None = None) -> dict:
    required = {"date", "ticker", "short", "total"}
    if not required.issubset(finra.columns):
        raise ValueError(f"FINRA file missing columns: {sorted(required - set(finra.columns))}")
    d = finra.loc[:, ["date", "ticker", "short", "total"]].copy()
    d["date"] = _date(d["date"])
    d["ticker"] = d["ticker"].astype("string").str.strip().str.upper()
    d["short"] = pd.to_numeric(d["short"], errors="coerce")
    d["total"] = pd.to_numeric(d["total"], errors="coerce")
    invalid_dates = int(d["date"].isna().sum())
    invalid_tickers = int((d["ticker"].isna() | (d["ticker"] == "")).sum())
    valid = d.dropna(subset=["date", "ticker", "short", "total"])
    duplicate_mask = valid.duplicated(["date", "ticker"], keep=False)
    duplicates = int(duplicate_mask.sum())
    dup_keys = int(valid.loc[duplicate_mask, ["date", "ticker"]].drop_duplicates().shape[0])
    negative = int(((valid["short"] < 0) | (valid["total"] < 0)).sum())
    short_over_total = int((valid["short"] > valid["total"]).sum())
    unique = valid.groupby(["date", "ticker"], as_index=False)[["short", "total"]].sum()

    panel = volume.copy()
    panel.columns = pd.Index([str(c).upper() for c in panel.columns])
    tickers = set(unique["ticker"].astype(str)) & set(panel.columns)
    dates = panel.index
    expected_panel = panel.loc[(panel.index >= unique.date.min()) & (panel.index <= unique.date.max()), sorted(tickers)]
    expected = expected_panel.stack().rename("volume").reset_index()
    expected.columns = ["date", "ticker", "volume"]
    expected["volume"] = pd.to_numeric(expected["volume"], errors="coerce")
    expected = expected[np.isfinite(expected["volume"]) & (expected["volume"] > 0)]

    bounds = unique.groupby("ticker")["date"].agg(first="min", last="max")
    expected = expected.merge(bounds, left_on="ticker", right_index=True, how="inner")
    expected = expected[(expected["date"] >= expected["first"]) & (expected["date"] <= expected["last"])]
    observed_keys = unique[["date", "ticker"]]
    coverage = expected.merge(observed_keys.assign(observed=True), on=["date", "ticker"], how="left")
    missing_rows = coverage["observed"].isna()
    matched = unique.merge(expected[["date", "ticker", "volume"]], on=["date", "ticker"], how="inner")
    matched = matched[np.isfinite(matched["volume"]) & (matched["volume"] > 0)]
    le_full = matched["total"] <= matched["volume"]
    matched["offex_volume_ratio"] = matched["total"] / matched["volume"]

    years = sorted(set(valid.date.dt.year))
    annual = []
    for year in years:
        y = valid.loc[valid.date.dt.year == year]
        exp_y = expected.loc[expected.date.dt.year == year]
        miss_y = coverage.loc[(coverage.date.dt.year == year) & missing_rows]
        annual.append({
            "year": int(year), "rows": int(len(y)), "tickers": int(y.ticker.nunique()),
            "observed_dates": int(y.date.nunique()), "panel_ticker_sessions": int(len(exp_y)),
            "missing_panel_ticker_sessions": int(len(miss_y)),
            "missing_rate_vs_panel_sessions": float(len(miss_y) / len(exp_y)) if len(exp_y) else None,
        })

    daily = unique.groupby("date")["total"].sum().sort_index()
    daily_short = unique.groupby("date")["short"].sum().sort_index()
    daily_ratio = daily_short.div(daily.replace(0, np.nan))
    pre = daily.loc[(daily.index >= "2017-10-01") & (daily.index < "2018-01-01")].tail(60)
    post = daily.loc[(daily.index >= "2018-01-01") & (daily.index <= "2018-03-31")].head(60)

    return {
        "schema_version": 1,
        "data_semantics": {
            "source": "FINRA Reg SHO daily off-exchange short-volume files",
            "short": "off-exchange reported short volume; includes ATS and broker-dealer/internalization activity",
            "total": "off-exchange reported total volume; not consolidated all-market volume",
            "availability": "daily files are published by FINRA in the evening; treat date t data as available after the close of t, never intraday on t",
            "availability_column_present": False,
            "share_comparison_note": "total <= Alpaca-spliced full-market panel Volume is a reconciliation diagnostic, not a guarantee of identical reporting scope",
        },
        "summary": {
            "raw_rows": int(len(d)), "valid_rows": int(len(valid)), "unique_date_ticker_rows": int(len(unique)),
            "tickers": int(valid.ticker.nunique()), "first_date": str(valid.date.min().date()),
            "last_date": str(valid.date.max().date()), "invalid_dates": invalid_dates,
            "invalid_tickers": invalid_tickers, "duplicate_rows_in_duplicate_keys": duplicates,
            "duplicate_keys": dup_keys, "negative_volume_rows": negative,
            "short_greater_than_total_rows": short_over_total,
        },
        "annual_coverage": annual,
        "historical_constituent_coverage": _member_coverage(members_path, set(valid.ticker.astype(str))),
        "panel_reconciliation": {
            "matched_finra_ticker_sessions": int(len(matched)),
            "panel_positive_volume_ticker_sessions_in_finra_observation_bounds": int(len(expected)),
            "missing_finra_rows_vs_panel_sessions": int(missing_rows.sum()),
            "missing_rate_vs_panel_sessions": float(missing_rows.sum() / len(expected)) if len(expected) else None,
            "total_le_full_market_volume_count": int(le_full.sum()),
            "total_le_full_market_volume_rate": float(le_full.mean()) if len(matched) else None,
            "median_offexchange_total_to_panel_volume": float(matched.offex_volume_ratio.median()) if len(matched) else None,
            "p99_offexchange_total_to_panel_volume": float(matched.offex_volume_ratio.quantile(.99)) if len(matched) else None,
        },
        "2018_facility_seam_diagnostic": {
            "pre_window": "last 60 observed FINRA dates before 2018-01-01 within 2017-Q4",
            "post_window": "first 60 observed FINRA dates from 2018-Q1",
            "pre_dates": int(len(pre)), "post_dates": int(len(post)),
            "pre_median_daily_total": float(pre.median()) if len(pre) else None,
            "post_median_daily_total": float(post.median()) if len(post) else None,
            "median_total_ratio_post_to_pre": float(post.median() / pre.median()) if len(pre) and len(post) and pre.median() else None,
            "pre_median_short_share": float(daily_ratio.reindex(pre.index).median()) if len(pre) else None,
            "post_median_short_share": float(daily_ratio.reindex(post.index).median()) if len(post) else None,
            "interpretation": "descriptive seam check only; universe and facility reporting changed, so a level shift is not by itself evidence of a data defect",
        },
        "method_note": "Missing-session denominator uses positive-volume Alpaca-spliced ticker sessions between each ticker's first and last FINRA observation; absent FINRA row is not imputed as zero.",
    }


def render_markdown(report: dict) -> str:
    s = report["summary"]
    r = report["panel_reconciliation"]
    seam = report["2018_facility_seam_diagnostic"]
    member = report["historical_constituent_coverage"]
    lines = [
        "# FINRA 场外成交数据质量审计（DPM PR-A）", "",
        "> 这是只读数据质量检查。`finra_short` 是 FINRA Reg SHO 场外卖空成交量汇总，不等于暗池成交、卖空持仓或机构持仓。",
        "", "## 总览", "",
        f"- {s['valid_rows']:,} 条有效记录，{s['tickers']:,} 只证券，日期 {s['first_date']} 至 {s['last_date']}。",
        f"- 日期无效 {s['invalid_dates']:,}；重复键 {s['duplicate_keys']:,} 组（涉及 {s['duplicate_rows_in_duplicate_keys']:,} 行）。",
        f"- 负成交量 {s['negative_volume_rows']:,} 行；short 大于 total {s['short_greater_than_total_rows']:,} 行。",
        f"- 面板匹配 {r['matched_finra_ticker_sessions']:,} 个证券日；在 FINRA 每只证券首末观测区间内，面板正成交量证券日缺 FINRA 行 {r['missing_finra_rows_vs_panel_sessions']:,} / {r['panel_positive_volume_ticker_sessions_in_finra_observation_bounds']:,}（{_pct(r['missing_rate_vs_panel_sessions'])}）。",
        f"- FINRA 场外 total 不高于面板全市场 Volume 的比例：{_pct(r['total_le_full_market_volume_rate'])}（{r['total_le_full_market_volume_count']:,}/{r['matched_finra_ticker_sessions']:,}）；P99 场外/面板量比 {_fmt(r['p99_offexchange_total_to_panel_volume'])}。高于面板 Volume 的证券日需再核对范围和个股价格/拆并股因素。",
        "", "## 年度覆盖", "", "| 年份 | 行数 | 证券数 | 有记录日期 | 面板正成交量证券日 | 缺失证券日 | 缺失比例 |", "|---:|---:|---:|---:|---:|---:|---:|"]
    for y in report["annual_coverage"]:
        lines.append(f"| {y['year']} | {y['rows']:,} | {y['tickers']:,} | {y['observed_dates']:,} | {y['panel_ticker_sessions']:,} | {y['missing_panel_ticker_sessions']:,} | {_pct(y['missing_rate_vs_panel_sessions'])} |")
    lines += ["", "## 历史成分股覆盖（退市代理）", ""]
    if member.get("available"):
        lines.append(f"历史成分快照 {member['snapshots']:,} 个；2010 年以来曾出现 {member['ever_constituents']:,} 只，其中当前快照之外的历史成分代理 {member['former_constituents_proxy']:,} 只，FINRA 有记录 {member['former_constituents_with_finra']:,} 只（{_pct(member.get('coverage_rate_former_proxy'))}）。")
        lines.append("这不是权威退市名单，历史成分股可能因并购、改名等原因消失；不能把差集解释为全部退市股覆盖率。")
    else:
        lines.append("未提供历史成分快照，无法量化退市覆盖；此项为 NA。")
    lines += ["", "## FINRA 报告设施拼接处（2018）", "", f"比较窗口：2017 Q4 最后 {seam['pre_dates']} 个观测日与 2018 Q1 最初 {seam['post_dates']} 个观测日。日总量中位数比（后/前）={_fmt(seam['median_total_ratio_post_to_pre'])}；short/total 中位数前后分别 {_pct(seam['pre_median_short_share'])} / {_pct(seam['post_median_short_share'])}。"]
    lines += ["该项是描述性诊断。成分股与设施报告方式变化会造成分布变化，不把水平跳变单独判为数据错误。", "", "## 可用时间与限制", "", f"- {report['data_semantics']['availability']}。数据没有逐行 `available` 时间戳，因此这是基于来源发布机制的保守规则。", "- `total` 为场外成交总量，不是全市场总量；与全市场 Volume 的比值仅作质量诊断。", "- 缺失证券日按 Alpaca-spliced 面板中正成交量交易日计算；没有 FINRA 行不自动补零。", "- 历史退市覆盖使用历史指数成分快照作代理，不声称覆盖所有曾上市或退市证券。", "- 报告仅评估数据，不计算因子、不进行策略回测，也不改变模型权重。", ""]
    return "\n".join(lines)


def _pct(value) -> str:
    return "NA" if value is None or pd.isna(value) else f"{value:.1%}"


def _fmt(value) -> str:
    return "NA" if value is None or pd.isna(value) else f"{value:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finra", default="data_cache/finra_short.parquet")
    parser.add_argument("--prices", default="data_cache/prices_spliced.pkl")
    parser.add_argument("--members", default="data_cache/members.pkl")
    parser.add_argument("--out-dir", default="reports/dpm")
    args = parser.parse_args()
    finra_path, prices_path = Path(args.finra), Path(args.prices)
    members_path = Path(args.members) if args.members and Path(args.members).exists() else None
    report = audit(pd.read_parquet(finra_path), load_volume_panel(prices_path), members_path)
    report["snapshots"] = {
        "finra_short.parquet": {"sha256": sha256(finra_path)},
        "prices_spliced.pkl": {"sha256": sha256(prices_path)},
    }
    if members_path:
        report["snapshots"]["members.pkl"] = {"sha256": sha256(members_path)}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "数据质量.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (out / "数据质量.md").write_text(render_markdown(report), encoding="utf-8")
    print(render_markdown(report))


if __name__ == "__main__":
    main()



