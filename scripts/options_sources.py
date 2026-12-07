"""Normalize the four existing option-summary feeds and compare overlapping observations.

This module stores only daily derived summaries. It never reads raw option chains.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

FIELDS = [
    "date", "ticker", "source", "underlying_close", "call_volume", "put_volume", "pc_volume",
    "call_oi", "put_oi", "pc_open_interest", "atm_iv", "skew", "iv_spread",
    "call_wall", "put_wall", "gex", "contracts", "stale_vs_latest_session",
]
NUMERIC = FIELDS[3:-1]
SOURCES = ("alpaca", "thetadata", "occ", "cboe")


def _column(frame: pd.DataFrame, aliases: tuple[str, ...]) -> pd.Series:
    for name in aliases:
        if name in frame.columns:
            return frame[name]
    return pd.Series(np.nan, index=frame.index)


def _normalize(frame: pd.DataFrame, source: str, latest_session=None) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame(columns=FIELDS)
    d = pd.DataFrame(index=frame.index)
    d["date"] = pd.to_datetime(_column(frame, ("date", "日期", "Date")), errors="coerce").dt.tz_localize(None).dt.normalize()
    ticker = _column(frame, ("ticker", "代码", "symbol"))
    d["ticker"] = ticker.astype("string").str.strip().str.upper().str.replace(".", "-", regex=False)
    d["source"] = source
    aliases = {
        "alpaca": {
            "underlying_close": ("收盘", "close", "Close"), "call_volume": ("看涨成交", "call_volume"),
            "put_volume": ("看跌成交", "put_volume"), "pc_volume": ("PC成交", "pc_volume"),
            "atm_iv": ("ATM_IV", "atm_iv"), "skew": ("偏度", "skew"), "contracts": ("合约数", "contracts"),
        },
        "thetadata": {
            "underlying_close": ("close", "收盘"), "pc_volume": ("PC_量", "pc_volume"),
            "atm_iv": ("ATM_IV", "atm_iv"), "skew": ("偏斜", "skew"), "iv_spread": ("IV价差", "iv_spread"),
        },
        "occ": {
            "call_oi": ("call_oi",), "put_oi": ("put_oi",), "pc_open_interest": ("oi_pc", "pc_open_interest"),
            "call_wall": ("call_wall",), "put_wall": ("put_wall",),
            "contracts": ("n_series", "contracts"),
        },
        "cboe": {
            "underlying_close": ("现价", "close"), "call_volume": ("看涨成交", "call_volume"),
            "put_volume": ("看跌成交", "put_volume"), "pc_volume": ("PC成交", "pc_volume"),
            "call_oi": ("看涨未平仓", "call_oi"), "put_oi": ("看跌未平仓", "put_oi"),
            "pc_open_interest": ("PC未平仓", "oi_pc"), "atm_iv": ("近月平值IV", "ATM_IV", "atm_iv"),
            "call_wall": ("Call墙", "call_wall"), "put_wall": ("Put墙", "put_wall"),
            "gex": ("GEX", "gex"), "contracts": ("合约数", "contracts"),
        },
    }
    for field, names in aliases[source].items():
        d[field] = pd.to_numeric(_column(frame, names), errors="coerce")
    for field in NUMERIC:
        if field not in d:
            d[field] = np.nan
        d[field] = d[field].replace([np.inf, -np.inf], np.nan)
    d["stale_vs_latest_session"] = False
    if source == "cboe" and latest_session is not None:
        latest = pd.Timestamp(latest_session).normalize()
        d["stale_vs_latest_session"] = d["date"].lt(latest)
    d = d.dropna(subset=["date", "ticker"])
    d = d[FIELDS].sort_values(["date", "ticker"], kind="stable")
    return d.drop_duplicates(["date", "ticker", "source"], keep="last").reset_index(drop=True)


def load_cboe_chain_folder(folder: str | Path) -> pd.DataFrame:
    rows = []
    for path in sorted(Path(folder).glob("*.csv")):
        if path.stem.endswith("核对"):
            continue
        try:
            frame = pd.read_csv(path)
        except (OSError, pd.errors.ParserError, UnicodeDecodeError):
            continue
        if "日期" not in frame.columns or not {"PC成交", "近月平值IV"}.intersection(frame.columns):
            continue
        frame["ticker"] = path.stem
        rows.append(frame)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def load_latest_session(manifest_path: str | Path | None) -> pd.Timestamp | None:
    if not manifest_path or not Path(manifest_path).exists():
        return None
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    value = manifest.get("files", {}).get("alpaca", {}).get("last_session")
    return pd.Timestamp(value).normalize() if value else None


def build_unified(alpaca: pd.DataFrame, thetadata: pd.DataFrame, occ: pd.DataFrame,
                  cboe: pd.DataFrame, latest_session=None) -> pd.DataFrame:
    parts = [_normalize(frame, source, latest_session) for source, frame in zip(SOURCES, (alpaca, thetadata, occ, cboe))]
    nonempty = [part for part in parts if not part.empty]
    if not nonempty:
        return pd.DataFrame(columns=FIELDS)
    return pd.concat(nonempty, ignore_index=True).sort_values(["date", "ticker", "source"], kind="stable").reset_index(drop=True)


def _corr(a: pd.Series, b: pd.Series):
    if len(a) < 2 or a.nunique() < 2 or b.nunique() < 2:
        return None
    value = a.corr(b)
    return float(value) if np.isfinite(value) else None


def compare_sources(unified: pd.DataFrame, latest_session=None) -> dict:
    source_summary = []
    for source in SOURCES:
        d = unified.loc[unified.source == source]
        summary = {"source": source, "rows": int(len(d)), "tickers": int(d.ticker.nunique()) if len(d) else 0,
                   "first_date": str(d.date.min().date()) if len(d) else None,
                   "last_date": str(d.date.max().date()) if len(d) else None}
        if source == "cboe" and latest_session is not None:
            stale = d.loc[d.stale_vs_latest_session]
            summary.update({"latest_market_session": str(pd.Timestamp(latest_session).date()),
                            "stale_rows": int(len(stale)), "stale_tickers": int(stale.ticker.nunique()),
                            "stale_latest_date": str(stale.date.max().date()) if len(stale) else None})
        source_summary.append(summary)

    comparisons = []
    for field, source_names in (("atm_iv", ("alpaca", "thetadata", "cboe")),
                                 ("pc_volume", ("alpaca", "thetadata", "cboe")),
                                 ("pc_open_interest", ("occ", "cboe"))):
        for left, right in itertools.combinations(source_names, 2):
            a = unified.loc[(unified.source == left) & unified[field].notna(), ["date", "ticker", field]]
            b = unified.loc[(unified.source == right) & unified[field].notna(), ["date", "ticker", field]]
            joined = a.merge(b, on=["date", "ticker"], suffixes=("_left", "_right"))
            x, y = joined[f"{field}_left"], joined[f"{field}_right"]
            delta = x - y
            comparisons.append({"field": field, "left_source": left, "right_source": right,
                                "overlap_rows": int(len(joined)),
                                "first_overlap": str(joined.date.min().date()) if len(joined) else None,
                                "last_overlap": str(joined.date.max().date()) if len(joined) else None,
                                "pearson_correlation": _corr(x, y),
                                "median_left_minus_right": float(delta.median()) if len(delta) else None,
                                "median_absolute_difference": float(delta.abs().median()) if len(delta) else None})
    return {"latest_market_session": str(pd.Timestamp(latest_session).date()) if latest_session is not None else None,
            "sources": source_summary, "overlap_comparisons": comparisons,
            "method_note": "Only exact date/ticker overlaps are compared. Volume P/C (Alpaca/ThetaData/Cboe) and open-interest P/C (OCC/Cboe) are kept as separate measures; provider methods and coverage differ."}


def render_markdown(audit: dict) -> str:
    lines = ["# 期权数据源统一与交叉核对", "", "所有记录为派生汇总，不含原始期权链。统一表以 date/ticker/source 为键；缺失字段保留 NA，不跨来源填补。", "",
             f"最新 Alpaca 交易日：**{audit.get('latest_market_session') or '未从 manifest 读取'}**。", "",
             "## 来源覆盖", "", "| 来源 | 行数 | 标的数 | 日期范围 | Cboe 旧日期行 |", "|---|---:|---:|---|---:|"]
    for s in audit["sources"]:
        dr = f"{s['first_date']} – {s['last_date']}" if s["first_date"] else "NA"
        stale = f"{s.get('stale_rows', 0):,} 行 / {s.get('stale_tickers', 0):,} 只" if s["source"] == "cboe" else "—"
        lines.append(f"| {s['source']} | {s['rows']:,} | {s['tickers']:,} | {dr} | {stale} |")
    lines += ["", "## 重叠日期差异", "", "| 字段 | 来源 A | 来源 B | 重叠行 | Pearson r | A−B 中位数 | 绝对差中位数 |", "|---|---|---|---:|---:|---:|---:|"]
    for c in audit["overlap_comparisons"]:
        corr = "NA" if c["pearson_correlation"] is None else f"{c['pearson_correlation']:.3f}"
        md = "NA" if c["median_left_minus_right"] is None else f"{c['median_left_minus_right']:.5f}"
        mad = "NA" if c["median_absolute_difference"] is None else f"{c['median_absolute_difference']:.5f}"
        lines.append(f"| {c['field']} | {c['left_source']} | {c['right_source']} | {c['overlap_rows']:,} | {corr} | {md} | {mad} |")
    lines += ["", "## 口径与限制", "", "- ATM IV、P/C 只在相同日期与标的上比较；P/C 依成交量与未平仓量分开，不混为一列。", "- 相关性高不代表来源口径相同；中位差用于描述数值差异，不能据此任选来源替换。", "- Cboe 链快照日期早于最新 Alpaca 交易日的每行会标记 `stale_vs_latest_session=true`；旧日期不前向填充。", "- Alpaca 与 ThetaData 的更新频率、合约池和估算方法不同；表中保留各自 source 标签。", "- Cboe 全市场 P/C 的唯一文件写入实现为 `scripts/options_free.py`；cboe-history / extra_data 入口只委托该写入实现，工作流串行避免并发覆盖。", "", "统一表路径/Release 名称：`options_unified.parquet`。", ""]
    return "\n".join(lines)


def snapshot_sha256(path: str | Path) -> str | None:
    target = Path(path)
    if not target.exists():
        return None
    digest = hashlib.sha256()
    files = [target] if target.is_file() else sorted(p for p in target.rglob("*") if p.is_file())
    for file in files:
        if target.is_dir():
            digest.update(file.relative_to(target).as_posix().encode("utf-8"))
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--alpaca", default="data_cache/options_daily.parquet")
    ap.add_argument("--thetadata", default="data_cache/options_feat.parquet")
    ap.add_argument("--occ", default="data_cache/occ_oi.parquet")
    ap.add_argument("--cboe-dir", default="data/options_chain")
    ap.add_argument("--manifest", default="data/prices_manifest.json")
    ap.add_argument("--out", default="data_cache/options_unified.parquet")
    ap.add_argument("--report-dir", default="reports/options")
    args = ap.parse_args()
    latest = load_latest_session(args.manifest)
    frames = []
    for p in (args.alpaca, args.thetadata, args.occ):
        path = Path(p)
        frames.append(pd.read_parquet(path) if path.exists() else pd.DataFrame())
    cboe = load_cboe_chain_folder(args.cboe_dir)
    unified = build_unified(*frames, cboe, latest_session=latest)
    if unified.empty:
        raise SystemExit("四路期权来源均无可用记录；不写空表")
    audit = compare_sources(unified, latest)
    audit["snapshots"] = {
        "options_daily.parquet": snapshot_sha256(args.alpaca),
        "options_feat.parquet": snapshot_sha256(args.thetadata),
        "occ_oi.parquet": snapshot_sha256(args.occ),
        "cboe_options_chain_csvs": snapshot_sha256(args.cboe_dir),
        "prices_manifest.json": snapshot_sha256(args.manifest),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    unified.to_parquet(out, index=False, compression="zstd")
    audit["snapshots"]["options_unified.parquet"] = snapshot_sha256(out)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "来源核对.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (report_dir / "来源核对.md").write_text(render_markdown(audit), encoding="utf-8")
    print(f"[期权统一表] {len(unified):,} 行；{unified.ticker.nunique():,} 个标的；{unified.source.value_counts().to_dict()}")
    print(render_markdown(audit))


if __name__ == "__main__":
    main()

