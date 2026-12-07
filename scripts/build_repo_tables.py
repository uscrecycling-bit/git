"""Build shared derived-data Parquet tables and the source-tagged options table."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
from options_sources import (build_unified, compare_sources, load_cboe_chain_folder,
                             load_latest_session, render_markdown, snapshot_sha256)  # noqa: E402

TABLES = {"options_daily.parquet": "data/options_hist", "options_feat.parquet": "data/options_feat",
          "flow_daily.parquet": "data/flow"}


def stack(folder: Path) -> pd.DataFrame:
    parts = []
    for f in sorted(folder.glob("*.csv")):
        try:
            x = pd.read_csv(f)
        except Exception:  # noqa: BLE001
            continue
        if x.empty:
            continue
        dcol = next((c for c in ("日期", "date", "Date") if c in x.columns), x.columns[0])
        x = x.rename(columns={dcol: "date"})
        x["date"] = pd.to_datetime(x["date"], errors="coerce")
        x.insert(1, "ticker", f.stem)
        parts.append(x.dropna(subset=["date"]))
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    for c in out.columns[2:]:
        if out[c].dtype == "float64":
            out[c] = out[c].astype("float32")
    return out.sort_values(["date", "ticker"]).reset_index(drop=True)


def main(argv: list[str]) -> int:
    out = Path(argv[0] if argv else "out")
    out.mkdir(parents=True, exist_ok=True)
    sources = {}
    for name, folder in TABLES.items():
        table = stack(ROOT / folder)
        if len(table):
            table.to_parquet(out / name, index=False, compression="zstd")
            print(f"[数据库表] {name}：{table['ticker'].nunique()} 只，{table['date'].min().date()} ~ {table['date'].max().date()}，{len(table)} 行")
        if name in ("options_daily.parquet", "options_feat.parquet"):
            sources[name] = table

    # OCC is a Release input, fetched before this build by data-watchdog.yml.
    occ_path = ROOT / "data_cache" / "occ_oi.parquet"
    occ = pd.read_parquet(occ_path) if occ_path.exists() else pd.DataFrame()
    cboe = load_cboe_chain_folder(ROOT / "data" / "options_chain")
    unified = build_unified(sources.get("options_daily.parquet", pd.DataFrame()),
                            sources.get("options_feat.parquet", pd.DataFrame()), occ, cboe,
                            latest_session=load_latest_session(ROOT / "data" / "prices_manifest.json"))
    if len(unified):
        unified.to_parquet(out / "options_unified.parquet", index=False, compression="zstd")
        print(f"[数据库表] options_unified.parquet：{len(unified)} 行；来源 {unified['source'].value_counts().to_dict()}")
        latest = load_latest_session(ROOT / "data" / "prices_manifest.json")
        audit = compare_sources(unified, latest)
        audit["snapshots"] = {
            "options_daily_source_dir": snapshot_sha256(ROOT / "data" / "options_hist"),
            "options_feat_source_dir": snapshot_sha256(ROOT / "data" / "options_feat"),
            "occ_oi.parquet": snapshot_sha256(occ_path),
            "cboe_options_chain_dir": snapshot_sha256(ROOT / "data" / "options_chain"),
            "prices_manifest.json": snapshot_sha256(ROOT / "data" / "prices_manifest.json"),
            "options_unified.parquet": snapshot_sha256(out / "options_unified.parquet"),
        }
        report_dir = ROOT / "reports" / "options"
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "来源核对.json").write_text(
            json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        (report_dir / "来源核对.md").write_text(render_markdown(audit), encoding="utf-8")
    else:
        print("[数据库表] 四路期权来源目前都没有可用摘要；不生成空表")

    lv = ROOT / "data/darkpool/levels.csv"
    if lv.exists():
        x = pd.read_csv(lv).rename(columns={"日期": "date", "代码": "ticker"})
        x["date"] = pd.to_datetime(x["date"])
        x.to_parquet(out / "darkpool_levels.parquet", index=False, compression="zstd")
        print(f"[数据库表] darkpool_levels.parquet：{x['ticker'].nunique()} 只")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
