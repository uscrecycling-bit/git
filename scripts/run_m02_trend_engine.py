"""CLI runner for SQRC V3.0 M02 Trend Identification Engine.

Generates:
- Single-symbol latest M02 Chinese Markdown + JSON analysis report
- Multi-panel PNG trend lifecycle chart (validated via `validate_chart_png`)
- Independent 12-asset non-SPY validation report (strictly `< SEAL_START` by default!)
- Pre-registration ledger (`m02_preregistration.json`)

Strictly read-only with respect to SQM production weights and trading systems.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant_lab.m02_trend_engine import (
    M02_INDEPENDENT_UNIVERSE,
    M02_PREREGISTRATION_LEDGER,
    M02TrendEngine,
    compute_murphy_intermarket,
    load_ohlcv_csv,
    render_m02_trend_png,
    run_independent_multi_asset_validation,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run SQRC V3.0 M02 Trend Engine & Independent Validation")
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root")
    parser.add_argument("--symbol", type=str, default="NVDA", help="Target symbol for single-asset report & chart")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports" / "m02", help="Output report directory")
    parser.add_argument("--skip-chart", action="store_true", help="Skip PNG chart generation")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = M02TrendEngine(root=args.root)
    report, ohlcv, w_df, e_df, t_df, p_df = engine.evaluate(args.symbol)

    (out_dir / "m02_latest_report.md").write_text(report.render_markdown_report() + "\n", encoding="utf-8")
    (out_dir / "m02_latest_report.json").write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )

    # Independent non-SPY multi-asset validation (strictly allow_sealed=False by default!)
    frames = {}
    for sym in M02_INDEPENDENT_UNIVERSE:
        df = load_ohlcv_csv(args.root, sym)
        if df is not None:
            frames[sym] = df
    im = {s: (load_ohlcv_csv(args.root, s)["Close"] if load_ohlcv_csv(args.root, s) is not None else None) for s in ("SPY", "TLT", "HYG", "GLD", "USO")}
    val = run_independent_multi_asset_validation(
        frames,
        spy_close=im["SPY"], tlt_close=im["TLT"], hyg_close=im["HYG"], gld_close=im["GLD"], uso_close=im["USO"],
        allow_sealed=False,
    )
    (out_dir / "m02_independent_validation_report.json").write_text(
        json.dumps(val, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    (out_dir / "m02_preregistration.json").write_text(
        json.dumps(M02_PREREGISTRATION_LEDGER, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )

    if not args.skip_chart and not ohlcv.empty and not p_df.empty:
        murphy_df = compute_murphy_intermarket(
            ohlcv.index, spy_close=im["SPY"], tlt_close=im["TLT"], hyg_close=im["HYG"], gld_close=im["GLD"], uso_close=im["USO"],
        )
        chart_path, ok, msg = render_m02_trend_png(
            args.symbol.upper(), ohlcv, w_df, t_df, p_df,
            out_dir / "m02_trend_phases_overview.png", murphy_df=murphy_df,
        )
        print(f"M02 chart: {chart_path} valid={ok} ({msg})")

    print(f"M02 {report.symbol}: phase={report.current_phase} ({report.current_phase_zh}) as_of={report.as_of}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
