"""CLI runner for SQRC V3.0 M01 Market Environment Engine (G02).

Generates:
- Latest M01 market analysis report (Markdown + JSON)
- Historical backtest report (2008 / 2020 / 2022 / 2023+)
- Rolling out-of-sample (OOS) validation report (with W1-W6 warning metrics)
- Multi-panel Market Breadth & Regime PNG visualization (`m01_market_breadth_overview.png`)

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

from quant_lab.m01_market_regime import (
    M01_PREREGISTRATION_LEDGER,
    M01MarketRegimeEngine,
    render_m01_overview_png,
    rolling_oos_validation,
    run_historical_backtest,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run SQRC V3.0 M01 Market Regime Engine & Backtest")
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports" / "m01", help="Output report directory")
    parser.add_argument("--skip-chart", action="store_true", help="Skip matplotlib PNG generation")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = M01MarketRegimeEngine(root=args.root)
    report, macro_panel, breadth_df, states_df = engine.evaluate()

    (out_dir / "m01_latest_report.md").write_text(report.render_markdown_report() + "\n", encoding="utf-8")
    (out_dir / "m01_latest_report.json").write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )

    bt = run_historical_backtest(macro_panel, breadth_df)
    (out_dir / "m01_historical_backtest_report.json").write_text(
        json.dumps(bt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )

    oos = rolling_oos_validation(macro_panel, breadth_df)
    (out_dir / "m01_oos_validation_report.json").write_text(
        json.dumps(oos, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    (out_dir / "m01_preregistration.json").write_text(
        json.dumps(M01_PREREGISTRATION_LEDGER, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )

    if not args.skip_chart and not macro_panel.empty and not states_df.empty:
        chart_path, ok, msg = render_m01_overview_png(
            macro_panel,
            states_df,
            out_dir / "m01_market_breadth_overview.png",
            breadth_df=breadth_df,
            sector_rotation={"rows": report.sector_rotation_ranking, "as_of": report.as_of},
        )
        print(f"M01 chart: {chart_path} valid={ok} ({msg})")

    print(f"M01 latest state: {report.current_state} ({report.current_state_zh}) as_of={report.as_of}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
