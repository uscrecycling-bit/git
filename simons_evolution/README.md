# Simons Evolution Engine (SEE)

SEE is the research control loop for the existing model and shared data. This first executable slice evaluates the saved SPY out-of-sample forecast record, learns from mature outcomes, creates a dated audit report, and queues a deduplicated GitHub research issue when the recent forecast stops beating its stored baseline.

## Run locally

```bash
python -m pip install pandas numpy
python scripts/see_daily.py
```

To let the daily GitHub Action create issues, it uses the repository-scoped `GITHUB_TOKEN` and `issues: write`. Local runs can request the same behavior by setting `GITHUB_TOKEN` and `GITHUB_REPOSITORY`, then passing `--enqueue`.

## Guardrails

- Reads the existing `data/forecast/spy_oos.csv`; it does not create or duplicate a securities database.
- Excludes the trailing 21 trading sessions (20-session target entered at the next open) and requires realized labels.
- Reports forecast Brier skill, accuracy, return, calibration bins, and annual error summaries.
- The only automatic task is an idempotent diagnostic routed through the shared AOE registry and GitHub Issues queue. It remains in `queued_waiting_for_agent` until an Agent claims it. The bridge does not call an AI provider, launch training, change weights, replace the champion, emit a trading order, or treat the diagnostic threshold as statistical validation.
- Missing/invalid data fails closed. All candidate strategies still require preregistration and the validation rules in `shared/统一训练方案.md`.

This is the first operational SEE loop, not the entire autonomous research roadmap. Candidate-to-Champion paired OOS logging and the paper-trial lifecycle remain separate required stages before any weight proposal can be safely applied.

## Monthly Champion / Challenger check

`.github/workflows/see_monthly.yml` reuses the Alpaca spliced data center and
`examples/monthly_ic_data_center.py` on the first Saturday each month. The
workflow's schedule gate also checks `data/simons/auto_upgrade.json`; a disabled
switch skips the data fetch and training. It publishes a reproducible monthly
audit artifact and a compact report under `reports/see/monthly_upgrade/`.

`simons_evolution.auto_upgrade` compares only an explicit paired OOS competition
record. The champion and challenger must share the recorded Alpaca snapshot,
their time-separated discovery/validation periods, 10 bps one-way costs, code/parameter/seed provenance, and a
passed independent review. It checks Rank IC, excess return, Newey-West t,
the unified `p < 0.01` cutoff, deflated Sharpe, drawdown, turnover, and rising/stressed/correction regimes. A challenger must also match the frozen monthly IC weight output and use only explicitly approved factors in `auto_upgrade.json`.
The monthly IC output currently has no nonempty PIT `scored_weights`, and no
paired production-Champion outcome archive exists. Therefore the workflow
correctly reports `blocked_no_trained_candidate` today; it does not invent a
challenger or alter the live scoring code. Historical factor research is not a
production Champion comparison.

This first increment only records eligibility. It deliberately does not activate
a challenger: the repository has no paired Champion outcome archive, and the
official SQM currently has no persisted candidate-weight interface. The next
required work is to collect true Champion/Challenger paper outcomes under the
same daily signals and wire trial/promote/rollback state into the model runner.
The newest handoff selects the fully automatic (B) model-upgrade policy; code
changes still follow the repository's Claude-reviewed PR process.


## Matured forecast error analysis

`simons_evolution.error_learning` reuses the existing maturity gate, groups SPY probability Brier errors by a forecast-time market-state proxy, and accepts security groups only from explicit point-in-time fields. A group is only a research candidate after minimum sample thresholds and positive error excess in both chronological halves. Daily Actions publish the report and send stable, deduplicated hypothesis or missing-data tasks to the existing AOE GitHub Issues queue. These are exploratory diagnostics, not significance claims, signals, or weight changes.

The current forecast archive is SPY-only and has no industry/security characteristics, so those dimensions are reported missing; AOE receives one coverage task instead of SEE fabricating groups. The follow-up must use non-overlapping outcomes or 20-session blocks and the unified validation standard.
