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

This is the first operational SEE loop, not the entire autonomous research roadmap. Separate approved stages are needed for factor discovery, bounded candidate training, purged validation, model competition, and upgrade requests.


## Matured forecast error analysis

`simons_evolution.error_learning` reuses the existing maturity gate, groups SPY probability Brier errors by a forecast-time market-state proxy, and accepts security groups only from explicit point-in-time fields. A group is only a research candidate after minimum sample thresholds and positive error excess in both chronological halves. Daily Actions publish the report and send stable, deduplicated hypothesis or missing-data tasks to the existing AOE GitHub Issues queue. These are exploratory diagnostics, not significance claims, signals, or weight changes.

The current forecast archive is SPY-only and has no industry/security characteristics, so those dimensions are reported missing; AOE receives one coverage task instead of SEE fabricating groups. The follow-up must use non-overlapping outcomes or 20-session blocks and the unified validation standard.
