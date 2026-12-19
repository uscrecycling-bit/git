"""Download a versioned S&P 500 PIT snapshot and fail if it is >5 sessions stale."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import sp500_members as spm  # noqa: E402

API = "https://api.github.com/repos/chinobing/historical_sp500_constituents/commits/{}"
OLD_RAW = ("https://raw.githubusercontent.com/fja05680/sp500/" + spm.OLD_SOURCE_COMMIT +
           "/S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv")


def fetch_source(ref: str = "main", timeout: int = 120):
    response = requests.get(API.format(ref), headers={"Accept": "application/vnd.github+json"}, timeout=30)
    response.raise_for_status()
    commit = response.json()["sha"]
    url = f"{spm.RAW_BASE}/{commit}/{spm.SOURCE_FILE}"
    data = requests.get(url, timeout=timeout)
    data.raise_for_status()
    old_response = requests.get(OLD_RAW, timeout=timeout)
    old_response.raise_for_status()
    return commit, data.content, old_response.content


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--price-cache", type=Path, default=Path("data_cache/prices_alpaca.pkl"))
    parser.add_argument("--output", type=Path, default=Path("out/sp500_members.csv"))
    parser.add_argument("--manifest", type=Path, default=Path("data/sp500_members_manifest.json"))
    parser.add_argument("--license-output", type=Path, default=Path("out/sp500_source_LICENSE.txt"))
    parser.add_argument("--source-ref", default="main", help="branch or immutable commit SHA")
    parser.add_argument("--max-stale-sessions", type=int, default=5)
    args = parser.parse_args(argv)

    cached = pd.read_pickle(args.price_cache)
    prices = cached.get("prices") if isinstance(cached, dict) else cached
    sessions = pd.DatetimeIndex(prices["Close"].index)
    source_commit, content, old_content = fetch_source(args.source_ref)
    # Do not publish an upstream pre-open/weekend snapshot newer than the
    # latest Alpaca session. Future snapshots are discarded before freshness.
    latest_market = pd.Timestamp(sessions.max()).normalize()
    frame, source_audit = spm.splice_sources(old_content, content, latest_market)
    frame = frame.loc[frame.date.le(latest_market)].copy()
    gap = spm.trading_day_gap(frame.date.max(), sessions)
    if gap > args.max_stale_sessions:
        raise SystemExit(f"S&P PIT stale by {gap} Alpaca sessions (> {args.max_stale_sessions}); refusing to publish")
    manifest = spm.build_manifest(content, frame, source_commit, latest_market, gap)
    manifest.update(source_audit)
    manifest["new_source_commit"] = source_commit
    args.output.parent.mkdir(parents=True, exist_ok=True)
    serialized = frame.assign(tickers=frame["set"].map(lambda members: ",".join(sorted(members))))
    serialized[["date", "tickers"]].to_csv(args.output, index=False)
    old_license_url = f"https://raw.githubusercontent.com/{spm.OLD_SOURCE_REPO}/{spm.OLD_SOURCE_COMMIT}/LICENSE"
    new_license_url = f"{spm.RAW_BASE}/{source_commit}/LICENSE"
    old_license = requests.get(old_license_url, timeout=30)
    old_license.raise_for_status()
    new_license = requests.get(new_license_url, timeout=30)
    new_license.raise_for_status()
    args.license_output.parent.mkdir(parents=True, exist_ok=True)
    combined_license = (b"SOURCE 1: fja05680/sp500 historical components\n\n" + old_license.content +
                        b"\n\nSOURCE 2: chinobing/historical_sp500_constituents\n\n" + new_license.content)
    args.license_output.write_bytes(combined_license)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

