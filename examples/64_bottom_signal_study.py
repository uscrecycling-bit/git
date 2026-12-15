"""Point-in-time event study of archived resonance-board bottom labels."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import bottom_signal_study as study  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(signals_path: Path, prices_path: Path, members_path: Path, baseline_path: Path,
        output: Path) -> str:
    raw = pd.read_csv(signals_path, dtype={"代码": str})
    members = study.load_members(members_path)
    obj = pd.read_pickle(prices_path)
    meta = obj.get("metadata", {})
    if meta.get("source") != "alpaca" or meta.get("feed") != "SIP":
        raise ValueError("价格输入必须为 Alpaca SIP 单源缓存")
    opens = obj["prices"]["Open"].sort_index()
    today = pd.Timestamp.now(tz="America/New_York").normalize().tz_localize(None)
    opens = opens.loc[opens.index < today]
    sessions = pd.DatetimeIndex(opens.index)
    events, audit = study.archived_events(raw, members, sessions=sessions)
    returns, coverage = study.event_returns(events, opens, members)
    baseline = study.master_bottom_baseline(baseline_path)
    report = study.render(events, returns, coverage, audit, sessions, baseline,
                          sha256(signals_path), members.index.max())
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signals", type=Path, default=ROOT / "data/signals/底部买入.csv")
    parser.add_argument("--prices", type=Path, default=Path(os.getenv("PRICE_CACHE", ROOT / "data_cache/prices_alpaca.pkl")))
    parser.add_argument("--members", type=Path, default=ROOT / "data_cache/sp500_members.csv")
    parser.add_argument("--baseline", type=Path, default=ROOT / "data/masters/回测.json")
    parser.add_argument("--output", type=Path, default=ROOT / "backtests/底部判断事件回测.md")
    args = parser.parse_args()
    report = run(args.signals, args.prices, args.members, args.baseline, args.output)
    print(report)


if __name__ == "__main__":
    main()

