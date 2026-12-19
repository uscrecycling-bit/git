"""Fetch and audit the community-maintained historical S&P 500 snapshots.

The feed is not an official S&P DJI product. Its commit and content hash are
recorded so a point-in-time universe used by a study can be reproduced.
"""
from __future__ import annotations

import hashlib
import io

import pandas as pd

SOURCE_REPO = "chinobing/historical_sp500_constituents"
SOURCE_FILE = "sp_500_historical_components.csv"
RAW_BASE = f"https://raw.githubusercontent.com/{SOURCE_REPO}"
OLD_SOURCE_REPO = "fja05680/sp500"
OLD_SOURCE_COMMIT = "a2430f2af0c79ddf0748e91de11bdeb1616ab5a7"
OLD_SOURCE_FILE = "S&P 500 Historical Components & Changes (Updated).csv"
SPLICE_DATE = pd.Timestamp("2026-08-18")


def parse_snapshots(content: bytes | str) -> pd.DataFrame:
    frame = pd.read_csv(io.BytesIO(content.encode("utf-8") if isinstance(content, str) else content), dtype=str)
    if not {"date", "tickers"}.issubset(frame.columns):
        raise ValueError("S&P PIT source must contain date,tickers columns")
    frame = frame[["date", "tickers"]].dropna(subset=["date", "tickers"]).copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="raise").dt.normalize()
    # The upstream feed occasionally appends corrections as a second row for
    # the same snapshot. Preserve its last-published row deterministically.
    frame["_source_order"] = range(len(frame))
    frame = (frame.sort_values(["date", "_source_order"], kind="stable")
             .drop_duplicates("date", keep="last").drop(columns="_source_order")
             .reset_index(drop=True))
    if frame.empty:
        raise ValueError("S&P PIT source is empty")
    sets = []
    for row in frame["tickers"]:
        members = {x.strip().upper().replace(".", "-") for x in str(row).split(",") if x.strip()}
        if not members:
            raise ValueError("empty S&P 500 snapshot")
        sets.append(members)
    frame["set"] = sets
    return frame


def splice_sources(old_content: bytes | str, new_content: bytes | str,
                   latest_market_session) -> tuple[pd.DataFrame, dict]:
    """Use the delisted-name-rich historical source through the verified seam,
    then the newer PIT feed. The seam must agree exactly; never silently fall
    back to a current-members list.
    """
    old, new = parse_snapshots(old_content), parse_snapshots(new_content)
    market_date = pd.Timestamp(latest_market_session).normalize()
    old = old.loc[old.date.le(SPLICE_DATE)]
    new = new.loc[new.date.le(market_date)]
    left = old.loc[old.date.eq(SPLICE_DATE)]
    right = new.loc[new.date.eq(SPLICE_DATE)]
    if left.empty or right.empty:
        raise ValueError(f"both sources must contain splice date {SPLICE_DATE.date()}")
    if left.iloc[-1]["set"] != right.iloc[-1]["set"]:
        raise ValueError("old/new S&P PIT sources disagree at splice date")
    result = pd.concat([old.loc[old.date.le(SPLICE_DATE)],
                        new.loc[new.date.gt(SPLICE_DATE)]], ignore_index=True)
    result = result.sort_values("date", kind="stable").reset_index(drop=True)
    if result.empty or result.iloc[0]["date"] > pd.Timestamp("1996-01-02"):
        raise ValueError("hybrid PIT history does not reach 1996")
    comparison = {}
    for date in ("2016-01-04", "2018-01-02", "2020-01-02", "2024-01-02", "2026-08-18"):
        d = pd.Timestamp(date)
        a = old.loc[old.date.le(d)].iloc[-1]
        b = new.loc[new.date.le(d)].iloc[-1]
        comparison[date] = {"old_count": len(a["set"]), "new_count": len(b["set"]),
                            "old_only": sorted(a["set"] - b["set"]),
                            "new_only": sorted(b["set"] - a["set"])}
    raw_new = pd.read_csv(io.BytesIO(new_content.encode() if isinstance(new_content, str) else new_content), dtype=str)
    raw_dates = pd.to_datetime(raw_new["date"], errors="coerce").dt.normalize()
    return result, {"splice_date": SPLICE_DATE.date().isoformat(),
                    "old_source_commit": OLD_SOURCE_COMMIT,
                    "old_source_sha256": hashlib.sha256(old_content.encode() if isinstance(old_content, str) else old_content).hexdigest(),
                    "new_source_duplicate_rows": int(raw_dates.duplicated(keep="last").sum()),
                    "source_comparison": comparison}


def trading_day_gap(last_snapshot, sessions: pd.DatetimeIndex) -> int:
    sessions = pd.DatetimeIndex(pd.to_datetime(sessions)).normalize().unique().sort_values()
    if sessions.empty:
        raise ValueError("Alpaca session history is empty")
    last_snapshot = min(pd.Timestamp(last_snapshot).normalize(), sessions.max())
    return int((sessions > last_snapshot).sum())


def build_manifest(content: bytes, frame: pd.DataFrame, source_commit: str,
                   latest_market_session, gap: int) -> dict:
    return {
        "source_repository": SOURCE_REPO,
        "source_file": SOURCE_FILE,
        "source_commit": source_commit,
        "source_url": f"{RAW_BASE}/{source_commit}/{SOURCE_FILE}",
        "source_license": f"https://github.com/{SOURCE_REPO}/blob/{source_commit}/LICENSE",
        "source_is_official_spdj": False,
        "sha256": hashlib.sha256(content).hexdigest(),
        "first_snapshot": frame.date.min().date().isoformat(),
        "last_snapshot": frame.date.max().date().isoformat(),
        "latest_market_session": pd.Timestamp(latest_market_session).date().isoformat(),
        "trading_sessions_behind": int(gap),
        "snapshot_rows": int(len(frame)),
        "latest_member_count": int(len(frame.iloc[-1].set)),
        "historical_members_retained": True,
    }

