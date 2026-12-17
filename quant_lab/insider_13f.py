"""Point-in-time signals from SEC Form 4 and 13F bulk archives."""
from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from quant_lab.sec_smart_money import FUNDS
from quant_lab.backtest_utils import split_cohorts


def read_tables(path, *tables):
    with ZipFile(path) as archive:
        names = {Path(n).stem.upper(): n for n in archive.namelist() if n.lower().endswith(".tsv")}
        return tuple(pd.read_csv(archive.open(names[t]), sep="\t", dtype=str,
                                 keep_default_na=False, encoding="utf-8") for t in tables)


def filed_date(values):
    return pd.to_datetime(values, format="mixed", errors="coerce")


def form4(path):
    form, owners, tx = read_tables(path, "SUBMISSION", "REPORTINGOWNER", "NONDERIV_TRANS")
    flag = form.get("AFF10B5ONE", pd.Series("", index=form.index)).str.upper().isin(["1", "Y", "TRUE"])
    form = form.loc[form.DOCUMENT_TYPE.eq("4") & ~flag, ["ACCESSION_NUMBER", "FILING_DATE", "ISSUERTRADINGSYMBOL"]]
    eligible = owners.RPTOWNER_RELATIONSHIP.str.contains(r"OFFICER|DIRECTOR", case=False, regex=True)
    owners = owners.loc[eligible, ["ACCESSION_NUMBER", "RPTOWNERCIK"]].drop_duplicates()
    # When a filing is jointly reported, its dollar value is counted once.
    owner_sets = owners.groupby("ACCESSION_NUMBER").RPTOWNERCIK.agg(frozenset).rename("owners")
    tx = tx.loc[tx.TRANS_CODE.isin(["P", "S"])].copy()
    tx["value"] = (pd.to_numeric(tx.TRANS_SHARES, errors="coerce")
                   * pd.to_numeric(tx.TRANS_PRICEPERSHARE, errors="coerce")).where(
                       tx.TRANS_CODE.eq("P"), lambda s: -s)
    tx = tx.loc[tx.value.abs() > 0].copy()
    tx["buyers"] = tx.TRANS_CODE.eq("P")
    aggregate = tx.groupby("ACCESSION_NUMBER").agg(value=("value", "sum"), buys=("buyers", "any"))
    out = form.join(owner_sets, on="ACCESSION_NUMBER").join(aggregate, on="ACCESSION_NUMBER").dropna(subset=["owners", "value"])
    out["filed"] = filed_date(out.FILING_DATE)
    out["ticker"] = out.ISSUERTRADINGSYMBOL.str.strip().str.upper().str.replace(".", "-", regex=False)
    return out[["ACCESSION_NUMBER", "filed", "ticker", "owners", "value", "buys"]].dropna(subset=["filed"])


def insider_events(rows):
    signals = []
    for ticker, group in rows.groupby("ticker", sort=False):
        group = group.sort_values("filed")
        for day, change in group.groupby("filed"):
            window = group.loc[group.filed.between(day - pd.Timedelta(days=89), day)]
            owners = set().union(*window.loc[window.buys, "owners"])
            qualified = window.value.sum() > 0 and (window.value.sum() >= 100_000 or len(owners) >= 2)
            prior = window.loc[window.filed < day]
            prior_owners = set().union(*prior.loc[prior.buys, "owners"])
            active = prior.value.sum() > 0 and (prior.value.sum() >= 100_000 or len(prior_owners) >= 2)
            if qualified and not active and change.buys.any():
                signals.append((day, ticker))
    return pd.DataFrame(signals, columns=["filed", "ticker"])


def form13f(path):
    form, entries = read_tables(path, "SUBMISSION", "INFOTABLE")
    form = form.loc[form.SUBMISSIONTYPE.eq("13F-HR") & pd.to_numeric(form.CIK, errors="coerce").isin(FUNDS),
                    ["ACCESSION_NUMBER", "FILING_DATE", "CIK", "PERIODOFREPORT"]].copy()
    form["filed"] = filed_date(form.FILING_DATE)
    form["quarter"] = filed_date(form.PERIODOFREPORT).dt.to_period("Q")
    entries = entries.loc[entries.PUTCALL.eq("") & entries.SSHPRNAMTTYPE.str.upper().eq("SH")].copy()
    entries["shares"] = pd.to_numeric(entries.SSHPRNAMT, errors="coerce")
    entries = entries.loc[entries.shares.gt(0)]
    rows = form.merge(entries[["ACCESSION_NUMBER", "CUSIP", "shares"]], on="ACCESSION_NUMBER")
    return rows[["ACCESSION_NUMBER", "CIK", "filed", "quarter", "CUSIP", "shares"]].dropna()


def fund_votes(rows):
    votes = []
    for fund, filings in rows.groupby("CIK", sort=False):
        known = {}
        snapshots = list(filings.groupby(["filed", "quarter", "ACCESSION_NUMBER"], sort=True))
        for (filed, quarter, _), pieces in snapshots:
            if quarter in known:
                continue
            previous = known.get(quarter - 1)
            shares = pieces.groupby("CUSIP").shares.sum()
            if previous is not None:
                added = shares.loc[shares.gt(previous.reindex(shares.index, fill_value=0))]
                votes.extend((filed, quarter, identifier, fund) for identifier in added.index)
            known[quarter] = shares
    return pd.DataFrame(votes, columns=["filed", "quarter", "cusip", "fund"])


def map_votes(votes, mapping):
    mapped = votes.merge(mapping, on="cusip", how="inner")
    valid = (mapped.filed.ge(mapped.valid_from) & mapped.filed.ge(mapped.known_on)
             & (mapped.valid_to.isna() | mapped.filed.lt(mapped.valid_to)))
    out = mapped.loc[valid, ["filed", "quarter", "fund", "cusip", "ticker"]].drop_duplicates()
    ambiguous = out.duplicated(["filed", "quarter", "fund", "cusip"], keep=False)
    return out.loc[~ambiguous]


def consensus_events(votes):
    ordered = votes.sort_values("filed").drop_duplicates(["quarter", "ticker", "fund"])
    count = ordered.groupby(["quarter", "ticker"]).cumcount()
    return ordered.loc[count.eq(2), ["filed", "ticker"]].drop_duplicates()


def next_entries(events, sessions):
    positions = sessions.searchsorted(events.filed, side="right")
    result = events.loc[positions < len(sessions)].copy()
    result["entry"] = sessions[positions[positions < len(sessions)]]
    return result.drop_duplicates(["entry", "ticker"])


def cohort_for_trade(signal, entry_idx, exit_idx, sessions, split):
    """Classify a 13F trade by its actual next-open entry and exit sessions."""
    sessions = pd.DatetimeIndex(sessions)
    if not (0 <= entry_idx < exit_idx < len(sessions)):
        return None
    discovery, validation = split_cohorts(
        pd.DatetimeIndex([pd.Timestamp(signal)]), None, pd.Timestamp(split),
        sessions=sessions, holding_sessions=exit_idx - entry_idx,
    )
    if discovery[0]:
        return "discovery"
    if validation[0]:
        return "validation"
    return None

