"""Zero-cost official data extensions; research only, no scoring or trading.

Only Treasury/BLS/EIA public government numeric snapshots are eligible for the
public repository. Nasdaq directories and ALFRED vintage files are local-only
until redistribution and private storage are approved.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

TREASURY_ARCHIVE = "https://home.treasury.gov/system/files/276/yield-curve-rates-1990-2024.csv"
TREASURY_XML = "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/pages/xml"
NASDAQ = "https://www.nasdaqtrader.com/dynamic/SymDir/"
BLS = "https://api.bls.gov/publicAPI/v2/timeseries/data/"
ALFRED = "https://alfred.stlouisfed.org/graph/alfredgraph.csv"
EIA_XLS = "https://www.eia.gov/dnav/pet/hist_xls/WCESTUS1w.xls"
# EIA returns 403 to the short collector agent. The same official workbook
# accepts a browser-like agent. No API key, still the current vintage only.
EIA_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; SQRC research data collector/1.0; +https://github.com/uscrecycling-bit/git)",
    "Accept": "*/*",
}
BLS_IDS = ("CUUR0000SA0", "LNS14000000", "CES0000000001")
VINTAGE_IDS = ("UNRATE", "CPIAUCSL", "PAYEMS", "GDPC1")
MATURITIES = {"1 Mo": "1MONTH", "1.5 Mo": "1_5MONTH", "2 Mo": "2MONTH",
              "3 Mo": "3MONTH", "4 Mo": "4MONTH", "6 Mo": "6MONTH",
              **{f"{n} Yr": f"{n}YEAR" for n in (1, 2, 3, 5, 7, 10, 20, 30)}}


def fetch_bytes(url, params=None, headers=None):
    if params:
        url += "?" + urllib.parse.urlencode(params)
    if headers is None:
        headers = {} if url.startswith(ALFRED + "?") else {"User-Agent": "SQRC research data collector/1.0"}
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=35) as response:
                data = response.read(25_000_001)
                if len(data) > 25_000_000:
                    raise ValueError("response too large")
                return data
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise RuntimeError(f"HTTP {exc.code}") from None
        except (urllib.error.URLError, TimeoutError):
            if attempt == 2:
                raise RuntimeError("network unavailable") from None
        time.sleep(2 ** attempt)
    raise RuntimeError("request failed")


def fetch(url, params=None):
    return fetch_bytes(url, params).decode("utf-8-sig")


def number(value):
    if value is None or str(value).strip() in ("", ".", "N/A", "NA", "-"):
        return ""
    n = float(str(value).replace(",", ""))
    if not (-float("inf") < n < float("inf")):
        raise ValueError("non-finite value")
    return n


def require_rows(rows, key):
    if not rows:
        raise ValueError("empty dataset")
    keys = [tuple(r[k] for k in key) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate keys")
    return sorted(rows, key=lambda r: tuple(r[k] for k in key))


def treasury_row(d, rates):
    row = {"date": d, "source": "US Treasury", "unit": "percent"}
    row.update({m: number(rates.get(m)) for m in MATURITIES})
    row["10y_minus_2y_pp"] = (round(row["10 Yr"] - row["2 Yr"], 6)
                               if row["2 Yr"] != "" and row["10 Yr"] != "" else "")
    # Market close usage conservatively delayed to the next calendar day.
    # Not an exact publication timestamp nor historical revision archive.
    row["usable_from_date"] = (date.fromisoformat(d) + timedelta(days=1)).isoformat()
    return row


def parse_treasury_archive(text):
    rows = []
    for r in csv.DictReader(io.StringIO(text)):
        d = datetime.strptime(r["Date"], "%m/%d/%y").date().isoformat()
        rows.append(treasury_row(d, r))
    return require_rows(rows, ("date",))


def parse_treasury_xml(text, year):
    rows = []
    for p in ET.fromstring(text).iter():
        if p.tag.split("}")[-1] != "properties":
            continue
        fields = {v.tag.split("}")[-1]: v.text for v in p}
        d = date.fromisoformat(fields["NEW_DATE"][:10])
        if d.year != year:
            raise ValueError("unexpected year in Treasury feed")
        rows.append(treasury_row(d.isoformat(), {m: fields.get("BC_" + k) for m, k in MATURITIES.items()}))
    return require_rows(rows, ("date",))


def treasury(today):
    # The official fixed archive covers 1990–2024. Refresh all later years
    # from the official feed; a failed year never replaces the prior table.
    rows = parse_treasury_archive(fetch(TREASURY_ARCHIVE))
    if rows[0]["date"][:4] != "1990" or rows[-1]["date"][:4] != "2024":
        raise ValueError("incomplete Treasury archive")
    for year in range(2025, today.year + 1):
        rows += parse_treasury_xml(fetch(TREASURY_XML, {"data": "daily_treasury_yield_curve",
                                                        "field_tdr_date_value": year}), year)
    rows = require_rows(rows, ("date",))
    latest = date.fromisoformat(rows[-1]["date"])
    if sum(r["10y_minus_2y_pp"] != "" for r in rows) / len(rows) < .95:
        raise ValueError("Treasury core coverage below 95%")
    if latest > today or (today - latest).days > 10:
        raise ValueError("Treasury latest date invalid/stale")
    return rows


def parse_nasdaq(text, file_name, observed_at):
    reader = csv.DictReader(io.StringIO(text), delimiter="|")
    symbol_col = "Symbol" if file_name == "nasdaqlisted.txt" else "ACT Symbol"
    required = {symbol_col, "Test Issue", "ETF", "Security Name"}
    if not required.issubset(reader.fieldnames or []):
        raise ValueError("Nasdaq directory schema changed")
    rows, creation = [], None
    for r in reader:
        symbol = r[symbol_col].strip()
        if symbol.startswith("File Creation Time:"):
            creation = datetime.strptime(symbol.split(": ", 1)[1], "%m%d%Y%H:%M").isoformat()
            continue
        if not symbol or r["Test Issue"] == "Y":
            continue
        if r["Test Issue"] != "N":
            raise ValueError("unexpected test issue flag")
        rows.append({"symbol": symbol, "name": r["Security Name"], "etf": r["ETF"],
                     "listing": r.get("Market Category") or r.get("Exchange"),
                     "source_file": file_name, "observed_at": observed_at})
    if creation is None:
        raise ValueError("missing Nasdaq creation footer")
    # Footer is source local time, not an exchange listing event.
    for row in rows:
        row["file_creation_et"] = creation
    return require_rows(rows, ("symbol",))


def parse_bls(text, series, observed_at):
    payload = json.loads(text)
    if payload.get("status") != "REQUEST_SUCCEEDED":
        raise ValueError("BLS unsuccessful response")
    matches = [r for r in payload["Results"]["series"] if r["seriesID"] == series]
    if len(matches) != 1:
        raise ValueError("unexpected BLS series")
    rows = []
    for row in matches[0]["data"]:
        if not re.fullmatch(r"M(0[1-9]|1[0-2])", row["period"]):
            continue
        obs = date(int(row["year"]), int(row["period"][1:]), 1).isoformat()
        val = number(row["value"])
        if val != "":
            rows.append({"series": series, "date": obs, "value": val,
                         "observed_at": observed_at, "source": "BLS",
                         "pit_status": "current_vintage_only"})
    return require_rows(rows, ("series", "date"))


def parse_alfred(text, series, vintage, observed_at):
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames or len(reader.fieldnames) != 2 or reader.fieldnames[0] != "observation_date":
        raise ValueError("ALFRED vintage not explicitly confirmed")
    expected = reader.fieldnames[1]
    if not re.fullmatch(re.escape(series) + r"_\d{8}", expected):
        raise ValueError("ALFRED vintage not explicitly confirmed")
    actual = datetime.strptime(expected.rsplit("_", 1)[1], "%Y%m%d").date().isoformat()
    if actual > vintage:
        raise ValueError("ALFRED returned a future vintage")
    rows = []
    for row in reader:
        d = date.fromisoformat(row["observation_date"]).isoformat()
        val = number(row[expected])
        if val == "":
            continue
        if d > actual:
            raise ValueError("observation after actual vintage")
        rows.append({"series": series, "date": d, "value": val,
                     "vintage_date": actual, "requested_vintage_date": vintage,
                     "usable_from_date": (date.fromisoformat(actual) + timedelta(days=1)).isoformat(),
                     "observed_at": observed_at, "source": "ALFRED"})
    return require_rows(rows, ("series", "date", "vintage_date"))


def parse_eia(data, observed_at):
    # Official public workbook; no API key is needed. XLS dependency is
    # optional for other collectors and explicitly installed by the workflow.
    import xlrd

    book = xlrd.open_workbook(file_contents=data)
    sheet = book.sheet_by_name("Data 1")
    if sheet.cell_value(1, 1) != "WCESTUS1":
        raise ValueError("unexpected EIA source key")
    rows = []
    for i in range(3, sheet.nrows):
        d, value = sheet.row_values(i)[:2]
        if value == "":
            continue
        obs = xlrd.xldate_as_datetime(d, book.datemode).date().isoformat()
        rows.append({"series": "WCESTUS1", "date": obs, "value": number(value),
                     "unit": "thousand barrels", "observed_at": observed_at,
                     "source": "EIA", "pit_status": "current_vintage_only"})
    return require_rows(rows, ("date",))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--public-dir", type=Path, default=Path("data/macro/free_sources"))
    p.add_argument("--private-dir", type=Path, default=Path("data_cache/free_source_private"))
    p.add_argument("--vintage", action="append", help="ALFRED snapshot date (repeatable YYYY-MM-DD)")
    p.add_argument("--source", action="append", choices=["treasury", "bls", "nasdaq", "alfred", "eia"])
    args = p.parse_args(argv)
    now = datetime.now(timezone.utc)
    today = now.date()
    observed = now.isoformat()
    vintages = sorted(set(args.vintage or [(today - timedelta(days=1)).isoformat()]))
    if any(date.fromisoformat(v) >= today for v in vintages):
        p.error("vintage must be before today")
    selected = args.source or ["treasury", "bls", "nasdaq", "alfred", "eia"]
    report = {"observed_at": observed, "research_only": True, "sources": {}}

    def collect(name, path, loader, date_field, max_age_days=None):
        try:
            rows = loader()
            dates = [r[date_field] for r in rows]
            if max_age_days is not None:
                age = (today - date.fromisoformat(max(dates)[:10])).days
                if age < 0 or age > max_age_days:
                    raise ValueError("source freshness outside expected range")
            write_csv(path, rows)
            report["sources"][name] = {"status": "success", "rows": len(rows),
                                       "first": min(dates), "last": max(dates)}
            if "vintage_date" in rows[0]:
                report["sources"][name]["actual_vintage_date"] = rows[0]["vintage_date"]
                report["sources"][name]["requested_vintage_date"] = rows[0]["requested_vintage_date"]
        except Exception as exc:
            # No raw response or secret-bearing request URL is ever logged.
            report["sources"][name] = {"status": "failed", "error_type": type(exc).__name__,
                                       "previous_preserved": path.exists()}

    if "treasury" in selected:
        collect("treasury", args.public_dir / "treasury_curve.csv", lambda: treasury(today), "date")
    if "bls" in selected:
        def bls_rows():
            out = []
            for series in BLS_IDS:
                part = parse_bls(fetch(BLS + series, {"startyear": today.year - 9,
                                                     "endyear": today.year}), series, observed)
                age = (today - date.fromisoformat(part[-1]["date"])).days
                if not 0 <= age <= 90:
                    raise ValueError("BLS series stale")
                out.extend(part)
            return require_rows(out, ("series", "date"))
        collect("bls", args.public_dir / "bls_current.csv", bls_rows, "date")
    if "eia" in selected:
        collect("eia", args.public_dir / "eia_crude_stocks_current.csv",
                lambda: parse_eia(fetch_bytes(EIA_XLS, headers=EIA_HEADERS), observed), "date", 28)
    if "nasdaq" in selected:
        for file in ("nasdaqlisted.txt", "otherlisted.txt"):
            collect(file, args.private_dir / "nasdaq" / today.isoformat() / (file + ".csv"),
                    lambda file=file: parse_nasdaq(fetch(NASDAQ + file), file, observed),
                    "file_creation_et", 7)
    if "alfred" in selected:
        for vintage in vintages:
            for series in VINTAGE_IDS:
                collect(f"alfred_{series}_{vintage}", args.private_dir / "alfred" / vintage / (series + ".csv"),
                        lambda series=series, vintage=vintage: parse_alfred(
                            fetch(ALFRED, {"id": series, "vintage_date": vintage}), series, vintage, observed),
                        "date")
    args.public_dir.mkdir(parents=True, exist_ok=True)
    status = args.public_dir / "status.json"
    tmp = status.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, status)
    print(json.dumps(report, indent=2))
    return int(any(r["status"] != "success" for r in report["sources"].values()))


if __name__ == "__main__":
    sys.exit(main())
