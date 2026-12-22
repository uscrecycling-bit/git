"""Connect missing official free sources: SEC fails-to-deliver and TSA checkpoint volumes.

Research only. Writes compact derived CSVs under data/macro/free_sources/.
Does not commit raw ZIP/HTML archives, does not change model weights, and does
not treat publication-lag estimates as exact timestamps.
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
import zipfile
from datetime import date, datetime, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEC_FTD_PAGE = "https://www.sec.gov/data-research/sec-markets-data/fails-deliver-data"
TSA_CURRENT = "https://www.tsa.gov/travel/passenger-volumes"
TSA_YEAR = "https://www.tsa.gov/travel/passenger-volumes/{year}"
FTD_NAME = re.compile(r"cnsfails(\d{4})(\d{2})([ab])\.zip$", re.I)
FOCUS_FILE = ROOT / "focus.txt"
DEFAULT_START = "2016-01"


def sec_user_agent() -> str:
    return os.environ.get("SEC_USER_AGENT") or "quant-research uscrecycling-bit/git"


def fetch_bytes(url: str, ua: str, timeout: int = 45, retries: int = 4) -> bytes:
    last_error = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": ua, "Accept": "*/*", "Accept-Encoding": "identity"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as response:
                data = response.read(40_000_001)
                if len(data) > 40_000_000:
                    raise ValueError("response too large")
                return data
        except urllib.error.HTTPError as exc:
            last_error = RuntimeError(f"HTTP {exc.code}")
            if exc.code not in (403, 429, 500, 502, 503, 504) or attempt == retries - 1:
                raise last_error from None
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = RuntimeError("network unavailable")
            if attempt == retries - 1:
                raise last_error from None
        time.sleep(2 ** attempt)
    raise last_error or RuntimeError("request failed")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("empty dataset")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def focus_tickers(path: Path = FOCUS_FILE) -> list[str]:
    names = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            names.append(line.split()[0].upper())
    for extra in ("SPY", "QQQ"):
        if extra not in names:
            names.append(extra)
    return names


def ftd_usable_from(year: int, month: int, half: str) -> str:
    """SEC stated windows, not guaranteed timestamps.

    First half is posted at month-end; second half around the 15th of the next
    month. Usable from the next calendar day after that window.
    """
    if half == "a":
        nxt = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
        return nxt.isoformat()
    if month == 12:
        return date(year + 1, 1, 16).isoformat()
    return date(year, month + 1, 16).isoformat()


def parse_ftd_index(html: str, start: str = DEFAULT_START) -> list[dict]:
    start_key = start.replace("-", "")[:6]
    found = {}
    for href in re.findall(r'href=["\']([^"\']+)["\']', html, flags=re.I):
        name = href.rsplit("/", 1)[-1]
        m = FTD_NAME.search(name)
        if not m:
            continue
        year, month, half = int(m.group(1)), int(m.group(2)), m.group(3).lower()
        key = f"{year:04d}{month:02d}"
        if key < start_key:
            continue
        url = urllib.parse.urljoin(SEC_FTD_PAGE, href)
        found[name.lower()] = {
            "source_file": name,
            "url": url,
            "year": year,
            "month": month,
            "half": half,
            "usable_from_date": ftd_usable_from(year, month, half),
        }
    rows = sorted(found.values(), key=lambda r: (r["year"], r["month"], r["half"]))
    if not rows:
        raise ValueError("SEC FTD index contained no semi-monthly zip links")
    return rows


def _price(value: str):
    text = (value or "").strip()
    if text in ("", ".", "NA", "N/A"):
        return ""
    n = float(text)
    if n <= 0:
        return ""
    return n


def parse_ftd_zip(data: bytes, meta: dict, focus: list[str], observed_at: str):
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = [n for n in archive.namelist() if not n.endswith("/")]
        txts = [n for n in names if n.lower().endswith(".txt")]
        chosen = txts[0] if txts else (names[0] if len(names) == 1 else "")
        if not chosen:
            raise ValueError("FTD zip has no data file")
        text = archive.read(chosen).decode("utf-8", "replace")
    focus_set = set(focus)
    wanted = {}
    market = {}
    header_seen = False
    for line in text.splitlines():
        if not line.strip():
            continue
        if line.upper().startswith("SETTLEMENT DATE"):
            header_seen = True
            continue
        if line.lower().startswith("trailer"):
            continue
        parts = line.split("|")
        if len(parts) < 6:
            continue
        raw_date, cusip, symbol, qty_s, _desc, price_s = parts[:6]
        if not raw_date.isdigit() or len(raw_date) != 8:
            continue
        settlement = datetime.strptime(raw_date, "%Y%m%d").date().isoformat()
        qty = float(qty_s.replace(",", ""))
        price = _price(price_s)
        notional = round(qty * price, 2) if price != "" else ""
        bucket = market.setdefault(settlement, {
            "settlement_date": settlement,
            "n_rows": 0,
            "n_symbols": set(),
            "total_fails_qty": 0.0,
            "total_fails_notional": 0.0,
            "spy_fails_qty": 0.0,
            "qqq_fails_qty": 0.0,
            "source_file": meta["source_file"],
            "usable_from_date": meta["usable_from_date"],
            "observed_at": observed_at,
            "source": "SEC FTD",
        })
        bucket["n_rows"] += 1
        bucket["n_symbols"].add(symbol)
        bucket["total_fails_qty"] += qty
        if notional != "":
            bucket["total_fails_notional"] += notional
        if symbol == "SPY":
            bucket["spy_fails_qty"] += qty
        elif symbol == "QQQ":
            bucket["qqq_fails_qty"] += qty
        if symbol in focus_set:
            key = (settlement, symbol)
            prev = wanted.get(key)
            if prev:
                qty = prev["fails_qty"] + qty
                if prev["fails_notional"] != "" and notional != "":
                    notional = prev["fails_notional"] + notional
                elif prev["fails_notional"] != "":
                    notional = prev["fails_notional"]
            wanted[key] = {
                "settlement_date": settlement,
                "symbol": symbol,
                "cusip": cusip,
                "fails_qty": qty,
                "price": price,
                "fails_notional": notional,
                "source_file": meta["source_file"],
                "usable_from_date": meta["usable_from_date"],
                "observed_at": observed_at,
                "source": "SEC FTD",
            }
    if not header_seen or not market:
        raise ValueError("FTD file missing header or rows")
    market_rows = []
    for settlement in sorted(market):
        row = market[settlement]
        market_rows.append({
            "settlement_date": row["settlement_date"],
            "n_rows": row["n_rows"],
            "n_symbols": len(row["n_symbols"]),
            "total_fails_qty": round(row["total_fails_qty"], 2),
            "total_fails_notional": round(row["total_fails_notional"], 2),
            "spy_fails_qty": round(row["spy_fails_qty"], 2),
            "qqq_fails_qty": round(row["qqq_fails_qty"], 2),
            "source_file": row["source_file"],
            "usable_from_date": row["usable_from_date"],
            "observed_at": row["observed_at"],
            "source": row["source"],
        })
    focus_rows = [wanted[k] for k in sorted(wanted)]
    return focus_rows, market_rows


class _TSATableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_td = False
        self.cells = []
        self.row = []
        self.rows = []

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        elif tag == "td":
            self.in_td = True
            self.cells = []

    def handle_endtag(self, tag):
        if tag == "td" and self.in_td:
            self.in_td = False
            self.row.append("".join(self.cells).strip())
        elif tag == "tr" and self.row:
            self.rows.append(self.row)
            self.row = []

    def handle_data(self, data):
        if self.in_td:
            self.cells.append(data)


def parse_tsa_html(html: str, observed_at: str) -> list[dict]:
    parser = _TSATableParser()
    parser.feed(html)
    rows = []
    seen = set()
    for cells in parser.rows:
        if len(cells) < 2:
            continue
        raw_date, raw_n = cells[0], cells[1]
        try:
            d = datetime.strptime(raw_date, "%m/%d/%Y").date()
        except ValueError:
            continue
        passengers = int(raw_n.replace(",", "").replace(" ", ""))
        if passengers < 0:
            raise ValueError("negative TSA passengers")
        key = d.isoformat()
        if key in seen:
            raise ValueError("duplicate TSA date")
        seen.add(key)
        rows.append({
            "date": key,
            "passengers": passengers,
            "usable_from_date": (d + timedelta(days=1)).isoformat(),
            "source": "TSA",
            "observed_at": observed_at,
        })
    if len(rows) < 30:
        raise ValueError("TSA table too short")
    return sorted(rows, key=lambda r: r["date"])


def merge_rows(old: list[dict], new: list[dict], key_fields: tuple[str, ...], replace_field: str | None = None):
    keep = old
    if replace_field:
        drop = {r[replace_field] for r in new}
        keep = [r for r in old if r.get(replace_field) not in drop]
    merged = {tuple(r[k] for k in key_fields): r for r in keep}
    for row in new:
        merged[tuple(row[k] for k in key_fields)] = row
    return [merged[k] for k in sorted(merged)]


def collect_ftd(public_dir: Path, start: str, observed_at: str, sleep_s: float = 0.25):
    ua = sec_user_agent()
    index = parse_ftd_index(fetch_bytes(SEC_FTD_PAGE, ua).decode("utf-8", "replace"), start)
    focus_path = public_dir / "sec_ftd_focus.csv"
    market_path = public_dir / "sec_ftd_market.csv"
    old_focus, old_market = read_csv(focus_path), read_csv(market_path)
    have = {r.get("source_file") for r in old_market}
    latest = {index[-1]["source_file"], index[-2]["source_file"]} if len(index) >= 2 else {index[-1]["source_file"]}
    todo = [m for m in index if m["source_file"] not in have or m["source_file"] in latest]
    focus = focus_tickers()
    new_focus, new_market = [], []
    for i, meta in enumerate(todo):
        if i:
            time.sleep(sleep_s)
        data = fetch_bytes(meta["url"], ua)
        try:
            part_focus, part_market = parse_ftd_zip(data, meta, focus, observed_at)
        except Exception as exc:
            raise ValueError(f"{meta['source_file']}: {exc}") from exc
        new_focus.extend(part_focus)
        new_market.extend(part_market)
    if not new_market and not old_market:
        raise ValueError("no FTD rows collected")
    focus_rows = merge_rows(old_focus, new_focus, ("settlement_date", "symbol"), "source_file") if new_focus else old_focus
    market_rows = merge_rows(old_market, new_market, ("settlement_date",), "source_file") if new_market else old_market
    if not focus_rows or not market_rows:
        raise ValueError("FTD compact tables empty")
    write_csv(focus_path, focus_rows)
    write_csv(market_path, market_rows)
    return {
        "status": "success",
        "files_indexed": len(index),
        "files_downloaded": len(todo),
        "focus_rows": len(focus_rows),
        "market_rows": len(market_rows),
        "first": market_rows[0]["settlement_date"],
        "last": market_rows[-1]["settlement_date"],
        "latest_source_file": index[-1]["source_file"],
    }


def collect_tsa(public_dir: Path, observed_at: str, today: date):
    ua = "Mozilla/5.0 (research; quant_lab)"
    pages = [TSA_CURRENT]
    for year in range(2019, today.year):
        pages.append(TSA_YEAR.format(year=year))
    rows = []
    for i, url in enumerate(pages):
        if i:
            time.sleep(0.2)
        html = fetch_bytes(url, ua).decode("utf-8", "replace")
        rows.extend(parse_tsa_html(html, observed_at))
    merged = merge_rows([], rows, ("date",))
    latest = date.fromisoformat(merged[-1]["date"])
    if latest > today or (today - latest).days > 10:
        raise ValueError("TSA latest date invalid/stale")
    path = public_dir / "tsa_checkpoint.csv"
    write_csv(path, merged)
    return {
        "status": "success",
        "rows": len(merged),
        "first": merged[0]["date"],
        "last": merged[-1]["date"],
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--public-dir", type=Path, default=ROOT / "data" / "macro" / "free_sources")
    p.add_argument("--source", action="append", choices=["ftd", "tsa"])
    p.add_argument("--ftd-start", default=DEFAULT_START)
    args = p.parse_args(argv)
    now = datetime.now(timezone.utc)
    observed = now.isoformat()
    selected = args.source or ["ftd", "tsa"]
    report = {"observed_at": observed, "research_only": True, "sources": {}}
    args.public_dir.mkdir(parents=True, exist_ok=True)

    jobs = {
        "ftd": lambda: collect_ftd(args.public_dir, args.ftd_start, observed),
        "tsa": lambda: collect_tsa(args.public_dir, observed, now.date()),
    }
    paths = {
        "ftd": args.public_dir / "sec_ftd_market.csv",
        "tsa": args.public_dir / "tsa_checkpoint.csv",
    }
    for name in selected:
        try:
            report["sources"][name] = jobs[name]()
        except Exception as exc:  # noqa: BLE001
            report["sources"][name] = {
                "status": "failed",
                "error_type": type(exc).__name__,
                "previous_preserved": paths[name].exists(),
            }
    status = args.public_dir / "missing_status.json"
    tmp = status.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, status)
    print(json.dumps(report, indent=2))
    return int(any(r.get("status") != "success" for r in report["sources"].values()))


if __name__ == "__main__":
    sys.exit(main())
