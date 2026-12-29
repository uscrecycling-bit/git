"""Rebuildable ArcticDB query cache for SQRC recorded market data.

Parquet (and the existing daily CSV shards) in the private repo ``sqrc-data``
stay the single canonical verified copy. This module only builds a local LMDB
library that can be deleted and rebuilt. It never writes ArcticDB files, raw
ticks, or secrets into any git repo.

Observation / research cache only. Does not change SQM weights or trading rules.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Sequence

import pandas as pd

from quant_lab.ocim_v3.archive import list_day_parquet_paths
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0

NY = "America/New_York"
LIBRARY_NAME = "sqrc"
NONE_TICKER = "_none"
OCC = re.compile(r"^([A-Z]+)(\d{6})([CP])(\d{8})$")
DAY_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})")
DEFAULT_MAP_SIZE_LINUX = "8GB"
DEFAULT_MAP_SIZE_WINDOWS = "2GB"
INDEX_NAME = "_sqrc_ts"

# Canonical archive tables written by option-trades-store.yml and related jobs.
# OCIM-01 is Parquet (+ optional part shards). Other listed tables are still
# daily CSV in sqrc-data today; ingest prefers Parquet when those shards exist.
TABLES: dict[str, dict] = {
    "option_trades": {
        "ticker_cols": ("代码",),
        "date_cols": ("日期",),
        "time_cols": ("时间",),
        "key_cols": ("日期", "时间", "合约", "价格", "张数"),
    },
    "option_market": {
        "ticker_cols": ("代码",),
        "date_cols": ("日期",),
        "time_cols": ("时间",),
        "key_cols": ("日期", "时间", "合约", "价格", "张数"),
    },
    "option_tickets": {
        "ticker_cols": ("代码",),
        "date_cols": ("日期",),
        "time_cols": ("时间",),
        "key_cols": ("日期", "时间", "代码", "合约", "合计金额"),
    },
    "darkpool_trades": {
        "ticker_cols": ("代码",),
        "date_cols": ("日期",),
        "time_cols": ("时间",),
        "key_cols": ("日期", "时间", "代码", "价格", "股数"),
    },
    "option_oi": {
        "ticker_cols": ("代码",),
        "date_cols": ("日期",),
        "time_cols": (),
        "key_cols": ("日期", "合约", "大单张数", "前OI", "后OI"),
        "occ_cols": ("合约",),
    },
    "option_oi_history": {
        "folder": "option_oi",
        "history_file": "history.csv",
        "ticker_cols": (),
        "date_cols": ("OI日期",),
        "time_cols": (),
        "key_cols": ("合约", "OI日期", "OI"),
        "occ_cols": ("合约",),
    },
    "option_ocim_trades": {
        "ticker_cols": ("underlying", "root"),
        "date_cols": (),
        "time_cols": (),
        "ts_ns_cols": ("execution_ts",),
        "key_cols": ("event_key", "symbol", "execution_ts", "price", "size"),
        "occ_cols": ("symbol",),
    },
    "option_ocim_quotes": {
        "ticker_cols": (),
        "date_cols": (),
        "time_cols": (),
        "ts_ns_cols": ("quote_ts", "received_at"),
        "key_cols": ("symbol", "quote_ts", "bid", "ask", "received_at"),
        "occ_cols": ("symbol",),
    },
    "option_ocim_match": {
        "ticker_cols": (),
        "date_cols": (),
        "time_cols": (),
        "ts_ns_cols": ("execution_ts",),
        "key_cols": ("event_key", "symbol", "execution_ts"),
        "occ_cols": ("symbol",),
    },
    "option_ocim_combos": {
        "ticker_cols": ("underlying",),
        "date_cols": (),
        "time_cols": (),
        "ts_ns_cols": ("ms",),
        "ts_ns_unit": "ms",
        "key_cols": ("underlying", "ms", "leg_count"),
    },
}

DEFAULT_TABLES = tuple(TABLES)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def default_store_path() -> Path:
    env = os.environ.get("SQRC_ARCTIC_PATH", "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / ".sqrc" / "arcticdb"


def default_map_size() -> str:
    env = os.environ.get("SQRC_ARCTIC_MAP_SIZE", "").strip()
    if env:
        return env
    return DEFAULT_MAP_SIZE_WINDOWS if os.name == "nt" else DEFAULT_MAP_SIZE_LINUX


def _is_inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def ensure_store_path(path: str | Path | None = None, *, allow_in_repo: bool = False) -> Path:
    store = Path(path).expanduser() if path is not None else default_store_path()
    store = store.resolve()
    if not allow_in_repo and _is_inside(store, repo_root()):
        raise ValueError(
            f"ArcticDB store path {store} is inside the git repo; "
            "use a directory outside the repository (default ~/.sqrc/arcticdb)"
        )
    store.mkdir(parents=True, exist_ok=True)
    return store


def lmdb_uri(path: Path, map_size: str | None = None) -> str:
    """Build an LMDB URI that works on Windows (C:/...) and Linux."""
    posix = path.resolve().as_posix()
    size = map_size or default_map_size()
    return f"lmdb:///{posix}?map_size={size}"


def require_arcticdb():
    try:
        import arcticdb as adb
    except ImportError as exc:
        raise RuntimeError("arcticdb is required for the query cache; pip install arcticdb") from exc
    return adb


def parse_day(value: str | date | datetime | pd.Timestamp) -> str:
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    text = str(value).strip()[:10]
    datetime.strptime(text, "%Y-%m-%d")
    return text


def iter_days(start: str, end: str | None = None) -> list[str]:
    first = parse_day(start)
    last = parse_day(end or start)
    if last < first:
        raise ValueError(f"end {last} is before start {first}")
    out = []
    cur = datetime.strptime(first, "%Y-%m-%d").date()
    stop = datetime.strptime(last, "%Y-%m-%d").date()
    while cur <= stop:
        out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


def day_bounds(day: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Inclusive NY session-day bounds, stored/compared as UTC."""
    start_ny = pd.Timestamp(parse_day(day), tz=NY)
    end_ny = start_ny + pd.Timedelta(1, unit="D") - pd.Timedelta(1, unit="ns")
    return start_ny.tz_convert("UTC"), end_ny.tz_convert("UTC")


def table_spec(table: str) -> dict:
    if table not in TABLES:
        raise KeyError(f"unknown table {table!r}; known: {', '.join(TABLES)}")
    return TABLES[table]


def table_folder(archive: Path, table: str) -> Path:
    spec = table_spec(table)
    return Path(archive) / spec.get("folder", table)


def list_day_csv_path(directory: Path, day: str) -> Path | None:
    path = Path(directory) / f"{parse_day(day)}.csv"
    return path if path.is_file() else None


def list_day_source_paths(archive: str | Path, table: str, day: str) -> list[Path]:
    """Parquet single/parts first; otherwise the daily CSV shard."""
    folder = table_folder(Path(archive), table)
    parquet = list_day_parquet_paths(folder, parse_day(day))
    if parquet:
        return parquet
    csv_path = list_day_csv_path(folder, day)
    return [csv_path] if csv_path else []


def _jsonify(value):
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
    return value


def normalize_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object:
            out[col] = out[col].map(_jsonify)
    return out


def read_source_day(archive: str | Path, table: str, day: str) -> pd.DataFrame:
    spec = table_spec(table)
    folder = table_folder(Path(archive), table)
    if spec.get("history_file"):
        path = folder / spec["history_file"]
        if not path.is_file():
            return pd.DataFrame()
        frame = pd.read_csv(path)
        date_col = spec["date_cols"][0]
        if date_col in frame.columns:
            frame = frame[frame[date_col].astype(str).str[:10] == parse_day(day)]
        return normalize_frame(frame.reset_index(drop=True))
    paths = list_day_source_paths(archive, table, day)
    if not paths:
        return pd.DataFrame()
    frames = []
    for path in paths:
        if path.suffix == ".parquet":
            frames.append(pd.read_parquet(path))
        else:
            frames.append(pd.read_csv(path))
    frame = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    return normalize_frame(frame.reset_index(drop=True))


def _occ_ticker(value) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    match = OCC.match(text)
    if match:
        return match.group(1)
    return None


def row_ticker(row: pd.Series, spec: dict) -> str:
    for col in spec.get("ticker_cols") or ():
        if col in row.index and pd.notna(row[col]) and str(row[col]).strip():
            return str(row[col]).strip()
    for col in spec.get("occ_cols") or ():
        if col in row.index:
            got = _occ_ticker(row[col])
            if got:
                return got
    return NONE_TICKER


def _combine_date_time(day_value, time_value) -> pd.Timestamp | None:
    if day_value is None or (isinstance(day_value, float) and pd.isna(day_value)):
        return None
    day = str(day_value).strip()[:10]
    clock = "00:00:00"
    if time_value is not None and not (isinstance(time_value, float) and pd.isna(time_value)):
        text = str(time_value).strip()
        if text:
            clock = text
    stamp = pd.Timestamp(f"{day} {clock}")
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize(NY, ambiguous="NaT", nonexistent="shift_forward")
    return stamp.tz_convert("UTC")


def _ns_timestamp(value, unit: str = "ns") -> pd.Timestamp | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    if unit == "ms" and number < 10**14:
        return pd.Timestamp(number, unit="ms", tz="UTC")
    if number > 10**17:
        return pd.Timestamp(number, unit="ns", tz="UTC")
    if number > 10**14:
        return pd.Timestamp(number, unit="us", tz="UTC")
    if number > 10**11:
        return pd.Timestamp(number, unit="ms", tz="UTC")
    return pd.Timestamp(number, unit="s", tz="UTC")


def frame_timestamps(df: pd.DataFrame, spec: dict, day: str) -> pd.DatetimeIndex:
    stamps: list[pd.Timestamp] = []
    unit = spec.get("ts_ns_unit", "ns")
    for mapping in df.to_dict("records"):
        stamp = None
        for col in spec.get("ts_ns_cols") or ():
            if col in mapping:
                stamp = _ns_timestamp(mapping[col], unit=unit)
                if stamp is not None:
                    break
        if stamp is None:
            date_col = next((c for c in spec.get("date_cols") or () if c in mapping), None)
            time_col = next((c for c in spec.get("time_cols") or () if c in mapping), None)
            if date_col:
                stamp = _combine_date_time(mapping.get(date_col), mapping.get(time_col) if time_col else None)
        if stamp is None or pd.isna(stamp):
            stamp = pd.Timestamp(parse_day(day), tz="UTC")
        stamps.append(stamp)
    index = pd.DatetimeIndex(stamps, name=INDEX_NAME)
    return index


def prepare_symbol_frame(df: pd.DataFrame, spec: dict, day: str) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    out = normalize_frame(df).reset_index(drop=True)
    out.index = frame_timestamps(out, spec, day)
    out = out.sort_index(kind="mergesort")
    return out


def symbol_name(table: str, ticker: str) -> str:
    safe = str(ticker).replace("/", "_").replace("*", "_").replace("&", "_")
    return f"{table}/{safe}"


def split_by_ticker(df: pd.DataFrame, spec: dict) -> dict[str, pd.DataFrame]:
    if df.empty:
        return {}
    tickers = [row_ticker(df.iloc[i], spec) for i in range(len(df))]
    grouped: dict[str, list[int]] = {}
    for i, ticker in enumerate(tickers):
        grouped.setdefault(ticker, []).append(i)
    return {ticker: df.iloc[idx].copy() for ticker, idx in grouped.items()}


@dataclass
class ArcticStore:
    path: Path
    map_size: str
    library_name: str = LIBRARY_NAME

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        self._adb = require_arcticdb()
        self._arctic = self._adb.Arctic(lmdb_uri(self.path, self.map_size))
        options = self._adb.LibraryOptions(dynamic_schema=True)
        self.lib = self._arctic.get_library(
            self.library_name, create_if_missing=True, library_options=options
        )

    def list_table_symbols(self, table: str) -> list[str]:
        prefix = f"{table}/"
        return sorted(s for s in self.lib.list_symbols() if s.startswith(prefix))

    def _replace_day(self, symbol: str, day_df: pd.DataFrame, day: str) -> int:
        start, end = day_bounds(day)
        exists = self.lib.has_symbol(symbol)
        if exists:
            self.lib.delete_data_in_range(
                symbol, date_range=(start, end), prune_previous_versions=True
            )
            exists = self.lib.has_symbol(symbol)
            if exists:
                leftover = self.lib.read(symbol).data
                if leftover is None or len(leftover) == 0:
                    self.lib.delete(symbol)
                    exists = False
        if day_df is None or day_df.empty:
            return 0
        payload = day_df.copy()
        if exists:
            self.lib.update(
                symbol,
                payload,
                date_range=(start, end),
                upsert=True,
                prune_previous_versions=True,
            )
        else:
            self.lib.write(symbol, payload, prune_previous_versions=True)
        return int(len(payload))

    def ingest_day(
        self,
        archive: str | Path,
        table: str,
        day: str,
        *,
        tickers: Sequence[str] | None = None,
    ) -> dict:
        spec = table_spec(table)
        day = parse_day(day)
        source = read_source_day(archive, table, day)
        if tickers:
            wanted = {t.strip() for t in tickers if t and t.strip()}
            if not source.empty:
                mask = [row_ticker(source.iloc[i], spec) in wanted for i in range(len(source))]
                source = source.loc[mask].reset_index(drop=True)
        prepared = prepare_symbol_frame(source, spec, day) if not source.empty else source
        groups = split_by_ticker(prepared, spec) if not prepared.empty else {}
        existing = {
            name.split("/", 1)[1]: name
            for name in self.list_table_symbols(table)
        }
        touched = set(groups) | set(existing)
        if tickers:
            wanted = {t.strip() for t in tickers if t and t.strip()}
            touched = {t for t in touched if t in wanted}
        written = 0
        for ticker in sorted(touched):
            symbol = symbol_name(table, ticker)
            day_df = groups.get(ticker, pd.DataFrame())
            if not day_df.empty:
                day_df = prepare_symbol_frame(day_df.reset_index(drop=True), spec, day)
            written += self._replace_day(symbol, day_df, day)
        return {
            "table": table,
            "day": day,
            "source_rows": int(len(source)),
            "written_rows": written,
            "tickers": sorted(groups),
            "source_paths": [str(p) for p in list_day_source_paths(archive, table, day)]
            if not spec.get("history_file")
            else [str(table_folder(Path(archive), table) / spec["history_file"])],
        }

    def ingest_range(
        self,
        archive: str | Path,
        start: str,
        end: str | None = None,
        *,
        tables: Sequence[str] | None = None,
        tickers: Sequence[str] | None = None,
    ) -> list[dict]:
        reports = []
        for day in iter_days(start, end):
            for table in tables or DEFAULT_TABLES:
                reports.append(self.ingest_day(archive, table, day, tickers=tickers))
        return reports

    def read(
        self,
        table: str,
        *,
        start: str | None = None,
        end: str | None = None,
        columns: Sequence[str] | None = None,
        ticker: str | Sequence[str] | None = None,
    ) -> pd.DataFrame:
        table_spec(table)
        date_range = None
        if start or end:
            first = parse_day(start or end)
            last = parse_day(end or start)
            date_range = (day_bounds(first)[0], day_bounds(last)[1])
        if ticker is None:
            symbols = self.list_table_symbols(table)
        elif isinstance(ticker, str):
            symbols = [symbol_name(table, ticker)]
        else:
            symbols = [symbol_name(table, t) for t in ticker]
        frames = []
        wanted_cols = list(columns) if columns else None
        for symbol in symbols:
            if not self.lib.has_symbol(symbol):
                continue
            kwargs = {}
            if date_range is not None:
                kwargs["date_range"] = date_range
            if wanted_cols is not None:
                kwargs["columns"] = wanted_cols
            item = self.lib.read(symbol, **kwargs)
            data = item.data
            if data is None or len(data) == 0:
                continue
            frames.append(data)
        if not frames:
            cols = wanted_cols or []
            return pd.DataFrame(columns=cols)
        out = pd.concat(frames, axis=0)
        out = out.sort_index(kind="mergesort")
        return out.reset_index(drop=True)


def open_store(
    path: str | Path | None = None,
    *,
    map_size: str | None = None,
    allow_in_repo: bool = False,
) -> ArcticStore:
    store_path = ensure_store_path(path, allow_in_repo=allow_in_repo)
    return ArcticStore(store_path, map_size or default_map_size())


def _canonical_cell(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
    if isinstance(value, float):
        return repr(float(value))
    return str(value)


def column_checksum(df: pd.DataFrame, columns: Sequence[str]) -> str:
    digest = hashlib.sha256()
    present = [c for c in columns if c in df.columns]
    if df.empty or not present:
        digest.update(f"rows={len(df)};cols={','.join(present)}".encode("utf-8"))
        return digest.hexdigest()
    work = df.loc[:, present].copy()
    for col in present:
        work[col] = work[col].map(_canonical_cell)
    work = work.sort_values(present, kind="mergesort").reset_index(drop=True)
    digest.update(f"rows={len(work)};cols={','.join(present)}\n".encode("utf-8"))
    for row in work.itertuples(index=False, name=None):
        digest.update(("\t".join(row) + "\n").encode("utf-8"))
    return digest.hexdigest()


def parity_day(
    store: ArcticStore,
    archive: str | Path,
    table: str,
    day: str,
) -> dict:
    spec = table_spec(table)
    source = read_source_day(archive, table, day)
    cached = store.read(table, start=day, end=day)
    key_cols = [c for c in spec["key_cols"] if c in source.columns or c in cached.columns]
    source_keys = [c for c in key_cols if c in source.columns]
    cached_keys = [c for c in key_cols if c in cached.columns]
    report = {
        "table": table,
        "day": parse_day(day),
        "source_rows": int(len(source)),
        "arctic_rows": int(len(cached)),
        "source_checksum": column_checksum(source, source_keys),
        "arctic_checksum": column_checksum(cached, cached_keys),
        "key_cols": key_cols,
        "source_paths": [str(p) for p in list_day_source_paths(archive, table, day)]
        if not spec.get("history_file")
        else [str(table_folder(Path(archive), table) / spec["history_file"])],
    }
    report["ok"] = (
        report["source_rows"] == report["arctic_rows"]
        and report["source_checksum"] == report["arctic_checksum"]
        and source_keys == cached_keys
    )
    return report


def parity_tables(
    store: ArcticStore,
    archive: str | Path,
    day: str,
    tables: Sequence[str] | None = None,
) -> list[dict]:
    reports = []
    for table in tables or DEFAULT_TABLES:
        spec = table_spec(table)
        has_source = bool(list_day_source_paths(archive, table, day)) or (
            spec.get("history_file")
            and (table_folder(Path(archive), table) / spec["history_file"]).is_file()
        )
        if not has_source and not store.list_table_symbols(table):
            continue
        reports.append(parity_day(store, archive, table, day))
    return reports
