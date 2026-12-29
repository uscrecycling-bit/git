"""Pandera data-quality gate for SQRC recorded archives.

Observation only. PRODUCTION_WEIGHT stays 0.0. Does not change trading rules.

Hard failures (schema / type / causality) are always reported. Whether they
block the canonical sqrc-data archive is controlled by SQRC_DQ_MODE:
`warn` (default) reports only; `enforce` quarantines the matching table.
Soft session checks only warn. Validation streams chunks and never
materializes a full trading day.
"""
from __future__ import annotations

import gzip
import io
import json
import os
import re
import subprocess
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

import pandas as pd

from quant_lab.ocim_v3.constants import DIRECTION_LABELS, DIRECTION_SOURCES, PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0

try:
    import pandera.pandas as pa
    from pandera.errors import SchemaError, SchemaErrors
    from pandera.pandas import Check, Column, DataFrameSchema
except ImportError as exc:  # pragma: no cover - exercised when dependency missing
    raise ImportError("quant_lab.data_quality requires pandera") from exc

OCC = re.compile(r"^([A-Z]+)(\d{6})([CP])(\d{8})$")
DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
CHUNK_ROWS = 20_000
SAMPLE_LIMIT = 5
NEAR_ZERO_ROWS = 10
WATCHLIST = (
    "QQQ", "SPY", "IWM", "TSLA", "SPCX", "SPX", "MU", "GOOGL", "NVDA", "AVGO", "VST", "SMH",
)
IV_MIN, IV_MAX = 0.0, 5.0
DELTA_MIN, DELTA_MAX = -1.05, 1.05
DQ_MODES = ("warn", "enforce")
DEFAULT_DQ_MODE = "warn"


def resolve_dq_mode(raw: str | None = None) -> str:
    """warn = report only; enforce = block/quarantine. Unknown values stay warn."""
    text = str(raw if raw is not None else os.environ.get("SQRC_DQ_MODE", DEFAULT_DQ_MODE) or DEFAULT_DQ_MODE)
    mode = text.strip().lower()
    return mode if mode in DQ_MODES else DEFAULT_DQ_MODE

# Recorder / archive equivalents. '?' and unk stay allowed so missing quotes
# are counted in the soft '?' share rather than treated as schema corruption.
OCIM_SIDES = frozenset({
    *DIRECTION_LABELS,
    "bull", "bear", "mid", "unk", "pin", "combo",
    "BUY", "SELL", "?",
    "看多", "看空", "中间", "不明",
})
OCIM_DIR_SOURCES = frozenset({
    *DIRECTION_SOURCES,
    "NBBO", "HIST_NBBO", "TICK", "CLOSE_REF",
    "",
})
DARK_SIDES = frozenset({
    "BUY", "SELL", "?",
    "buy", "sell", "unk", "mid",
    "bull", "bear",
    "偏买", "偏卖", "不明",
})
DARK_DIR_SOURCES = frozenset({"NBBO", "HIST_NBBO", "TICK", "CLOSE_REF", ""})
TICKET_SIDES = frozenset({"看多", "看空", "中间", "不明", "bull", "bear", "mid", "unk", ""})
OPTION_TRADE_SIDES = frozenset({"看多", "看空", "中间", "不明", ""})

TABLE_ALIASES = {
    "ocim": "option_ocim_trades",
    "ocim01": "option_ocim_trades",
    "ocim-01": "option_ocim_trades",
    "option_ocim_trades": "option_ocim_trades",
    "option_tickets": "option_tickets",
    "tickets": "option_tickets",
    "darkpool_trades": "darkpool_trades",
    "darkpool": "darkpool_trades",
    "dark": "darkpool_trades",
    "open_interest": "open_interest",
    "option_oi": "open_interest",
    "oi": "open_interest",
    "option_trades": "option_trades",
    "option_market": "option_market",
}

ARCHIVE_FOLDERS = {
    "option_ocim_trades": (
        "option_ocim_trades",
        "option_ocim_quotes",
        "option_ocim_match",
        "option_ocim_combos",
        "option_ocim_quality",
    ),
    "option_tickets": ("option_tickets",),
    "darkpool_trades": ("darkpool_trades",),
    "open_interest": ("option_oi",),
    "option_trades": ("option_trades",),
    "option_market": ("option_market",),
}

ALL_TABLES = (
    "option_ocim_trades",
    "option_tickets",
    "darkpool_trades",
    "open_interest",
    "option_trades",
)


def canonical_table(name: str) -> str:
    key = str(name or "").strip()
    if key not in TABLE_ALIASES:
        raise ValueError(f"unknown table: {name}")
    return TABLE_ALIASES[key]


def _finite(value) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if out != out or out in (float("inf"), float("-inf")):
        return None
    return out


def _present(value) -> bool:
    if value is None:
        return False
    if isinstance(value, float) and value != value:
        return False
    if isinstance(value, str) and value.strip() == "":
        return False
    return True


def _occ_ok(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).map(lambda s: bool(OCC.match(s)))


def _isin_or_null(allowed: frozenset[str]):
    def _check(series: pd.Series) -> pd.Series:
        text = series.map(lambda v: None if not _present(v) else str(v).strip())
        return text.isna() | text.isin(allowed)

    return _check


def _positive_or_null(series: pd.Series) -> pd.Series:
    nums = pd.to_numeric(series, errors="coerce")
    return series.isna() | (series.astype(str).str.strip() == "") | (nums > 0)


def _non_negative_or_null(series: pd.Series) -> pd.Series:
    nums = pd.to_numeric(series, errors="coerce")
    return series.isna() | (series.astype(str).str.strip() == "") | (nums >= 0)


def _range_or_null(lo: float, hi: float):
    def _check(series: pd.Series) -> pd.Series:
        nums = pd.to_numeric(series, errors="coerce")
        empty = series.isna() | (series.astype(str).str.strip() == "")
        return empty | ((nums >= lo) & (nums <= hi))

    return _check


def ocim_schema() -> DataFrameSchema:
    return DataFrameSchema(
        {
            "symbol": Column(str, Check(_occ_ok, element_wise=False, name="valid_occ_symbol"), nullable=False, coerce=True),
            "price": Column(float, Check.gt(0), nullable=False, coerce=True),
            "size": Column(float, Check.gt(0), nullable=False, coerce=True),
            "execution_ts": Column(float, Check.gt(0), nullable=False, coerce=True),
            "exchange": Column(None, nullable=True, required=True),
            "condition": Column(None, nullable=True, required=True),
            "quote_ts": Column(float, nullable=True, required=False, coerce=True),
            "bid": Column(float, nullable=True, required=False, coerce=True),
            "ask": Column(float, nullable=True, required=False, coerce=True),
            "quote_age_ms": Column(float, nullable=True, required=False, coerce=True),
            "underlying_price": Column(float, Check(_positive_or_null, element_wise=False, name="underlying_price_gt_0"), nullable=True, required=False, coerce=True),
            "iv": Column(float, Check(_range_or_null(IV_MIN, IV_MAX), element_wise=False, name="iv_sane"), nullable=True, required=False, coerce=True),
            "delta": Column(float, Check(_range_or_null(DELTA_MIN, DELTA_MAX), element_wise=False, name="delta_sane"), nullable=True, required=False, coerce=True),
            "side": Column(None, Check(_isin_or_null(OCIM_SIDES), element_wise=False, name="side_allowed"), nullable=True, required=False),
            "dir_source": Column(None, Check(_isin_or_null(OCIM_DIR_SOURCES), element_wise=False, name="dir_source_allowed"), nullable=True, required=False),
            "direction_source": Column(None, Check(_isin_or_null(OCIM_DIR_SOURCES), element_wise=False, name="direction_source_allowed"), nullable=True, required=False),
        },
        strict=False,
        coerce=False,
        name="option_ocim_trades",
    )


def option_trades_schema() -> DataFrameSchema:
    return DataFrameSchema(
        {
            "合约": Column(str, Check(_occ_ok, element_wise=False, name="valid_occ_symbol"), nullable=False, coerce=True),
            "价格": Column(float, Check.gt(0), nullable=False, coerce=True),
            "张数": Column(float, Check.gt(0), nullable=False, coerce=True),
            "代码": Column(str, nullable=False, coerce=True),
            "条件码": Column(None, nullable=True, required=True),
            "买价": Column(float, nullable=True, required=False, coerce=True),
            "卖价": Column(float, nullable=True, required=False, coerce=True),
            "推断方向": Column(None, Check(_isin_or_null(OPTION_TRADE_SIDES), element_wise=False, name="side_allowed"), nullable=True, required=False),
        },
        strict=False,
        name="option_trades",
    )


def tickets_schema() -> DataFrameSchema:
    return DataFrameSchema(
        {
            "日期": Column(str, nullable=False, coerce=True),
            "时间": Column(str, nullable=False, coerce=True),
            "代码": Column(str, nullable=False, coerce=True),
            "单子": Column(str, nullable=False, coerce=True),
            "合计金额": Column(float, Check.gt(0), nullable=False, coerce=True),
            "腿数": Column(float, Check.ge(1), nullable=False, coerce=True),
            "合约": Column(str, nullable=False, coerce=True),
            "现价": Column(float, Check(_positive_or_null, element_wise=False, name="spot_gt_0"), nullable=True, required=False, coerce=True),
        },
        strict=False,
        name="option_tickets",
    )


def darkpool_schema() -> DataFrameSchema:
    return DataFrameSchema(
        {
            "price": Column(float, Check.gt(0), nullable=False, coerce=True),
            "size": Column(float, Check.gt(0), nullable=False, coerce=True),
            "side": Column(None, Check(_isin_or_null(DARK_SIDES), element_wise=False, name="side_allowed"), nullable=True, required=False),
            "dir_source": Column(None, Check(_isin_or_null(DARK_DIR_SOURCES), element_wise=False, name="dir_source_allowed"), nullable=True, required=False),
            "bid": Column(float, nullable=True, required=False, coerce=True),
            "ask": Column(float, nullable=True, required=False, coerce=True),
        },
        strict=False,
        name="darkpool_trades",
    )


def oi_history_schema() -> DataFrameSchema:
    return DataFrameSchema(
        {
            "合约": Column(str, Check(_occ_ok, element_wise=False, name="valid_occ_symbol"), nullable=False, coerce=True),
            "OI日期": Column(str, nullable=False, coerce=True),
            "OI": Column(float, Check.ge(0), nullable=False, coerce=True),
        },
        strict=False,
        name="open_interest_history",
    )


def oi_day_schema() -> DataFrameSchema:
    return DataFrameSchema(
        {
            "合约": Column(str, Check(_occ_ok, element_wise=False, name="valid_occ_symbol"), nullable=False, coerce=True),
            "代码": Column(str, nullable=False, coerce=True),
            "大单张数": Column(float, Check.gt(0), nullable=False, coerce=True),
            "前OI": Column(float, Check(_non_negative_or_null, element_wise=False, name="oi_ge_0"), nullable=True, required=False, coerce=True),
            "后OI": Column(float, Check(_non_negative_or_null, element_wise=False, name="oi_ge_0"), nullable=True, required=False, coerce=True),
        },
        strict=False,
        name="open_interest_day",
    )


SCHEMAS = {
    "option_ocim_trades": ocim_schema,
    "option_trades": option_trades_schema,
    "option_market": option_trades_schema,
    "option_tickets": tickets_schema,
    "darkpool_trades": darkpool_schema,
    "open_interest_history": oi_history_schema,
    "open_interest_day": oi_day_schema,
}


def _open_text(path: Path):
    name = path.name.lower()
    if name.endswith(".jsonl.zst") or name.endswith(".zst"):
        try:
            import zstandard
        except ImportError as exc:
            raise RuntimeError(f"{path} needs the zstandard package") from exc
        raw = path.open("rb")
        reader = zstandard.ZstdDecompressor().stream_reader(raw)
        return io.TextIOWrapper(reader, encoding="utf-8"), (raw, reader)
    if name.endswith(".gz"):
        fh = gzip.open(path, "rt", encoding="utf-8")
        return fh, (fh,)
    fh = path.open("rt", encoding="utf-8")
    return fh, (fh,)


def _close_handles(handles) -> None:
    for handle in handles:
        try:
            handle.close()
        except Exception:
            pass


def iter_jsonl_rows(path: Path) -> Iterator[dict]:
    text, handles = _open_text(path)
    try:
        for line in text:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                yield {"__parse_error__": True, "__raw__": line[:200]}
                continue
            if isinstance(row, dict):
                yield row
            else:
                yield {"__parse_error__": True}
    finally:
        _close_handles(handles)
        try:
            text.close()
        except Exception:
            pass


def iter_parquet_frames(path: Path, chunk_rows: int) -> Iterator[pd.DataFrame]:
    import pyarrow.parquet as pq

    reader = pq.ParquetFile(path)
    for batch in reader.iter_batches(batch_size=max(1, int(chunk_rows))):
        frame = batch.to_pandas()
        yield frame
        del frame


def iter_csv_frames(path: Path, chunk_rows: int) -> Iterator[pd.DataFrame]:
    for frame in pd.read_csv(path, chunksize=max(1, int(chunk_rows))):
        yield frame


def discover_table_paths(root: Path, day: str, table: str) -> list[Path]:
    """Find archive and live files for one table/day. Prefer canonical archive names."""
    root = Path(root)
    day = str(day)[:10]
    table = canonical_table(table)
    found: list[Path] = []

    def add_glob(folder: Path, patterns: tuple[str, ...]) -> None:
        if not folder.is_dir():
            return
        for pattern in patterns:
            found.extend(sorted(folder.glob(pattern)))

    if table == "option_ocim_trades":
        add_glob(root / "option_ocim_trades", (f"{day}.parquet", f"{day}.part*.parquet", f"{day}.jsonl.gz", f"{day}.part*.jsonl.gz", f"{day}.jsonl", f"{day}.jsonl.zst"))
        add_glob(root / "ocim01", (f"{day}.jsonl", f"{day}.jsonl.zst", f"{day}.jsonl.gz", f"{day}.parquet"))
        add_glob(root / "data" / "live_window" / "ocim01", (f"{day}.jsonl", f"{day}.jsonl.zst", f"{day}.jsonl.gz", f"{day}.parquet"))
        live = root / "data" / "live_window" / "ocim01" / f"{day}.jsonl"
        if live.is_file():
            found.append(live)
    elif table == "darkpool_trades":
        add_glob(root / "darkpool_trades", (f"{day}.csv", f"{day}.parquet", f"{day}.jsonl", f"{day}.jsonl.zst"))
        add_glob(root / "dark", (f"{day}.jsonl", f"{day}.jsonl.zst", f"{day}.csv"))
        add_glob(root / "data" / "live_window" / "dark", (f"{day}.jsonl", f"{day}.jsonl.zst"))
    elif table == "option_tickets":
        add_glob(root / "option_tickets", (f"{day}.csv", f"{day}.parquet", f"{day}.jsonl", f"{day}.jsonl.zst"))
    elif table == "option_trades":
        add_glob(root / "option_trades", (f"{day}.csv", f"{day}.parquet", f"{day}.jsonl", f"{day}.jsonl.zst"))
    elif table == "option_market":
        add_glob(root / "option_market", (f"{day}.csv", f"{day}.parquet"))
    elif table == "open_interest":
        hist = root / "option_oi" / "history.csv"
        if hist.is_file():
            found.append(hist)
        add_glob(root / "option_oi", (f"{day}.csv", f"{day}.parquet", "history.parquet"))
        add_glob(root / "open_interest", (f"{day}.csv", f"{day}.parquet", f"{day}.jsonl", "history.csv"))
    # Preserve order, drop duplicates.
    uniq: list[Path] = []
    seen = set()
    for path in found:
        key = path.resolve() if path.exists() else path
        if key in seen:
            continue
        seen.add(key)
        uniq.append(path)
    parquet = [p for p in uniq if p.suffix == ".parquet" or ".part" in p.name and p.name.endswith(".parquet")]
    if parquet and table == "option_ocim_trades":
        return parquet
    return uniq


def _normalize_dark(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    rename = {
        "价格": "price",
        "股数": "size",
        "买价": "bid",
        "卖价": "ask",
        "推断方向": "side",
        "方向来源": "dir_source",
        "代码": "ticker",
        "Delayed": "delayed",
        "延迟": "delayed",
    }
    out = out.rename(columns={k: v for k, v in rename.items() if k in out.columns and v not in out.columns})
    if "side" not in out.columns and "badge" in out.columns:
        out["side"] = out["badge"]
    if "size" not in out.columns and "qty" in out.columns:
        out["size"] = out["qty"]
    return out


def _normalize_ocim(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if "side" not in out.columns:
        for alt in ("direction_label", "ocim_direction", "推断方向"):
            if alt in out.columns:
                out["side"] = out[alt]
                break
    if "dir_source" not in out.columns and "direction_source" in out.columns:
        out["dir_source"] = out["direction_source"]
    return out


def _quote_attached_ocim(frame: pd.DataFrame) -> pd.Series:
    quote_ts = pd.to_numeric(frame["quote_ts"], errors="coerce") if "quote_ts" in frame.columns else pd.Series(pd.NA, index=frame.index)
    bid = pd.to_numeric(frame["bid"], errors="coerce") if "bid" in frame.columns else pd.Series(pd.NA, index=frame.index)
    ask = pd.to_numeric(frame["ask"], errors="coerce") if "ask" in frame.columns else pd.Series(pd.NA, index=frame.index)
    quality = frame["quote_quality"].astype(str) if "quote_quality" in frame.columns else pd.Series("", index=frame.index)
    return quote_ts.notna() | ((bid.notna() & ask.notna()) & quality.eq("CAUSAL_OK"))


def extra_hard_masks(table: str, frame: pd.DataFrame) -> dict[str, pd.Series]:
    """Row-level hard rules that need more than one column."""
    masks: dict[str, pd.Series] = {}
    if table == "option_ocim_trades":
        attached = _quote_attached_ocim(frame)
        exec_ts = pd.to_numeric(frame.get("execution_ts"), errors="coerce")
        quote_ts = pd.to_numeric(frame["quote_ts"], errors="coerce") if "quote_ts" in frame.columns else pd.Series(pd.NA, index=frame.index)
        bid = pd.to_numeric(frame["bid"], errors="coerce") if "bid" in frame.columns else pd.Series(pd.NA, index=frame.index)
        ask = pd.to_numeric(frame["ask"], errors="coerce") if "ask" in frame.columns else pd.Series(pd.NA, index=frame.index)
        age = pd.to_numeric(frame["quote_age_ms"], errors="coerce") if "quote_age_ms" in frame.columns else pd.Series(pd.NA, index=frame.index)
        masks["causal_quote_ts"] = attached & quote_ts.notna() & exec_ts.notna() & (quote_ts > exec_ts)
        masks["bid_le_ask"] = bid.notna() & ask.notna() & (bid > ask)
        masks["quote_age_ms_ge_0"] = attached & age.notna() & (age < 0)
        if "exchange" in frame.columns:
            # Column must exist (schema). Empty exchange is a known Alpaca gap → counted later as soft.
            pass
        if "__parse_error__" in frame.columns:
            masks["json_parse"] = frame["__parse_error__"].fillna(False).astype(bool)
    elif table in {"option_trades", "option_market"}:
        bid = pd.to_numeric(frame["买价"], errors="coerce") if "买价" in frame.columns else pd.Series(pd.NA, index=frame.index)
        ask = pd.to_numeric(frame["卖价"], errors="coerce") if "卖价" in frame.columns else pd.Series(pd.NA, index=frame.index)
        masks["bid_le_ask"] = bid.notna() & ask.notna() & (bid > ask)
        delay = pd.to_numeric(frame["报价延迟ms"], errors="coerce") if "报价延迟ms" in frame.columns else pd.Series(pd.NA, index=frame.index)
        # option_trades_store.lines: q_delay = (quote_ns - trade_ns) / 1e6
        # README: 正数 = 报价晚于成交, 负数 = 报价早于成交. Causal quote is at or before the trade → delay <= 0.
        attached = bid.notna() & ask.notna()
        masks["causal_quote_delay"] = attached & delay.notna() & (delay > 0)
    elif table == "darkpool_trades":
        bid = pd.to_numeric(frame["bid"], errors="coerce") if "bid" in frame.columns else pd.Series(pd.NA, index=frame.index)
        ask = pd.to_numeric(frame["ask"], errors="coerce") if "ask" in frame.columns else pd.Series(pd.NA, index=frame.index)
        masks["bid_le_ask"] = bid.notna() & ask.notna() & (bid > ask)
        if "delayed" in frame.columns:
            delayed = frame["delayed"]
            ok = delayed.isna() | delayed.isin([True, False, "True", "False", "true", "false", "是", "", "Delayed", "delayed", 0, 1, "0", "1"])
            masks["delayed_flag"] = ~ok
        if "__parse_error__" in frame.columns:
            masks["json_parse"] = frame["__parse_error__"].fillna(False).astype(bool)
    elif table == "option_tickets":
        contracts = frame["合约"].fillna("").astype(str) if "合约" in frame.columns else pd.Series("", index=frame.index)
        def _legs_ok(text: str) -> bool:
            parts = [p for p in str(text).split() if p]
            return bool(parts) and all(OCC.match(p) for p in parts)
        masks["valid_occ_legs"] = ~contracts.map(_legs_ok)
    return masks


@dataclass
class RuleHits:
    count: int = 0
    samples: list[dict] = field(default_factory=list)

    def add(self, sample: dict | None) -> None:
        self.count += 1
        if sample is not None and len(self.samples) < SAMPLE_LIMIT:
            self.samples.append(sample)


@dataclass
class SessionStats:
    rows: int = 0
    tickers: set[str] = field(default_factory=set)
    unknown_dir: int = 0
    directed: int = 0
    causal_quotes: int = 0
    quoted: int = 0
    delayed: int = 0
    missing_exchange: int = 0
    chunks: int = 0


def _sample_row(frame: pd.DataFrame, idx, rule: str, redact: bool) -> dict:
    row = frame.loc[idx]
    keys = (
        "symbol", "合约", "代码", "ticker", "underlying", "price", "价格", "size", "张数", "股数",
        "execution_ts", "quote_ts", "bid", "ask", "买价", "卖价", "side", "推断方向", "dir_source",
        "方向来源", "quote_age_ms", "iv", "delta", "exchange", "condition", "条件码",
    )
    sample = {"rule": rule, "index": int(idx) if str(idx).isdigit() or isinstance(idx, (int,)) else str(idx)}
    if redact:
        return sample
    for key in keys:
        if key in frame.columns and _present(row.get(key)):
            value = row.get(key)
            if hasattr(value, "item"):
                try:
                    value = value.item()
                except Exception:
                    value = str(value)
            sample[key] = value if not isinstance(value, float) else (None if value != value else value)
    return sample


def _schema_failures(schema: DataFrameSchema, frame: pd.DataFrame) -> list[tuple[str, Any]]:
    try:
        schema.validate(frame, lazy=True)
        return []
    except SchemaErrors as exc:
        cases = exc.failure_cases
        out = []
        if cases is None or cases.empty:
            return [("schema", None)]
        for rec in cases.to_dict("records"):
            check = str(rec.get("check") or rec.get("column") or "schema")
            out.append((check, rec.get("index")))
        return out
    except SchemaError as exc:
        return [(str(getattr(exc, "check", None) or "schema"), None)]


def _update_session(table: str, frame: pd.DataFrame, stats: SessionStats) -> None:
    stats.rows += len(frame)
    ticker_col = next((c for c in ("underlying", "代码", "ticker", "root") if c in frame.columns), None)
    if ticker_col:
        stats.tickers.update(str(x) for x in frame[ticker_col].dropna().astype(str) if x and x != "nan")
    side_col = next((c for c in ("side", "推断方向", "badge", "direction_label") if c in frame.columns), None)
    if side_col:
        sides = frame[side_col].fillna("").astype(str).str.strip()
        stats.directed += int((sides != "").sum())
        stats.unknown_dir += int(sides.isin(["?", "unk", "不明", "UNKNOWN", ""]).sum())
    if table == "option_ocim_trades":
        quality = frame["quote_quality"].astype(str) if "quote_quality" in frame.columns else pd.Series("", index=frame.index)
        stats.quoted += len(frame)
        stats.causal_quotes += int(quality.eq("CAUSAL_OK").sum())
        if "exchange" in frame.columns:
            stats.missing_exchange += int((~frame["exchange"].map(_present)).sum())
        if "is_late_report" in frame.columns:
            stats.delayed += int(frame["is_late_report"].fillna(False).astype(bool).sum())
    elif table in {"option_trades", "option_market"}:
        stats.quoted += len(frame)
        if "买价" in frame.columns:
            stats.causal_quotes += int(pd.to_numeric(frame["买价"], errors="coerce").notna().sum())
    elif table == "darkpool_trades":
        if "delayed" in frame.columns:
            delayed = frame["delayed"]
            stats.delayed += int(delayed.isin([True, "True", "true", "是", "Delayed", "delayed", 1, "1"]).sum())
        if "bid" in frame.columns:
            stats.quoted += len(frame)
            stats.causal_quotes += int(pd.to_numeric(frame["bid"], errors="coerce").notna().sum())


def is_trading_day(day: str) -> bool:
    try:
        stamp = pd.Timestamp(day)
    except Exception:
        return False
    if stamp.weekday() >= 5:
        return False
    try:
        from quant_lab import sip_sessions as ss

        sched = ss.session_schedule(day, day)
        return bool(sched)
    except Exception:
        return True


def session_soft_checks(table: str, day: str, stats: SessionStats) -> dict[str, dict]:
    soft: dict[str, dict] = {}
    trading = is_trading_day(day)
    if trading and stats.rows < NEAR_ZERO_ROWS and table != "open_interest":
        soft["row_count_near_zero"] = {
            "count": stats.rows,
            "threshold": NEAR_ZERO_ROWS,
            "detail": f"{stats.rows} rows on trading day {day}",
        }
    if table in {"option_ocim_trades", "option_trades", "option_tickets", "darkpool_trades"} and stats.rows:
        missing = [t for t in WATCHLIST if t not in stats.tickers]
        coverage = 1.0 - (len(missing) / len(WATCHLIST))
        if coverage < 0.5:
            soft["watchlist_coverage"] = {
                "count": len(missing),
                "coverage": round(coverage, 4),
                "missing": missing,
            }
    if stats.directed:
        share = stats.unknown_dir / stats.directed
        if share > 0.5:
            soft["unknown_direction_share"] = {
                "count": stats.unknown_dir,
                "share": round(share, 4),
            }
    if stats.quoted:
        share = stats.causal_quotes / stats.quoted
        if share < 0.2:
            soft["causal_quote_share"] = {
                "count": stats.causal_quotes,
                "share": round(share, 4),
            }
    if stats.missing_exchange:
        soft["exchange_unavailable"] = {
            "count": stats.missing_exchange,
            "detail": "Alpaca often omits exchange; column is required, empty values warn",
        }
    if table == "darkpool_trades":
        soft["delayed_flag_count"] = {"count": stats.delayed}
    return soft


def _iter_table_frames(paths: list[Path], table: str, chunk_rows: int) -> Iterator[tuple[Path, pd.DataFrame]]:
    json_buf: list[dict] = []
    json_path: Path | None = None

    def flush_json():
        nonlocal json_buf, json_path
        if not json_buf or json_path is None:
            return
        frame = pd.DataFrame(json_buf)
        path = json_path
        json_buf = []
        yield path, frame

    for path in paths:
        name = path.name.lower()
        if name.endswith(".parquet"):
            yield from flush_json()
            json_path = None
            for frame in iter_parquet_frames(path, chunk_rows):
                yield path, frame
        elif name.endswith(".csv"):
            yield from flush_json()
            json_path = None
            for frame in iter_csv_frames(path, chunk_rows):
                yield path, frame
        else:
            if json_path is not None and json_path != path:
                yield from flush_json()
            json_path = path
            for row in iter_jsonl_rows(path):
                json_buf.append(row)
                if len(json_buf) >= chunk_rows:
                    yield from flush_json()
                    json_path = path
    yield from flush_json()


def _schema_for_path(table: str, path: Path | None, frame: pd.DataFrame) -> DataFrameSchema:
    if table == "open_interest":
        if path is not None and path.name.startswith("history"):
            return oi_history_schema()
        if "OI日期" in frame.columns and "OI" in frame.columns and "大单张数" not in frame.columns:
            return oi_history_schema()
        return oi_day_schema()
    return SCHEMAS[table]()


def validate_table(
    root: str | Path,
    day: str,
    table: str,
    *,
    chunk_rows: int = CHUNK_ROWS,
    redact_samples: bool = False,
    paths: list[Path] | None = None,
) -> dict:
    table = canonical_table(table)
    day = str(day)[:10]
    if not DAY_RE.match(day):
        raise ValueError(f"day must be YYYY-MM-DD, got {day}")
    root = Path(root)
    files = list(paths) if paths is not None else discover_table_paths(root, day, table)
    hits: dict[str, RuleHits] = defaultdict(RuleHits)
    stats = SessionStats()
    missing_files = not files
    for path, frame in _iter_table_frames(files, table, chunk_rows):
        stats.chunks += 1
        if table == "darkpool_trades":
            frame = _normalize_dark(frame)
        elif table == "option_ocim_trades":
            frame = _normalize_ocim(frame)
        schema = _schema_for_path(table, path, frame)
        required = [name for name, col in schema.columns.items() if col.required]
        absent = [name for name in required if name not in frame.columns]
        for name in absent:
            hits[f"missing_column:{name}"].count += len(frame) or 1
            if len(hits[f"missing_column:{name}"].samples) < SAMPLE_LIMIT:
                hits[f"missing_column:{name}"].samples.append({"rule": f"missing_column:{name}"})
        present_schema = schema
        if absent:
            keep = {k: v for k, v in schema.columns.items() if k in frame.columns}
            present_schema = DataFrameSchema(keep, strict=False, name=schema.name)
        work = frame.copy()
        for col in present_schema.columns:
            if col not in work.columns:
                work[col] = pd.NA
        for check, idx in _schema_failures(present_schema, work):
            sample = None if idx is None or idx not in work.index else _sample_row(work, idx, check, redact_samples)
            hits[check].add(sample if not redact_samples else {"rule": check, "index": sample["index"] if sample else None})
        extras = extra_hard_masks(table, frame)
        for rule, mask in extras.items():
            bad = mask.fillna(False)
            for idx in frame.index[bad]:
                hits[rule].add(_sample_row(frame, idx, rule, redact_samples))
        _update_session(table, frame, stats)
        del frame, work
    hard = {rule: {"count": item.count, "samples": item.samples} for rule, item in hits.items() if item.count}
    soft = session_soft_checks(table, day, stats)
    if missing_files:
        soft["missing_input"] = {"count": 0, "detail": f"no files for {table} {day}"}
    report = {
        "day": day,
        "table": table,
        "files": [str(p) for p in files],
        "rows": stats.rows,
        "chunks": stats.chunks,
        "chunk_rows": int(chunk_rows),
        "hard_fail": bool(hard),
        "violations": hard,
        "soft": soft,
        "session": {
            "tickers": sorted(stats.tickers),
            "unknown_dir": stats.unknown_dir,
            "directed": stats.directed,
            "causal_quotes": stats.causal_quotes,
            "quoted": stats.quoted,
            "delayed": stats.delayed,
            "missing_exchange": stats.missing_exchange,
            "watchlist": list(WATCHLIST),
        },
        "production_weight": PRODUCTION_WEIGHT,
    }
    return report


def validate_day(
    root: str | Path,
    day: str,
    tables: Iterable[str] | None = None,
    **kwargs,
) -> dict:
    wanted = [canonical_table(t) for t in (tables or ALL_TABLES)]
    reports = []
    for table in wanted:
        reports.append(validate_table(root, day, table, **kwargs))
    return {
        "day": str(day)[:10],
        "hard_fail": any(r["hard_fail"] for r in reports),
        "tables": reports,
        "production_weight": PRODUCTION_WEIGHT,
    }


def restore_failed_tables(root: str | Path, tables: Iterable[str]) -> list[str]:
    """Drop hard-failed tables from a git checkout so they are not committed."""
    root = Path(root)
    restored = []
    git_dir = root / ".git"
    for table in tables:
        table = canonical_table(table)
        for folder in ARCHIVE_FOLDERS.get(table, ()):
            target = root / folder
            if git_dir.exists() or (root / ".git").is_file():
                subprocess.run(["git", "-C", str(root), "checkout", "--", folder], check=False, capture_output=True)
                subprocess.run(["git", "-C", str(root), "clean", "-fd", "--", folder], check=False, capture_output=True)
            elif target.exists():
                # Local non-git folder: move aside rather than delete evidence.
                quarantine = root / "_quarantine" / folder
                quarantine.parent.mkdir(parents=True, exist_ok=True)
                if quarantine.exists():
                    import shutil
                    shutil.rmtree(quarantine)
                target.rename(quarantine)
            restored.append(folder)
    return restored


def format_summary(report: dict, *, redact: bool = True, mode: str | None = None) -> str:
    mode = resolve_dq_mode(mode)
    lines = ["## SQRC data quality", ""]
    tables = report["tables"] if "tables" in report else [report]
    day = report.get("day") or (tables[0]["day"] if tables else "")
    hard_any = any(item.get("hard_fail") for item in tables)
    if mode == "warn":
        lines.append(
            f"**WARN mode** (`SQRC_DQ_MODE=warn`). Day `{day}`. "
            "Hard violations are listed below and written to the JSON artifact. "
            "The sqrc-data archive commit is **not** blocked and nothing is quarantined."
        )
        if hard_any:
            lines.append("")
            lines.append("**HARD violations found — archive still proceeds in warn mode.**")
    else:
        lines.append(
            f"**ENFORCE mode** (`SQRC_DQ_MODE=enforce`). Day `{day}`. "
            "Hard failures block the matching sqrc-data table. Soft checks only warn."
        )
    lines.append("")
    for item in tables:
        if item["hard_fail"]:
            status = "HARD FAIL (archive blocked)" if mode == "enforce" else "HARD FAIL (warn only, archive kept)"
        else:
            status = "WARN" if item["soft"] else "OK"
        lines.append(f"### {item['table']} — {status}")
        lines.append(f"- rows: {item['rows']}  chunks: {item['chunks']}  files: {len(item['files'])}")
        if item["violations"]:
            lines.append("- hard:")
            for rule, payload in item["violations"].items():
                lines.append(f"  - `{rule}`: {payload['count']}")
                if not redact:
                    for sample in payload.get("samples") or []:
                        lines.append(f"    - {json.dumps(sample, ensure_ascii=False, default=str)}")
        if item["soft"]:
            lines.append("- soft:")
            for rule, payload in item["soft"].items():
                detail = payload.get("share", payload.get("coverage", payload.get("count")))
                lines.append(f"  - `{rule}`: {detail}")
        lines.append("")
    lines.append("Observation only. PRODUCTION_WEIGHT = 0.0. Not investment advice.")
    return "\n".join(lines)


def write_github_summary(text: str) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not path:
        return
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(text)
        fh.write("\n")
