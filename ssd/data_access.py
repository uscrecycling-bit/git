"""Read-only facade over the repository's existing canonical ``data/`` store.

This module intentionally does not copy, ingest, or mutate stock data. Collection
continues in the existing Alpaca and source-specific jobs; all consumers use this
facade to discover and read their outputs.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    path: str
    format: str
    provider: str
    notes: str
    access: str = "read_only"


_DATASETS = (
    ("daily_ohlcv", "kline", "csv", "Alpaca/legacy source jobs", "Per-symbol daily bars; check each file's source and adjustment metadata."),
    ("institutional_flow", "flow", "csv", "Existing flow jobs", "Derived flow observations; availability is symbol and date dependent."),
    ("dark_pool", "darkpool", "csv", "Existing Alpaca SIP jobs", "Research estimates; not a complete view of off-exchange activity."),
    ("options_history", "options_hist", "csv", "Existing options jobs", "Coverage is partial; do not infer missing as zero."),
    ("options_features", "options_feat", "csv", "Existing options jobs", "Derived features with source-specific coverage."),
    ("options_open_interest", "options_oi", "csv", "Existing options jobs", "Contract coverage is partial; timestamps must be respected."),
    ("fear_greed", "fear_greed", "csv/json", "Existing sentiment jobs", "Market and stock series have separate coverage."),
    ("macro", "macro", "csv", "Existing macro jobs", "Use published/release dates for point-in-time research."),
    ("fundamentals_and_events", "", "csv", "Existing repository jobs", "Event and fundamentals files are listed individually by the catalog."),
)


def _root(root: str | Path | None = None) -> Path:
    base = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    return base.resolve()


def _within_data(path: Path, root: Path) -> bool:
    data_root = (root / "data").resolve()
    try:
        path.resolve().relative_to(data_root)
        return True
    except ValueError:
        return False


def list_datasets(root: str | Path | None = None) -> list[DatasetSpec]:
    """Return an inventory of existing data assets; never creates a second store."""
    base = _root(root)
    data = base / "data"
    specs: list[DatasetSpec] = []
    for name, directory, fmt, provider, notes in _DATASETS:
        folder = data / directory if directory else data
        if folder.is_dir():
            specs.append(DatasetSpec(name, str(folder.relative_to(base)), fmt, provider, notes))
    manifest = data / "prices_manifest.json"
    if manifest.is_file():
        specs.append(DatasetSpec("price_panel_release", "data/prices_manifest.json", "json", "Alpaca / GitHub Release data-prices", "Compressed panel is stored once as a Release artifact; manifest provides coverage and checksum."))
    # Include additional existing dataset directories without shadowing named entries.
    known = {s.path for s in specs}
    if data.is_dir():
        for p in sorted(data.iterdir()):
            if p.is_dir() and str(p.relative_to(base)) not in known:
                specs.append(DatasetSpec(p.name, str(p.relative_to(base)), "mixed", "Existing repository jobs", "Existing canonical data directory."))
    return specs


def _spec_path(relative_path: str, root: Path) -> Path:
    candidate = (root / relative_path).resolve()
    if not _within_data(candidate, root):
        raise ValueError("SSD permits reads only from files under the canonical data/ directory")
    if not candidate.is_file():
        raise FileNotFoundError(relative_path)
    return candidate


def read_dataset(relative_path: str, *, root: str | Path | None = None) -> pd.DataFrame:
    """Read one existing CSV, JSON, JSONL, or Parquet file without writing it."""
    base = _root(root)
    path = _spec_path(relative_path, base)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".json":
        value = pd.read_json(path)
        return value if isinstance(value, pd.DataFrame) else pd.DataFrame(value)
    if suffix in {".jsonl", ".ndjson"}:
        return pd.read_json(path, lines=True)
    raise ValueError(f"Unsupported SSD dataset format: {suffix}")


def catalog_dict(root: str | Path | None = None) -> list[dict]:
    """Serializable data dictionary for agents, reports, and API adapters."""
    return [asdict(s) for s in list_datasets(root)]

