"""Read-only access to the repository's existing point-in-time snapshots."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SYMBOL_RE = re.compile(r"^[A-Z][A-Z0-9.-]{0,9}$")


def normalize_symbol(raw: str) -> str:
    symbol = str(raw).strip().upper().replace("/", "-")
    if not SYMBOL_RE.fullmatch(symbol):
        raise ValueError("股票代码格式无效。")
    return symbol.replace(".", "-")


@dataclass(frozen=True)
class Dataset:
    frame: pd.DataFrame | None
    source: str
    as_of: str | None
    status: str
    detail: str = ""


class RepositoryReader:
    """Loads committed Alpaca-derived history, daily flow, and fear/greed data."""

    def __init__(self, root: Path = ROOT):
        self.root = Path(root)

    def history(self, ticker: str) -> Dataset:
        ticker = normalize_symbol(ticker)
        path = self.root / "data" / "kline" / f"{ticker}.csv"
        if not path.is_file():
            return Dataset(None, "data/kline", None, "missing", f"没有 {ticker} 日线文件")
        try:
            frame = pd.read_csv(path)
            frame = frame.rename(columns={"日期": "Date"})
            required = {"Date", "Open", "High", "Low", "Close", "Volume"}
            if not required.issubset(frame.columns):
                return Dataset(None, str(path.relative_to(self.root)), None, "invalid", "日线字段不完整")
            frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
            for col in ("Open", "High", "Low", "Close", "Volume"):
                frame[col] = pd.to_numeric(frame[col], errors="coerce")
            frame = frame.dropna(subset=list(required)).drop_duplicates("Date", keep="last").sort_values("Date")
            frame = frame.set_index("Date")
            if frame.empty:
                return Dataset(None, str(path.relative_to(self.root)), None, "empty", "日线没有有效记录")
            as_of = frame.index[-1].date().isoformat()
            return Dataset(frame, str(path.relative_to(self.root)), as_of, "snapshot", "Alpaca 派生日线快照")
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            return Dataset(None, str(path.relative_to(self.root)), None, "invalid", type(exc).__name__)

    def flow(self, ticker: str) -> Dataset:
        ticker = normalize_symbol(ticker)
        path = self.root / "data" / "flow" / f"{ticker}.csv"
        if not path.is_file():
            return Dataset(None, str(path.relative_to(self.root)), None, "missing", "没有主力资金汇总文件")
        try:
            frame = pd.read_csv(path)
            date_col = "日期" if "日期" in frame.columns else "Date"
            if date_col not in frame.columns:
                return Dataset(None, str(path.relative_to(self.root)), None, "invalid", "缺少日期字段")
            frame[date_col] = pd.to_datetime(frame[date_col], errors="coerce")
            frame = frame.dropna(subset=[date_col]).sort_values(date_col)
            if frame.empty:
                return Dataset(None, str(path.relative_to(self.root)), None, "empty", "资金汇总没有有效记录")
            as_of = frame.iloc[-1][date_col].date().isoformat()
            age = (datetime.now(timezone.utc).date() - date.fromisoformat(as_of)).days
            status = "snapshot" if age <= 4 else "stale"
            return Dataset(frame, str(path.relative_to(self.root)), as_of, status, "每日派生汇总；不是实时主力流")
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            return Dataset(None, str(path.relative_to(self.root)), None, "invalid", type(exc).__name__)

    def sentiment(self, ticker: str) -> Dataset:
        ticker = normalize_symbol(ticker)
        path = self.root / "data" / "fear_greed" / "latest.csv"
        if not path.is_file():
            return Dataset(None, str(path.relative_to(self.root)), None, "missing", "恐惧贪婪快照缺失")
        try:
            frame = pd.read_csv(path)
            if "代码" not in frame.columns:
                return Dataset(None, str(path.relative_to(self.root)), None, "invalid", "缺少代码字段")
            row = frame.loc[frame["代码"].astype(str).str.upper().eq(ticker)]
            if row.empty:
                return Dataset(None, str(path.relative_to(self.root)), None, "missing", f"没有 {ticker} 个股情绪记录")
            row = row.tail(1).copy()
            as_of = str(row.iloc[0].get("日期", "")) or None
            status = "snapshot"
            if as_of:
                try:
                    if (date.today() - date.fromisoformat(as_of[:10])).days > 4:
                        status = "stale"
                except ValueError:
                    status = "invalid"
            return Dataset(row, str(path.relative_to(self.root)), as_of, status, "每日恐惧贪婪快照；非盘中情绪流")
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            return Dataset(None, str(path.relative_to(self.root)), None, "invalid", type(exc).__name__)

    def watchlist(self) -> list[str]:
        path = self.root / "watchlist.txt"
        if not path.is_file():
            return []
        return sorted({normalize_symbol(line.split("#", 1)[0]) for line in path.read_text(encoding="utf-8").splitlines()
                       if line.split("#", 1)[0].strip()})

