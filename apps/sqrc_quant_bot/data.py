"""Read-only access with NYSE-session freshness and data-quality labels."""
from __future__ import annotations

import re
import math
from functools import lru_cache
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ET = ZoneInfo("America/New_York")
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


def _sessions(start: date, end: date, now: datetime | None = None) -> list[date]:
    """Use an exchange calendar, including holidays and exceptional closures."""
    import pandas_market_calendars as mcal

    calendar = mcal.get_calendar("NYSE")
    schedule = calendar.schedule(start_date=start.isoformat(), end_date=end.isoformat())
    return [idx.date() for idx in schedule.index]


def expected_last_session(now: datetime | None = None) -> date:
    now = now or datetime.now(ET)
    today = now.astimezone(ET).date()
    import pandas_market_calendars as mcal

    schedule = mcal.get_calendar("NYSE").schedule(start_date=(today - timedelta(days=14)).isoformat(),
                                                   end_date=today.isoformat())
    now_utc = now.astimezone(ZoneInfo("UTC"))
    available = [idx.date() for idx, row in schedule.iterrows()
                 if pd.Timestamp(row["market_close"]).to_pydatetime().astimezone(ZoneInfo("UTC")) <= now_utc]
    return available[-1] if available else schedule.index[0].date() - timedelta(days=1)


@lru_cache(maxsize=64)
def session_hours(day: date) -> tuple[datetime, datetime] | None:
    """Return the actual NYSE open/close for a date, including half days."""
    import pandas_market_calendars as mcal
    schedule = mcal.get_calendar("NYSE").schedule(start_date=day.isoformat(), end_date=day.isoformat())
    if schedule.empty:
        return None
    row = schedule.iloc[0]
    opened = pd.Timestamp(row["market_open"]).to_pydatetime().astimezone(ET)
    closed = pd.Timestamp(row["market_close"]).to_pydatetime().astimezone(ET)
    return opened, closed


def market_segment(value: datetime) -> tuple[date, str]:
    local = value.astimezone(ET)
    hours = session_hours(local.date())
    if hours is None:
        return local.date(), "closed"
    opened, closed = hours
    if opened <= local < closed:
        return local.date(), "regular"
    if local.hour >= 20 or local.hour < 4:
        return local.date(), "overnight"
    if local.hour < opened.hour or (local.hour == opened.hour and local.minute < opened.minute):
        return local.date(), "premarket"
    return local.date(), "postmarket"


def is_regular_session(value: datetime) -> bool:
    return market_segment(value)[1] == "regular"


def _quality_status(dates: list[date], now: datetime | None = None) -> tuple[str, str]:
    if not dates:
        return "empty", "没有有效交易日期"
    expected = expected_last_session(now)
    last = max(dates)
    if last > expected:
        return "future", f"文件最新日期 {last} 晚于最近已收盘交易日 {expected}"
    if last < expected:
        return "stale", f"数据停在 {last}；最近已收盘交易日为 {expected}"
    sessions = set(_sessions(min(dates), expected, now))
    observed = set(dates)
    extras = sorted(observed - sessions)
    if extras:
        return "invalid", f"包含非 NYSE 交易日记录：{', '.join(str(x) for x in extras[:5])}"
    gaps = sorted(sessions - observed)
    if gaps:
        return "gappy", f"覆盖 {min(dates)} 至 {last}；缺少 {len(gaps)} 个 NYSE 交易日，最近缺口 {gaps[-1]}"
    return "fresh", f"覆盖至最近已收盘 NYSE 交易日 {expected}；交易日历检查通过"


class RepositoryReader:
    """Loads committed daily history, daily flow, and fear/greed data only."""

    def __init__(self, root: Path = ROOT):
        self.root = Path(root)

    def history(self, ticker: str) -> Dataset:
        ticker = normalize_symbol(ticker)
        path = self.root / "data" / "kline" / f"{ticker}.csv"
        if not path.is_file():
            return Dataset(None, "data/kline", None, "missing", f"没有 {ticker} 日线文件")
        try:
            frame = pd.read_csv(path).rename(columns={"日期": "Date"})
            required = {"Date", "Open", "High", "Low", "Close", "Volume"}
            if not required.issubset(frame.columns):
                return Dataset(None, str(path.relative_to(self.root)), None, "invalid", "日线字段不完整")
            frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce").dt.normalize()
            for col in ("Open", "High", "Low", "Close", "Volume"):
                frame[col] = pd.to_numeric(frame[col], errors="coerce")
            if frame[["Date", "Open", "High", "Low", "Close", "Volume"]].isna().any().any():
                return Dataset(None, str(path.relative_to(self.root)), None, "invalid", "日线含无法解析的日期或 OHLCV")
            frame = frame.dropna(subset=list(required)).sort_values("Date")
            if frame.empty:
                return Dataset(None, str(path.relative_to(self.root)), None, "empty", "日线没有有效记录")
            dates = [x.date() for x in frame["Date"]]
            if len(set(dates)) != len(dates):
                return Dataset(None, str(path.relative_to(self.root)), None, "invalid", "日线日期重复")
            if any(not all(math.isfinite(float(v)) for v in row)
                   for row in frame[["Open", "High", "Low", "Close", "Volume"]].to_numpy()):
                return Dataset(None, str(path.relative_to(self.root)), None, "invalid", "OHLCV 含非有限数值")
            if ((frame["High"] < frame[["Open", "Low", "Close"]].max(axis=1)).any()
                    or (frame["Low"] > frame[["Open", "High", "Close"]].min(axis=1)).any()
                    or (frame[["Open", "High", "Low", "Close"]] <= 0).any().any()
                    or (frame["Volume"] < 0).any()):
                return Dataset(None, str(path.relative_to(self.root)), None, "invalid", "OHLCV 关系或成交量不合理")
            as_of = dates[-1].isoformat()
            try:
                status, detail = _quality_status(dates)
            except ImportError:
                status, detail = "calendar_unavailable", "缺少 pandas-market-calendars，不能确认 NYSE 交易日新鲜度"
            return Dataset(frame.set_index("Date"), str(path.relative_to(self.root)), as_of, status,
                           "Alpaca 派生日线快照；" + detail)
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            return Dataset(None, str(path.relative_to(self.root)), None, "invalid", type(exc).__name__)

    def _daily_file(self, path: Path, ticker: str, date_col: str, missing_message: str, source: str, detail: str) -> Dataset:
        if not path.is_file():
            return Dataset(None, source, None, "missing", missing_message)
        try:
            frame = pd.read_csv(path)
            if date_col not in frame.columns:
                date_col = next((key for key in ("Date", "date") if key in frame.columns), date_col)
                if date_col not in frame.columns:
                    return Dataset(None, source, None, "invalid", "缺少日期字段")
            frame[date_col] = pd.to_datetime(frame[date_col], errors="coerce").dt.normalize()
            frame = frame.dropna(subset=[date_col]).sort_values(date_col)
            if frame.empty:
                return Dataset(None, source, None, "empty", "没有有效日期记录")
            if ticker and "代码" in frame:
                frame = frame.loc[frame["代码"].astype(str).str.upper().eq(ticker)]
            if frame.empty:
                return Dataset(None, source, None, "missing", f"没有 {ticker} 数据")
            dates = [x.date() for x in frame[date_col]]
            if len(set(dates)) != len(dates):
                frame = frame.drop_duplicates(date_col, keep="last")
                dates = [x.date() for x in frame[date_col]]
            try:
                status, quality = _quality_status(dates)
            except ImportError:
                status, quality = "calendar_unavailable", "缺少交易日历库，不能确认数据新鲜度"
            return Dataset(frame, source, dates[-1].isoformat(), status, detail + "；" + quality)
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            return Dataset(None, source, None, "invalid", type(exc).__name__)

    def flow(self, ticker: str) -> Dataset:
        ticker = normalize_symbol(ticker)
        path = self.root / "data" / "flow" / f"{ticker}.csv"
        return self._daily_file(path, "", "日期", "没有主力资金汇总文件", str(path.relative_to(self.root)),
                                "每日派生汇总；不是实时主力流")

    def sentiment(self, ticker: str) -> Dataset:
        ticker = normalize_symbol(ticker)
        path = self.root / "data" / "fear_greed" / "latest.csv"
        if path.is_file():
            try:
                if "代码" not in pd.read_csv(path, nrows=1).columns:
                    return Dataset(None, str(path.relative_to(self.root)), None, "invalid", "个股恐惧贪婪文件缺少代码字段")
            except (OSError, pd.errors.ParserError) as exc:
                return Dataset(None, str(path.relative_to(self.root)), None, "invalid", type(exc).__name__)
        return self._daily_file(path, ticker, "日期", "恐惧贪婪快照缺失", str(path.relative_to(self.root)),
                                "每日个股恐惧贪婪快照；非盘中情绪流")

    def market_sentiment(self) -> Dataset:
        path = self.root / "data" / "aaii.csv"
        source = "data/aaii.csv"
        if not path.is_file():
            return Dataset(None, source, None, "missing", "AAII 市场情绪周报缺失")
        try:
            frame = pd.read_csv(path)
            if "week_ending" not in frame.columns:
                return Dataset(None, source, None, "invalid", "AAII 文件缺少 week_ending 字段")
            frame["week_ending"] = pd.to_datetime(frame["week_ending"], errors="coerce").dt.normalize()
            frame = frame.dropna(subset=["week_ending"]).sort_values("week_ending")
            if frame.empty:
                return Dataset(None, source, None, "empty", "AAII 文件无有效日期记录")
            as_of = frame["week_ending"].iloc[-1].date().isoformat()
            return Dataset(frame, source, as_of, "snapshot", "AAII 周度散户情绪快照；非实时")
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            return Dataset(None, source, None, "invalid", type(exc).__name__)

    def valuation(self, ticker: str) -> Dataset:
        """Load real SEC PIT cashflow quality and W3Data value-factor metrics (no fabrication)."""
        import json

        ticker = normalize_symbol(ticker)
        records: dict[str, object] = {"ticker": ticker}
        sources: list[str] = []
        dates: list[str] = []

        cf_path = self.root / "data" / "cashflow_flags.csv"
        if cf_path.is_file():
            try:
                cf = pd.read_csv(cf_path)
                if "代码" in cf.columns:
                    matched = cf.loc[cf["代码"].astype(str).str.upper().eq(ticker)]
                    if not matched.empty:
                        row = matched.iloc[-1]
                        sources.append("data/cashflow_flags.csv")
                        filing_date = str(row.get("申报日") or "").strip()
                        if filing_date and filing_date.lower() != "nan":
                            records["filing_date"] = filing_date
                            dates.append(filing_date)
                        records["cashflow_status"] = str(row.get("状态") or "未知")
                        records["operating_cashflow"] = row.get("经营现金流")
                        records["net_income"] = row.get("净利润")
                        records["f_score"] = row.get("F分数")
                        records["f_items"] = row.get("F项数")
            except (OSError, ValueError, pd.errors.ParserError):
                pass

        w3_path = self.root / "data" / "w3data" / "latest.json"
        if w3_path.is_file():
            try:
                payload = json.loads(w3_path.read_text(encoding="utf-8"))
                good = payload.get("好公司") if isinstance(payload, dict) else None
                scores = good.get("分数") if isinstance(good, dict) else None
                val20 = payload.get("价值前20") if isinstance(payload, dict) else None
                val_list = set(val20.get("名单") or []) if isinstance(val20, dict) else set()
                in_top20 = ticker in val_list
                ticker_scores = scores.get(ticker) if isinstance(scores, dict) else None
                if ticker_scores or in_top20:
                    sources.append("data/w3data/latest.json")
                    calc_day = (good.get("计算日") if isinstance(good, dict) else None) or (
                        val20.get("计算日") if isinstance(val20, dict) else None
                    ) or payload.get("日期")
                    if calc_day:
                        records["w3_as_of"] = str(calc_day)
                        dates.append(str(calc_day))
                    records["in_value_top20"] = in_top20
                    if isinstance(ticker_scores, dict):
                        records["value_rank"] = ticker_scores.get("便宜")
                        records["profitability_rank"] = ticker_scores.get("盈利能力")
                        records["accrual_rank"] = ticker_scores.get("应计质量")
            except (OSError, ValueError, TypeError):
                pass

        if not sources:
            return Dataset(None, "data/cashflow_flags.csv", None, "missing",
                           f"没有 {ticker} 的 SEC PIT 财报质量或价值因子快照")
        as_of = max(dates) if dates else None
        source = "+".join(sources)
        return Dataset(pd.DataFrame([records]), source, as_of, "snapshot",
                       "SEC 按申报日 PIT 基本面与 W3Data 价值因子快照；非实时估值")

    def options_unusual(self, ticker: str) -> Dataset:
        """Load real latest daily unusual options activity snapshot for ticker."""
        ticker = normalize_symbol(ticker)
        folder = self.root / "data" / "options_unusual"
        if not folder.is_dir():
            return Dataset(None, "data/options_unusual", None, "missing", "没有期权异动快照目录")
        candidates = sorted(
            (p for p in folder.glob("*.csv") if re.fullmatch(r"\d{4}-\d{2}-\d{2}", p.stem)),
            key=lambda p: p.stem,
        )
        if not candidates:
            return Dataset(None, "data/options_unusual", None, "missing", "没有日期格式的期权异动快照")
        latest_path = candidates[-1]
        as_of = latest_path.stem
        source = str(latest_path.relative_to(self.root))
        try:
            frame = pd.read_csv(latest_path)
            if "代码" not in frame.columns:
                return Dataset(None, source, as_of, "invalid", "期权异动文件缺少代码字段")
            matched = frame.loc[frame["代码"].astype(str).str.upper().eq(ticker)].copy()
            if matched.empty:
                return Dataset(None, source, as_of, "missing", f"{as_of} 期权异动快照中无 {ticker} 记录")
            try:
                status, quality = _quality_status([date.fromisoformat(as_of)])
            except ImportError:
                status, quality = "calendar_unavailable", "缺少交易日历库，不能确认期权异动新鲜度"
            return Dataset(matched.reset_index(drop=True), source, as_of, status,
                           "日度期权异动快照（非盘中实时期权流）；" + quality)
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            return Dataset(None, source, as_of, "invalid", type(exc).__name__)

    def watchlist(self) -> list[str]:
        path = self.root / "watchlist.txt"
        if not path.is_file():
            return []
        return sorted({normalize_symbol(line.split("#", 1)[0]) for line in path.read_text(encoding="utf-8").splitlines()
                       if line.split("#", 1)[0].strip()})


DEFAULT_ARCHIVE_ALLOWED_SOURCE_PREFIXES: tuple[str, ...] = (
    "data/kline/",
    "data/flow/",
    "data/fear_greed/",
    "data/cashflow_flags.csv",
    "data/w3data/",
    "data/options_unusual/",
    "data/aaii.csv",
)


def source_allowed_for_archive(source: str | None, *, allowed_prefixes: tuple[str, ...] | set[str] | None = None) -> bool:
    """Default-deny license check for sharing repository datasets in an authorized private archive.

    Every sub-source in a composite source string (joined by '+') must match an explicitly
    approved prefix; unknown, external, or unlabeled sources are denied.
    """
    if not source or not isinstance(source, str):
        return False
    prefixes = tuple(allowed_prefixes) if allowed_prefixes is not None else ()
    if not prefixes:
        return False
    parts = [part.strip() for part in source.split("+") if part.strip()]
    if not parts:
        return False
    for part in parts:
        normalized = part.replace("\\", "/").lstrip("./")
        if ".." in normalized or normalized.startswith("/"):
            return False
        if not any(normalized == pref or normalized.startswith(pref) for pref in prefixes):
            return False
    return True


