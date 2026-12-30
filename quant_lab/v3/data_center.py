"""SQRC V3.0 Unified Data Center Adapter (`DataSnapshot` / `SnapshotBundle`).

Strictly reuses the existing SQRC repository data center (`apps.sqrc_quant_bot.data.RepositoryReader`,
`data/prices_manifest.json`, `data/kline/`, `data/flow/`, `data/fear_greed/`, `data/aaii.csv`,
`data/cashflow_flags.csv`, `data/w3data/latest.json`, `data/options_unusual/`, `data/macro/vol_family.csv`,
and `data/forecast/spy_oos.csv`) — NEVER creates a second database or duplicates storage.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from apps.sqrc_quant_bot.data import Dataset, RepositoryReader, _quality_status, normalize_symbol

from .contracts import DataQuality, DataSnapshot, SnapshotBundle, utc_now_iso

ROOT = Path(__file__).resolve().parents[2]

_READER_TO_V3_QUALITY: dict[str, str] = {
    "fresh": "ok",
    "snapshot": "ok",
    "stale": "stale",
    "gappy": "partial",
    "missing": "missing",
    "empty": "missing",
    "invalid": "invalid",
    "future": "invalid",
    "calendar_unavailable": "provisional",
}


def _map_quality_status(reader_status: str) -> str:
    return _READER_TO_V3_QUALITY.get(str(reader_status or "").lower(), "unavailable")


def _finite_float(val: Any) -> float | None:
    try:
        x = float(val)
        return round(x, 6) if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _eod_event_time(as_of: str | None) -> str | None:
    if not as_of or len(str(as_of)) < 10:
        return None
    # Conservative daily close timestamp (UTC 21:00Z approximates 16:00 EST close)
    return f"{str(as_of)[:10]}T21:00:00Z"


class DataCenterAdapter:
    """Read-only adapter emitting immutable `DataSnapshot` / `SnapshotBundle` over existing SQRC data."""

    def __init__(self, root: Path | str = ROOT, reader: RepositoryReader | None = None):
        self.root = Path(root)
        self.reader = reader or RepositoryReader(self.root)
        self._manifest_version = self._load_manifest_version()

    def _load_manifest_version(self) -> str:
        manifest_path = self.root / "data" / "prices_manifest.json"
        if not manifest_path.is_file():
            return "unmanifested"
        try:
            raw = manifest_path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()[:12]
            data = json.loads(raw.decode("utf-8"))
            updated = data.get("updated_at") or data.get("generated_at") or data.get("as_of") or ""
            return f"prices_manifest:{updated}:{digest}" if updated else f"prices_manifest:{digest}"
        except (OSError, ValueError, TypeError):
            return "prices_manifest:unreadable"

    @staticmethod
    def instrument_id_for(symbol: str, asset_class: str = "equity") -> str:
        norm = normalize_symbol(symbol)
        return f"US:{asset_class.upper()}:{norm}"

    def _snapshot_from_dataset(
        self,
        *,
        symbol: str,
        dataset_name: str,
        ds: Dataset,
        frequency: str,
        session: str,
        provider: str,
        feed: str,
        license_scope: str,
        adjustment: str,
        units: str,
        payload: dict[str, Any],
        coverage: float,
        missing_fields: tuple[str, ...] = (),
        asset_class: str = "equity",
        available_at: str | None = None,
    ) -> DataSnapshot:
        now = utc_now_iso()
        status = _map_quality_status(ds.status)
        if status in {"missing", "invalid", "unavailable"}:
            coverage = 0.0
        event_time = _eod_event_time(ds.as_of)
        avail = available_at or event_time
        return DataSnapshot(
            instrument_id=self.instrument_id_for(symbol, asset_class=asset_class),
            symbol=symbol,
            asset_class=asset_class,
            dataset=dataset_name,
            frequency=frequency,
            session=session,
            timezone="America/New_York",
            calendar_version="NYSE:pandas_market_calendars",
            as_of=ds.as_of,
            event_time=event_time,
            available_at=avail,
            generated_at=now,
            source=ds.source or f"data/{dataset_name}",
            provider=provider,
            feed=feed,
            license_scope=license_scope,
            adjustment=adjustment,
            units=units,
            corporate_action_version="unknown" if adjustment == "unknown" else "provider_adjusted",
            manifest_version=self._manifest_version,
            quality=DataQuality(
                status=status,
                coverage=max(0.0, min(1.0, float(coverage))),
                missing_fields=missing_fields,
                reason=ds.detail,
                checked_at=now,
                is_realtime=False,
            ),
            payload=payload,
        )

    def load_kline(self, symbol: str) -> tuple[DataSnapshot, pd.DataFrame | None]:
        sym = normalize_symbol(symbol)
        ds = self.reader.history(sym)
        payload: dict[str, Any] = {}
        missing: list[str] = []
        coverage = 0.0
        frame = ds.frame
        if frame is not None and not frame.empty:
            last = frame.iloc[-1]
            prev_close = _finite_float(frame["Close"].iloc[-2]) if len(frame) > 1 else None
            close = _finite_float(last["Close"])
            payload = {
                "rows": int(len(frame)),
                "start_date": frame.index[0].date().isoformat(),
                "end_date": frame.index[-1].date().isoformat(),
                "open": _finite_float(last["Open"]),
                "high": _finite_float(last["High"]),
                "low": _finite_float(last["Low"]),
                "close": close,
                "volume": _finite_float(last["Volume"]),
                "change_pct": round(close / prev_close - 1.0, 6) if (close and prev_close) else None,
            }
            coverage = 1.0 if ds.status == "fresh" else 0.85 if ds.status in {"stale", "gappy", "calendar_unavailable"} else 0.0
        else:
            missing = ["Open", "High", "Low", "Close", "Volume"]
        snap = self._snapshot_from_dataset(
            symbol=sym,
            dataset_name="kline",
            ds=ds,
            frequency="1d",
            session="regular_close",
            provider="alpaca_repository_snapshot",
            feed="historical_eod_snapshot",
            license_scope="internal_readonly_derived",
            adjustment="split_adjusted_unknown_dividend",
            units="USD/shares",
            payload=payload,
            coverage=coverage,
            missing_fields=tuple(missing),
        )
        return snap, frame

    def load_flow(self, symbol: str, as_of: str | None = None) -> tuple[DataSnapshot, pd.DataFrame | None]:
        sym = normalize_symbol(symbol)
        ds = self.reader.flow(sym)
        # A daily source can publish ahead of the price snapshot. Replay only
        # observed historical rows, never relabel a later day's flow as earlier.
        if as_of and ds.as_of and ds.as_of[:10] > as_of[:10]:
            frame = ds.frame
            date_col = next((c for c in ("日期", "Date", "date") if frame is not None and c in frame), None)
            if date_col is not None:
                dates = pd.to_datetime(frame[date_col], errors="coerce")
                frame = frame.loc[dates.notna() & (dates <= pd.Timestamp(as_of[:10]))].copy()
            else:
                frame = None
            if frame is not None and not frame.empty:
                observed = [pd.Timestamp(value).date() for value in frame[date_col]]
                last = max(observed).isoformat()
                replay_close = datetime.fromisoformat(as_of[:10] + "T23:59:59+00:00")
                try:
                    status, detail = _quality_status(observed, now=replay_close)
                except ImportError:
                    status, detail = "calendar_unavailable", "缺少交易日历库"
                ds = replace(ds, frame=frame, as_of=last, status=status,
                             detail=detail + f"；回放截至 {as_of[:10]}，排除未来行")
            else:
                ds = replace(ds, frame=None, as_of=None, status="missing",
                             detail=ds.detail + f"；截至 {as_of[:10]} 无可用历史行")
        payload: dict[str, Any] = {}
        missing: list[str] = []
        coverage = 0.0
        frame = ds.frame
        expected_fields = ("主动净流入", "大单净买", "特大单净买", "成交额", "场外占比", "场外大宗")
        if frame is not None and not frame.empty:
            row = frame.iloc[-1]
            values = {f: _finite_float(row.get(f)) for f in expected_fields if f in frame.columns}
            missing = [f for f in expected_fields if f not in values or values[f] is None]
            present = len(expected_fields) - len(missing)
            coverage = present / len(expected_fields)
            payload = {
                "rows": int(len(frame)),
                "values": values,
            }
        else:
            missing = list(expected_fields)
        snap = self._snapshot_from_dataset(
            symbol=sym,
            dataset_name="flow",
            ds=ds,
            frequency="1d",
            session="regular_close",
            provider="alpaca_tick_derived_eod",
            feed="historical_eod_snapshot",
            license_scope="internal_readonly_derived",
            adjustment="unadjusted_notional",
            units="USD",
            payload=payload,
            coverage=coverage,
            missing_fields=tuple(missing),
        )
        return snap, frame

    def load_sentiment(self, symbol: str) -> tuple[DataSnapshot, pd.DataFrame | None]:
        sym = normalize_symbol(symbol)
        ds = self.reader.sentiment(sym)
        aaii_ds = self.reader.market_sentiment() if hasattr(self.reader, "market_sentiment") else None
        payload: dict[str, Any] = {}
        missing: list[str] = []
        coverage = 0.0
        if ds.frame is not None and not ds.frame.empty:
            row = ds.frame.iloc[-1]
            score = _finite_float(row.get("分数"))
            five_ago = _finite_float(row.get("5日前"))
            payload = {
                "score": score,
                "label": str(row.get("档位", "未知")),
                "five_sessions_ago": five_ago,
                "ret_20d": _finite_float(row.get("20日涨跌")),
                "drivers": str(row.get("驱动") or ""),
            }
            if score is None:
                missing.append("分数")
            if five_ago is None:
                missing.append("5日前")
            coverage = (2 - len(missing)) / 2.0
        else:
            missing = ["分数", "档位", "5日前"]
        if aaii_ds is not None and aaii_ds.frame is not None and not aaii_ds.frame.empty:
            mrow = aaii_ds.frame.iloc[-1]
            payload["aaii"] = {
                "as_of": aaii_ds.as_of,
                "bullish": _finite_float(mrow.get("bullish")),
                "neutral": _finite_float(mrow.get("neutral")),
                "bearish": _finite_float(mrow.get("bearish")),
            }
        snap = self._snapshot_from_dataset(
            symbol=sym,
            dataset_name="sentiment",
            ds=ds,
            frequency="1d",
            session="regular_close",
            provider="sqrc_fear_greed_eod",
            feed="historical_eod_snapshot",
            license_scope="internal_readonly_derived",
            adjustment="not_applicable",
            units="score_0_100",
            payload=payload,
            coverage=coverage,
            missing_fields=tuple(missing),
        )
        return snap, ds.frame

    def load_valuation(self, symbol: str) -> tuple[DataSnapshot, pd.DataFrame | None]:
        sym = normalize_symbol(symbol)
        ds = self.reader.valuation(sym) if hasattr(self.reader, "valuation") else Dataset(
            None, "data/cashflow_flags.csv", None, "missing", "valuation loader unavailable"
        )
        payload: dict[str, Any] = {}
        expected = ("cashflow_status", "operating_cashflow", "net_income", "f_score", "value_rank")
        missing: list[str] = []
        coverage = 0.0
        if ds.frame is not None and not ds.frame.empty:
            row = ds.frame.iloc[-1]
            payload = {
                "filing_date": str(row.get("filing_date") or "") or None,
                "cashflow_status": str(row.get("cashflow_status") or "") or None,
                "operating_cashflow": _finite_float(row.get("operating_cashflow")),
                "net_income": _finite_float(row.get("net_income")),
                "f_score": _finite_float(row.get("f_score")),
                "f_items": _finite_float(row.get("f_items")),
                "value_rank": _finite_float(row.get("value_rank")),
                "profitability_rank": _finite_float(row.get("profitability_rank")),
                "accrual_rank": _finite_float(row.get("accrual_rank")),
                "in_value_top20": bool(row.get("in_value_top20")) if pd.notna(row.get("in_value_top20")) else None,
            }
            missing = [k for k in expected if payload.get(k) is None]
            coverage = (len(expected) - len(missing)) / len(expected)
        else:
            missing = list(expected)
        snap = self._snapshot_from_dataset(
            symbol=sym,
            dataset_name="valuation",
            ds=ds,
            frequency="event_filing_pit",
            session="sec_filing_date",
            provider="sec_edgar_pit_and_w3data",
            feed="historical_pit_snapshot",
            license_scope="public_sec_pit",
            adjustment="point_in_time_as_filed",
            units="USD_and_rank",
            payload=payload,
            coverage=coverage,
            missing_fields=tuple(missing),
        )
        return snap, ds.frame

    def load_options(self, symbol: str) -> tuple[DataSnapshot, pd.DataFrame | None]:
        sym = normalize_symbol(symbol)
        ds = self.reader.options_unusual(sym) if hasattr(self.reader, "options_unusual") else Dataset(
            None, "data/options_unusual", None, "missing", "options_unusual loader unavailable"
        )
        payload: dict[str, Any] = {}
        missing: list[str] = []
        coverage = 0.0
        if ds.frame is not None and not ds.frame.empty:
            frame = ds.frame
            notional_col = "成交额(百万$)"
            total_m = _finite_float(pd.to_numeric(frame[notional_col], errors="coerce").sum()) if notional_col in frame.columns else None
            contracts = []
            for _, r in frame.head(5).iterrows():
                contracts.append({
                    "direction": str(r.get("方向") or "未知"),
                    "strike": _finite_float(r.get("行权价")),
                    "expiry": str(r.get("到期") or "未知"),
                    "dte": _finite_float(r.get("到期天数")),
                    "vol_oi": _finite_float(r.get("量/仓")),
                    "notional_m": _finite_float(r.get(notional_col)),
                })
            payload = {
                "count": int(len(frame)),
                "total_notional_m": total_m,
                "top_contracts": contracts,
            }
            coverage = 1.0 if total_m is not None else 0.5
        else:
            missing = ["options_unusual_contracts"]
        snap = self._snapshot_from_dataset(
            symbol=sym,
            dataset_name="options_unusual",
            ds=ds,
            frequency="1d",
            session="regular_close",
            provider="sqrc_options_eod_snapshot",
            feed="historical_eod_snapshot",
            license_scope="internal_readonly_derived",
            adjustment="not_applicable",
            units="USD_millions_and_ratio",
            payload=payload,
            coverage=coverage,
            missing_fields=tuple(missing),
        )
        return snap, ds.frame

    def load_market_context(self) -> tuple[DataSnapshot, dict[str, Any]]:
        """Load shared market-level regime inputs (vol_family, spy_oos forecast, w3data breadth)."""
        now = utc_now_iso()
        sources: list[str] = []
        dates: list[str] = []
        missing: list[str] = []
        raw_objs: dict[str, Any] = {}
        payload: dict[str, Any] = {}

        vf_path = self.root / "data" / "macro" / "vol_family.csv"
        if vf_path.is_file():
            try:
                vf = pd.read_csv(vf_path, index_col=0, parse_dates=True).sort_index()
                raw_objs["vol_family"] = vf
                if not vf.empty:
                    sources.append("data/macro/vol_family.csv")
                    last_dt = vf.index[-1].date().isoformat()
                    dates.append(last_dt)
                    payload["vix"] = _finite_float(vf["VIX"].dropna().iloc[-1]) if "VIX" in vf and not vf["VIX"].dropna().empty else None
                    payload["vix3m"] = _finite_float(vf["VIX3M"].dropna().iloc[-1]) if "VIX3M" in vf and not vf["VIX3M"].dropna().empty else None
            except (OSError, ValueError, pd.errors.ParserError):
                missing.append("vol_family")
        else:
            missing.append("vol_family")

        fc_path = self.root / "data" / "forecast" / "spy_oos.csv"
        if fc_path.is_file():
            try:
                fc = pd.read_csv(fc_path, index_col=0, parse_dates=True).sort_index()
                raw_objs["spy_forecast"] = fc
                if not fc.empty:
                    sources.append("data/forecast/spy_oos.csv")
                    dates.append(fc.index[-1].date().isoformat())
                    if {"预测波动20", "基准波动20"} <= set(fc.columns):
                        fclean = fc[["预测波动20", "基准波动20"]].dropna()
                        if not fclean.empty:
                            payload["pred_vol20"] = _finite_float(fclean["预测波动20"].iloc[-1])
                            payload["base_vol20"] = _finite_float(fclean["基准波动20"].iloc[-1])
            except (OSError, ValueError, pd.errors.ParserError):
                missing.append("spy_oos")
        else:
            missing.append("spy_oos")

        w3_path = self.root / "data" / "w3data" / "latest.json"
        if w3_path.is_file():
            try:
                w3 = json.loads(w3_path.read_text(encoding="utf-8"))
                raw_objs["w3data"] = w3
                sources.append("data/w3data/latest.json")
                if w3.get("日期"):
                    dates.append(str(w3["日期"])[:10])
                breadth = w3.get("广度") if isinstance(w3.get("广度"), dict) else {}
                payload["above_200d"] = _finite_float(breadth.get("站上200日比例"))
                payload["breadth_flush"] = bool(breadth.get("冲洗")) if "冲洗" in breadth else False
                payload["breadth_label"] = breadth.get("判断")
                val20 = w3.get("价值前20") if isinstance(w3.get("价值前20"), dict) else {}
                payload["value_top20_count"] = len(val20.get("名单") or [])
            except (OSError, ValueError, TypeError):
                missing.append("w3data")
        else:
            missing.append("w3data")

        as_of = max(dates) if dates else None
        coverage = (3 - len(missing)) / 3.0
        status = "ok" if not missing else ("partial" if sources else "missing")
        snap = DataSnapshot(
            instrument_id="US:MARKET:SPY",
            symbol="SPY",
            asset_class="market_index",
            dataset="market_context",
            frequency="1d",
            session="regular_close",
            timezone="America/New_York",
            calendar_version="NYSE:pandas_market_calendars",
            as_of=as_of,
            event_time=_eod_event_time(as_of),
            available_at=_eod_event_time(as_of),
            generated_at=now,
            source="+".join(sources) if sources else "data/macro/vol_family.csv+data/forecast/spy_oos.csv+data/w3data/latest.json",
            provider="sqrc_repository_macro_center",
            feed="historical_eod_snapshot",
            license_scope="internal_readonly_derived",
            adjustment="not_applicable",
            units="mixed_market_indicators",
            corporate_action_version="not_applicable",
            manifest_version=self._manifest_version,
            quality=DataQuality(
                status=status,
                coverage=coverage,
                missing_fields=tuple(missing),
                reason="复用现有大盘波动率、波动预测与 W3Data 广度快照（非实时）",
                checked_at=now,
                is_realtime=False,
            ),
            payload=payload,
        )
        return snap, raw_objs

    def load_bundle(self, symbol: str) -> SnapshotBundle:
        sym = normalize_symbol(symbol)
        kline_snap, kline_df = self.load_kline(sym)
        flow_snap, flow_df = self.load_flow(sym, as_of=kline_snap.as_of)
        sent_snap, sent_df = self.load_sentiment(sym)
        val_snap, val_df = self.load_valuation(sym)
        opt_snap, opt_df = self.load_options(sym)
        mkt_snap, mkt_raw = self.load_market_context()
        snapshots = {
            "kline": kline_snap, "flow": flow_snap, "sentiment": sent_snap,
            "valuation": val_snap, "options_unusual": opt_snap, "market_context": mkt_snap,
        }
        raw_frames = {
            "kline": kline_df, "flow": flow_df, "sentiment": sent_df,
            "valuation": val_df, "options_unusual": opt_df, "market_context": mkt_raw,
        }
        cutoff = kline_snap.as_of
        if cutoff:
            for name, snap in snapshots.items():
                if name == "kline":
                    continue
                if snap.as_of and snap.as_of[:10] > cutoff[:10]:
                    # No historical reconstruction from a latest-only snapshot.
                    snapshots[name] = replace(
                        snap, as_of=None, event_time=None, available_at=None,
                        payload={}, content_hash="", snapshot_id="",
                        quality=DataQuality("missing", 0.0, (name,),
                                            f"快照日期 {snap.as_of} 晚于日线 {cutoff}，排除未来数据"),
                    )
                    raw_frames[name] = None
            # AAII has an independent observation date inside the sentiment payload.
            sent = snapshots["sentiment"]
            aaii_day = (sent.payload.get("aaii") or {}).get("as_of")
            if aaii_day and aaii_day[:10] > cutoff[:10]:
                snapshots["sentiment"] = replace(
                    sent, payload={k: v for k, v in sent.payload.items() if k != "aaii"},
                    content_hash="", snapshot_id="",
                )
        return SnapshotBundle(
            instrument_id=self.instrument_id_for(sym),
            symbol=sym,
            snapshots=snapshots,
            raw_frames=raw_frames,
        )
