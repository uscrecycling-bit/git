"""把 Alpaca 逐笔成交/报价交给大单检测。没有授权逐笔时直接停，不用日线或期权链补。

钥匙只经过 quant_lab.alpaca_data.has_keys() 判断是否存在，异常信息不回传 URL 或密钥。
本模块不下单，也不推送 Discord。
"""
from __future__ import annotations

import os

import pandas as pd
import requests

from quant_lab import alpaca_data as ad

OPTION_TRADES = "https://data.alpaca.markets/v1beta1/options/trades"
OPTION_QUOTES = "https://data.alpaca.markets/v1beta1/options/quotes"
TRADE_COLUMNS = ["timestamp", "symbol", "price", "size", "exchange", "conditions", "trade_id", "asset_class"]
QUOTE_COLUMNS = ["timestamp", "symbol", "bid", "bid_size", "ask", "ask_size"]


def describe_feed(feed: str, realtime_flag: bool | None = None) -> dict:
    """说明请求的 feed。APCA_REALTIME 只影响历史延迟保护，不能证明交易所授权。"""
    name = (feed or "unspecified").lower()
    if name not in {"sip", "iex"}:
        name = "unspecified"
    if realtime_flag is None:
        realtime_flag = os.getenv("APCA_REALTIME") == "1"
    scope = {
        "sip": "consolidated_including_off_exchange",
        "iex": "iex_only_not_consolidated",
        "unspecified": "unspecified_do_not_assume_coverage",
    }[name]
    return {
        "feed": name,
        "scope": scope,
        "realtime_flag": bool(realtime_flag),
        "delay_policy": "no_forced_delay" if realtime_flag else "default_end_minus_16_minutes",
        "entitlement_verified": False,
        "notes": [
            "IEX 不能代替合并 SIP，场外和其它交易所成交会缺失。",
            "APCA_REALTIME=1 只取消大约 16 分钟的历史截止，不证明当前账户有实时权限。",
            "没有逐笔或对应报价时，不用日线、快照、未平仓或链上增量伪造大单。",
        ],
    }


def fetch_stock_tape(symbol: str, start, end=None, feed: str = "sip", session=None) -> dict:
    status = describe_feed(feed)
    empty = _empty(symbol, "stock", status)
    if not ad.has_keys():
        return {**empty, "ok": False, "reason": "missing_alpaca_keys"}
    try:
        trades = ad.trades(symbol, start, end, session=session, feed=feed)
        quotes = ad.quotes(symbol, start, end, session=session, feed=feed)
    except Exception as exc:  # noqa: BLE001 — 只留类型，避免把 URL 或密钥带回
        return {**empty, "ok": False, "reason": "alpaca_request_failed", "error_type": type(exc).__name__}
    return {
        "ok": True, "reason": None, "feed": status, "used_chain_snapshot": False,
        "trades": _from_index(trades, symbol, "stock", True),
        "quotes": _from_index(quotes, symbol, "stock", False),
    }


def fetch_option_tape(symbols: list[str], start, end=None, session=None) -> dict:
    """期权必须同时拿到逐笔和报价。403/空报价都关闭，不回退到期权链。"""
    status = describe_feed("unspecified")
    symbols = [str(symbol).upper() for symbol in symbols if symbol]
    empty = {"ok": False, "trades": pd.DataFrame(columns=TRADE_COLUMNS),
             "quotes": pd.DataFrame(columns=QUOTE_COLUMNS), "feed": status, "used_chain_snapshot": False}
    if not symbols:
        return {**empty, "reason": "no_option_symbols"}
    if not ad.has_keys():
        return {**empty, "reason": "missing_alpaca_keys"}
    params = {"symbols": ",".join(symbols), "start": ad._iso(start),
              "end": ad._iso(end or ad._default_end()), "limit": 10000}
    try:
        trades = _option_rows(OPTION_TRADES, params, "trades", session)
        quotes = _option_rows(OPTION_QUOTES, params, "quotes", session)
    except requests.HTTPError as exc:
        code = exc.response.status_code if exc.response is not None else None
        reason = "option_tape_not_authorized" if code in {401, 403, 404} else "alpaca_request_failed"
        return {**empty, "reason": reason, "status": code}
    except Exception as exc:  # noqa: BLE001
        return {**empty, "reason": "alpaca_request_failed", "error_type": type(exc).__name__}
    trade_frame = _option_frame(trades, True)
    quote_frame = _option_frame(quotes, False)
    if trade_frame.empty or quote_frame.empty:
        return {**empty, "reason": "option_tape_or_quotes_missing", "trades": trade_frame, "quotes": quote_frame}
    return {"ok": True, "reason": None, "trades": trade_frame, "quotes": quote_frame,
            "feed": status, "used_chain_snapshot": False}


def _empty(symbol: str, asset: str, status: dict) -> dict:
    return {
        "trades": pd.DataFrame(columns=TRADE_COLUMNS), "quotes": pd.DataFrame(columns=QUOTE_COLUMNS),
        "feed": status, "used_chain_snapshot": False, "symbol": symbol, "asset_class": asset,
    }


def _from_index(frame: pd.DataFrame, symbol: str, asset: str, trade: bool) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame(columns=TRADE_COLUMNS if trade else QUOTE_COLUMNS)
    out = frame.reset_index()
    first = out.columns[0]
    if first != "timestamp":
        out = out.rename(columns={first: "timestamp"})
    out["symbol"] = symbol
    if trade:
        out["asset_class"] = asset
        if "trade_id" not in out.columns:
            out["trade_id"] = pd.NA
        return out.reindex(columns=TRADE_COLUMNS)
    return out.reindex(columns=QUOTE_COLUMNS)


def _option_rows(url: str, params: dict, key: str, session) -> list[dict]:
    rows = []
    for page in ad._paged(url, params, key, session):
        if isinstance(page, dict):
            for symbol, items in page.items():
                for item in items or []:
                    row = dict(item)
                    row.setdefault("symbol", symbol)
                    rows.append(row)
        elif isinstance(page, list):
            rows.extend(dict(item) for item in page)
    return rows


def _option_frame(rows: list[dict], trade: bool) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=TRADE_COLUMNS if trade else QUOTE_COLUMNS)
    frame = pd.DataFrame(rows)
    rename = {"t": "timestamp", "p": "price", "s": "size", "x": "exchange", "c": "conditions", "i": "trade_id",
              "bp": "bid", "bs": "bid_size", "ap": "ask", "as": "ask_size"}
    frame = frame.rename(columns={key: value for key, value in rename.items() if key in frame.columns})
    if trade:
        frame["asset_class"] = "option"
        return frame.reindex(columns=TRADE_COLUMNS)
    return frame.reindex(columns=QUOTE_COLUMNS)
