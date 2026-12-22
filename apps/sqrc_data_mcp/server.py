"""Minimal authenticated read-only JSON-RPC/Streamable-HTTP foundation for SQRC data.

This module deliberately exposes repository data only. It does not expose bot
control, filesystem paths, network fetches, credentials, or trading operations.
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable

from apps.sqrc_quant_bot.data import RepositoryReader, normalize_symbol

TOOLS = {
    "quote": {"ticker": "string"},
    "ohlcv": {"ticker": "string", "limit": "integer"},
    "option_chain": {"ticker": "string"},
    "data_status": {"ticker": "string"},
    "flow": {"ticker": "string"},
    "fundamentals": {"ticker": "string"},
    "market_context": {"ticker": "string"},
}

class AccessControl:
    """Independent bearer tokens; only SHA-256 digests are retained in process."""
    def __init__(self, tokens: dict[str, str], *, revoked: set[str] | None = None,
                 limit: int = 60, window: int = 60, clock: Callable[[], float] = time.monotonic):
        self._tokens = {hashlib.sha256(k.encode()).hexdigest(): v for k, v in tokens.items() if k}
        self._revoked = {hashlib.sha256(k.encode()).hexdigest() for k in (revoked or set())}
        self.limit, self.window, self.clock = limit, window, clock
        self._hits: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def authorize(self, token: str) -> str | None:
        digest = hashlib.sha256(str(token).encode()).hexdigest()
        with self._lock:
            agent = self._tokens.get(digest)
            if agent is None or digest in self._revoked:
                return None
            now = self.clock()
            hits = [stamp for stamp in self._hits.get(digest, []) if now - stamp < self.window]
            if len(hits) >= self.limit:
                self._hits[digest] = hits
                return None
            hits.append(now)
            self._hits[digest] = hits
            return agent

    def revoke(self, token: str) -> None:
        digest = hashlib.sha256(str(token).encode()).hexdigest()
        with self._lock:
            self._revoked.add(digest)

class DataTools:
    def __init__(self, reader: RepositoryReader):
        self.reader = reader

    def call(self, name: str, args: dict) -> dict:
        if name not in TOOLS or not isinstance(args, dict):
            raise ValueError("tool_or_arguments_invalid")
        allowed = set(TOOLS[name])
        if set(args) - allowed:
            raise ValueError("unexpected_tool_argument")
        ticker = normalize_symbol(args.get("ticker", "SPY"))
        # Validate caller-controlled limits before touching any data provider.
        limit = args.get("limit", 20) if name == "ohlcv" else None
        if name == "ohlcv" and (not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 500):
            raise ValueError("limit_must_be_1_to_500")
        if name == "option_chain":
            return self._unavailable(ticker, "option_chain", "license_and_provider_validation_pending")
        if name == "fundamentals":
            return self._unavailable(ticker, "fundamentals", "point_in_time_provider_not_configured")
        if name == "market_context":
            return self._unavailable(ticker, "market_context", "not_implemented_in_data_mcp_v1")
        dataset = self.reader.flow(ticker) if name == "flow" else self.reader.history(ticker)
        if dataset.frame is None:
            return {"ticker": ticker, "source": dataset.source, "as_of": dataset.as_of,
                    "received_at": None, "session": None, "delay": None,
                    "coverage": 0, "quality": dataset.status, "detail": dataset.detail,
                    "license_flags": ["repository_snapshot", "verify_upstream_terms"],
                    "data": None}
        frame = dataset.frame
        if name == "quote":
            row = frame.iloc[-1]
            data = {str(k): (None if v != v else v.item() if hasattr(v, "item") else v)
                    for k, v in row.to_dict().items()}
        elif name == "ohlcv":
            data = frame.tail(limit).to_dict(orient="records")
            data = json.loads(json.dumps(data, default=str, allow_nan=False))
        else:
            data = frame.tail(1).to_dict(orient="records")[0]
            data = json.loads(json.dumps(data, default=str, allow_nan=False))
        return {"ticker": ticker, "source": dataset.source, "as_of": dataset.as_of,
                "received_at": None, "session": dataset.as_of, "delay": "daily_snapshot",
                "coverage": len(frame), "quality": dataset.status, "detail": dataset.detail,
                "license_flags": ["repository_snapshot", "verify_upstream_terms",
                                  "not_for_third_party_redistribution"],
                "schema_version": "sqrc-data-1", "snapshot_id": f"{dataset.source}:{ticker}:{dataset.as_of}",
                "data": data}

    @staticmethod
    def _unavailable(ticker: str, source: str, reason: str) -> dict:
        return {"ticker": ticker, "source": source, "as_of": None, "received_at": None,
                "session": None, "delay": None, "coverage": 0, "quality": "unavailable",
                "detail": reason, "license_flags": ["default_denied"], "data": None}

def make_handler(tools: DataTools, access: AccessControl):
    """Stateless MCP Streamable HTTP transport (current protocol 2026-07-28)."""
    version="2026-07-28"
    class Handler(BaseHTTPRequestHandler):
        server_version="SQRCDataMCP/1"
        def log_message(self,fmt,*args): return
        def send(self,status,payload):
            raw=json.dumps(payload,ensure_ascii=False,allow_nan=False).encode()
            self.send_response(status); self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(raw))); self.end_headers(); self.wfile.write(raw)
        def do_POST(self):
            if self.path!="/mcp": return self.send(404,{"error":"not_found"})
            auth=self.headers.get("Authorization","")
            if not auth.startswith("Bearer ") or not access.authorize(auth[7:]):
                return self.send(401,{"error":"unauthorized_or_rate_limited"})
            try:
                size=int(self.headers.get("Content-Length","0"))
                if not 0<size<=65536: raise ValueError("request_size_invalid")
                req=json.loads(self.rfile.read(size))
                if not isinstance(req,dict) or req.get("jsonrpc")!="2.0": raise ValueError("jsonrpc_invalid")
                method=req.get("method"); meta=(req.get("params") or {}).get("_meta",{})
                body_version=meta.get("io.modelcontextprotocol/protocolVersion")
                header_version=self.headers.get("MCP-Protocol-Version")
                if body_version!=version or header_version!=body_version:
                    return self.send(400,{"jsonrpc":"2.0","id":req.get("id"),"error":{"code":-32002,"message":"UnsupportedProtocolVersionError","data":{"supported":["2026-07-28"]}}})
                if self.headers.get("Mcp-Method")!=method:
                    raise ValueError("method_header_body_mismatch")
                name=(req.get("params") or {}).get("name")
                if method=="tools/call" and self.headers.get("Mcp-Name")!=name:
                    raise ValueError("name_header_body_mismatch")
                if method=="server/discover":
                    result={"protocolVersions":[version],"capabilities":{"tools":{}},
                            "serverInfo":{"name":"sqrc-data-readonly","version":"1"}}
                elif method=="tools/list":
                    result={"tools":[{"name":n,"description":"Read-only SQRC data; missing/unlicensed inputs are explicit.",
                      "inputSchema":{"type":"object","properties":{k:{"type":v} for k,v in spec.items()},
                      "required":["ticker"],"additionalProperties":False}} for n,spec in TOOLS.items()]}
                elif method=="tools/call":
                    args=(req.get("params") or {}).get("arguments") or {}
                    if name=="ohlcv" and "limit" not in args: args["limit"]=20
                    data=tools.call(name,args)
                    result={"content":[{"type":"text","text":json.dumps(data,ensure_ascii=False,allow_nan=False)}],
                            "structuredContent":data,"isError":False}
                else: raise ValueError("method_not_supported")
                self.send(200,{"jsonrpc":"2.0","id":req.get("id"),"result":result})
            except (ValueError,TypeError,json.JSONDecodeError) as exc:
                self.send(400,{"jsonrpc":"2.0","id":None,"error":{"code":-32602,"message":str(exc)}})
            except Exception:
                # Return a bounded error instead of dropping the HTTP connection or exposing internals.
                self.send(500,{"jsonrpc":"2.0","id":None,"error":{"code":-32603,"message":"internal_error"}})
        def do_GET(self):
            self.send(405,{"error":"stateless_server_no_get_stream"})
        def do_DELETE(self):
            self.send(405,{"error":"stateless_server_no_session"})
    return Handler
