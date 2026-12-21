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
        ticker = normalize_symbol(args.get("ticker", "SPY"))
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
            limit = args.get("limit", 20)
            if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 500:
                raise ValueError("limit_must_be_1_to_500")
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
    sessions = {}
    lock = threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        server_version = "SQRCDataMCP/1"
        def log_message(self, fmt, *args): return
        def auth(self):
            value=self.headers.get("Authorization","")
            return access.authorize(value[7:]) if value.startswith("Bearer ") else None
        def send(self,status,payload,ctype="application/json",sid=None):
            raw=json.dumps(payload,ensure_ascii=False,allow_nan=False).encode()
            self.send_response(status); self.send_header("Content-Type",ctype)
            self.send_header("Content-Length",str(len(raw)))
            if sid: self.send_header("MCP-Session-Id",sid)
            self.end_headers(); self.wfile.write(raw)
        def do_GET(self):
            agent=self.auth(); sid=self.headers.get("MCP-Session-Id","")
            with lock: valid=sessions.get(sid)==agent
            if not agent or not valid: return self.send(401,{"error":"unauthorized_or_invalid_session"})
            if "text/event-stream" not in self.headers.get("Accept",""): return self.send(406,{"error":"accept_must_include_text_event_stream"})
            raw=b'event: message\\ndata: {"jsonrpc":"2.0","method":"notifications/ready"}\\n\\n'
            self.send_response(200); self.send_header("Content-Type","text/event-stream"); self.send_header("Cache-Control","no-cache")
            self.send_header("Content-Length",str(len(raw))); self.end_headers(); self.wfile.write(raw)
        def do_DELETE(self):
            agent=self.auth(); sid=self.headers.get("MCP-Session-Id","")
            with lock:
                if not agent or sessions.get(sid)!=agent: return self.send(401,{"error":"unauthorized_or_invalid_session"})
                sessions.pop(sid,None)
            self.send(200,{})
        def do_POST(self):
            if self.path!="/mcp": return self.send(404,{"error":"not_found"})
            agent=self.auth()
            if not agent: return self.send(401,{"error":"unauthorized_or_rate_limited"})
            sid=self.headers.get("MCP-Session-Id","")
            try:
                size=int(self.headers.get("Content-Length","0"))
                if not 0<size<=65536: raise ValueError("request_size_invalid")
                req=json.loads(self.rfile.read(size))
                if not isinstance(req,dict) or req.get("jsonrpc")!="2.0": raise ValueError("jsonrpc_invalid")
                method,params=req.get("method"),req.get("params") or {}
                if method=="initialize":
                    sid=secrets.token_urlsafe(24)
                    with lock: sessions[sid]=agent
                    result={"protocolVersion":"2025-03-26","capabilities":{"tools":{}},"serverInfo":{"name":"sqrc-data-readonly","version":"1"}}
                else:
                    with lock: valid=sessions.get(sid)==agent
                    if not valid: return self.send(400,{"error":"session_required"})
                    if method=="notifications/initialized": return self.send(202,{},sid=sid)
                    if method=="tools/list":
                        result={"tools":[{"name":n,"description":"Read-only SQRC data; missing inputs explicit.",
                          "inputSchema":{"type":"object","properties":{k:{"type":v} for k,v in spec.items()},
                          "required":["ticker"],"additionalProperties":False}} for n,spec in TOOLS.items()]}
                    elif method=="tools/call":
                        name=params.get("name"); args=params.get("arguments") or {}
                        if name=="ohlcv" and "limit" not in args: args["limit"]=20
                        data=tools.call(name,args)
                        result={"content":[{"type":"text","text":json.dumps(data,ensure_ascii=False,allow_nan=False)}],"structuredContent":data,"isError":False}
                    else: raise ValueError("method_not_supported")
                payload={"jsonrpc":"2.0","id":req.get("id"),"result":result}
                if "text/event-stream" in self.headers.get("Accept",""):
                    raw=("event: message\\ndata: "+json.dumps(payload,ensure_ascii=False)+"\\n\\n").encode()
                    self.send_response(200); self.send_header("Content-Type","text/event-stream"); self.send_header("MCP-Session-Id",sid)
                    self.send_header("Content-Length",str(len(raw))); self.end_headers(); self.wfile.write(raw); return
                self.send(200,payload,sid=sid)
            except (ValueError,TypeError,json.JSONDecodeError) as exc:
                self.send(400,{"jsonrpc":"2.0","id":None,"error":{"code":-32602,"message":str(exc)}})
    return Handler
