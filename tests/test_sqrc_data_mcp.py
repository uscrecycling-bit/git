"""MCP 2026-07-28 HTTP contract and data safety tests."""
import json, threading
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import pytest
from apps.sqrc_data_mcp.server import AccessControl,DataTools,make_handler

V="2026-07-28"
def post(server,token,method,params=None,headers_extra=None):
    c=HTTPConnection("127.0.0.1",server.server_port)
    body={"jsonrpc":"2.0","id":1,"method":method,"params":{"_meta":{"io.modelcontextprotocol/protocolVersion":V},**(params or {})}}
    h={"Authorization":"Bearer "+token,"Content-Type":"application/json","Accept":"application/json, text/event-stream","MCP-Protocol-Version":V,"Mcp-Method":method}
    if method=="tools/call": h["Mcp-Name"]=body["params"].get("name","")
    h.update(headers_extra or {})
    c.request("POST","/mcp",json.dumps(body),h);r=c.getresponse();raw=r.read();c.close()
    return r.status,json.loads(raw) if raw else {}
def test_stateless_discover_list_call_and_route_headers():
    class Reader: pass
    server=ThreadingHTTPServer(("127.0.0.1",0),make_handler(DataTools(Reader()),AccessControl({"a":"muse"})))
    t=threading.Thread(target=server.serve_forever,daemon=True);t.start()
    try:
        s,p=post(server,"a","server/discover");assert s==200 and p["result"]["protocolVersions"]==[V]
        s,p=post(server,"a","tools/list");assert s==200 and len(p["result"]["tools"])==7
        s,p=post(server,"a","tools/call",{"name":"option_chain","arguments":{"ticker":"SPY"}})
        assert s==200 and p["result"]["structuredContent"]["quality"]=="unavailable"
        s,p=post(server,"a","tools/list",headers_extra={"Mcp-Method":"tools/call"});assert s==400
    finally: server.shutdown();server.server_close();t.join()
def test_version_header_body_mismatch_and_auth_fail_closed():
    class Reader: pass
    server=ThreadingHTTPServer(("127.0.0.1",0),make_handler(DataTools(Reader()),AccessControl({"a":"muse","b":"codex"},limit=5)))
    t=threading.Thread(target=server.serve_forever,daemon=True);t.start()
    try:
        s,_=post(server,"bad","tools/list");assert s==401
        s,_=post(server,"a","tools/list",headers_extra={"MCP-Protocol-Version":"2025-03-26"});assert s==400
        s,_=post(server,"b","server/discover");assert s==200
        s,_=post(server,"a","tools/call",{"name":"ohlcv","arguments":{"ticker":"SPY","limit":1000}});assert s==400
    finally: server.shutdown();server.server_close();t.join()
def test_revoke_and_rate_limit():
    now=[0.]
    a=AccessControl({"a":"muse"},limit=1,window=60,clock=lambda:now[0])
    assert a.authorize("a")=="muse";assert a.authorize("a") is None;a.revoke("a");assert a.authorize("a") is None
def test_unavailable_tools_are_explicit_and_default_denied():
    class Reader: pass
    tools=DataTools(Reader())
    for name in ("option_chain","fundamentals","market_context"):
        r=tools.call(name,{"ticker":"SPY"});assert r["quality"]=="unavailable" and "default_denied" in r["license_flags"]

def test_invalid_ohlcv_limit_is_rejected_before_provider_access():
    class Reader:
        called = False
        def history(self, ticker):
            self.called = True
            raise AssertionError("invalid request must not touch data provider")
    reader=Reader()
    with pytest.raises(ValueError, match="limit_must_be_1_to_500"):
        DataTools(reader).call("ohlcv", {"ticker":"SPY","limit":1000})
    assert reader.called is False
