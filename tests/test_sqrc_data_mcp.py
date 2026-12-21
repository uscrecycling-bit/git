"""Tests for the authenticated read-only SQRC data MCP foundation."""
import json
import threading
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer

import pytest

from apps.sqrc_data_mcp.server import AccessControl, DataTools, make_handler

def test_access_control_agent_identity_revocation_and_rate_limit():
    now=[0.0]
    access=AccessControl({"secret-a":"muse","secret-b":"codex"},limit=1,window=10,clock=lambda:now[0])
    assert access.authorize("secret-a")=="muse"
    assert access.authorize("secret-a") is None
    assert access.authorize("secret-b")=="codex"
    access.revoke("secret-b")
    assert access.authorize("secret-b") is None

def test_tool_list_and_bad_auth_fail_closed():
    class Reader: pass
    server=ThreadingHTTPServer(("127.0.0.1",0),make_handler(DataTools(Reader()),AccessControl({"ok":"agent"})))
    worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
    try:
        c=HTTPConnection("127.0.0.1",server.server_port)
        c.request("POST","/mcp",json.dumps({"jsonrpc":"2.0","id":1,"method":"tools/list"}),{"Content-Type":"application/json","Authorization":"Bearer bad"})
        response=c.getresponse(); assert response.status==401; response.read(); c.close()
        c=HTTPConnection("127.0.0.1",server.server_port)
        c.request("POST","/mcp",json.dumps({"jsonrpc":"2.0","id":2,"method":"tools/list"}),{"Content-Type":"application/json","Authorization":"Bearer ok"})
        response=c.getresponse(); payload=json.loads(response.read());c.close()
        assert response.status==200
        assert {x["name"] for x in payload["result"]["tools"]}=={"quote","ohlcv","option_chain","data_status","flow","fundamentals","market_context"}
    finally:
        server.shutdown();server.server_close();worker.join()

def test_unsupported_sources_explicitly_unavailable():
    class Reader: pass
    result=DataTools(Reader()).call("option_chain",{"ticker":"SPY"})
    assert result["quality"]=="unavailable"
    assert result["license_flags"]==["default_denied"]

def test_tool_rejects_arbitrary_args_and_unsafe_limit():
    class Reader: pass
    tools=DataTools(Reader())
    with pytest.raises(ValueError): tools.call("../shell",{"ticker":"SPY"})
    with pytest.raises(ValueError): tools.call("ohlcv",{"ticker":"SPY","limit":999999})
