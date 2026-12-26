"""Trusted-device-only OAuth callback helper; never invoked by the bot/service."""
from __future__ import annotations
import argparse, secrets, webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse, parse_qs
from apps.sqrc_quant_bot.schwab import LocalOAuth, SchwabConfig, TokenStore
class CallbackError(RuntimeError): pass
def collect_code(callback_url, *, opener=webbrowser.open, server_factory=HTTPServer, timeout=180):
    target=urlparse(callback_url)
    if target.scheme not in {"http","https"} or target.hostname not in {"127.0.0.1","localhost","::1"}:
        raise CallbackError("callback_must_be_loopback")
    if not target.port: raise CallbackError("callback_port_required")
    state=secrets.token_urlsafe(32); result={}
    expected=(target.scheme,target.hostname,target.port,target.path or "/")
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            got=urlparse(self.path)
            if (self.server.expected[0],self.server.expected[1],self.server.expected[2],got.path)!=(expected[0],expected[1],expected[2],expected[3]):
                self.send_error(404); return
            q=parse_qs(got.query)
            if q.get("state",[""])[0]!=state:
                self.send_error(400,"Invalid state"); return
            code=q.get("code",[""])[0]
            if not code: self.send_error(400,"Missing authorization code"); return
            result["code"]=code
            self.send_response(200); self.end_headers(); self.wfile.write(b"Authorization received. You may close this page.")
        def log_message(self,*args): pass
    server=server_factory((target.hostname,target.port),Handler)
    server.expected=expected; server.timeout=timeout
    try:
        server.handle_request()
        return result.get("code")
    finally: server.server_close()
def main():
    p=argparse.ArgumentParser(); p.add_argument("--callback-url",required=True); p.add_argument("--code",help="paste code from callback when listener mode is unavailable"); p.add_argument("--token-path",required=True)
    a=p.parse_args(); cfg=SchwabConfig.from_env()
    if not cfg.ready(): raise SystemExit("Schwab is disabled or unconfigured")
    if a.callback_url!=cfg.callback_url: raise SystemExit("callback URL must exactly match SCHWAB_CALLBACK_URL")
    code=a.code or collect_code(a.callback_url)
    if not code: raise SystemExit("authorization code not received")
    # Exchange implementation is deliberately not invoked without an injected trusted transport.
    raise SystemExit("BLOCKED: configure and review an HTTPS token transport before exchange; no credentials were sent")
if __name__=="__main__": main()
