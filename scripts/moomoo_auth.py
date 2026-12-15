"""moomoo OpenAPI 一次性授权（用户 2026-12-15：接 moomoo 主力资金流）。

在你自己的电脑上运行（Mac / Windows 都行，只要装了 Python 3）：
    python moomoo_auth.py

它会：
1. 向 moomoo 注册一个本机客户端（OAuth 2.1 + PKCE，没有密码、没有 client secret）；
2. 打开浏览器让你登录 moomoo 并授权——**只勾 quote:read（读行情）**，交易权限一个都不要勾；
3. 接住授权回传，换成 refresh token；
4. 用 NVDA 试取 5 天资金流，确认你的账户有美股资金流权限；
5. 在屏幕上显示两行：MOOMOO_CLIENT_ID 和 MOOMOO_REFRESH_TOKEN。
   请你自己把这两个值填进 GitHub 仓库 Settings → Secrets and variables → Actions（不要发到聊天里）。

refresh token 最长约 30 天，到期前系统会提醒你重新运行本程序。只用 Python 标准库，不用另外安装东西。
不构成投资建议；本程序只读行情，不碰交易。
"""
from __future__ import annotations

import base64
import hashlib
import http.server
import json
import secrets
import sys
import threading
import time
import urllib.parse
import urllib.request
import webbrowser

BASE = "https://webapi.moomoo.com"
PORT = 60355
REDIRECT = f"http://localhost:{PORT}/callback"


def _post(path: str, data: dict, form: bool = False) -> dict:
    if form:
        body, ctype = urllib.parse.urlencode(data).encode(), "application/x-www-form-urlencoded"
    else:
        body, ctype = json.dumps(data).encode(), "application/json"
    req = urllib.request.Request(BASE + path, data=body, headers={"Content-Type": ctype}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


def _get(path: str, token: str, params: dict) -> dict:
    url = BASE + path + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


def register() -> str:
    r = _post("/oauth2/register", {
        "client_name": "SQRC research (read-only quotes)",
        "redirect_uris": [REDIRECT],
        "token_endpoint_auth_method": "none",
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
    })
    cid = r.get("client_id") or (r.get("data") or {}).get("client_id")
    if not cid:
        raise SystemExit(f"注册客户端失败：{json.dumps(r, ensure_ascii=False)[:300]}")
    return cid


def pkce() -> tuple[str, str]:
    verifier = base64.urlsafe_b64encode(secrets.token_bytes(48)).rstrip(b"=").decode()
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    return verifier, challenge


def wait_for_code(state: str, timeout: int = 300) -> str:
    got: dict = {}

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            got.update({k: v[0] for k, v in q.items()})
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write("<h2>授权完成，可以关掉这个页面，回到终端。</h2>".encode())

        def log_message(self, *a):  # 不打印请求（里面有授权码）
            pass

    srv = http.server.HTTPServer(("127.0.0.1", PORT), H)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    t0 = time.time()
    while "code" not in got and "error" not in got and time.time() - t0 < timeout:
        time.sleep(0.3)
    srv.shutdown()
    if "error" in got:
        raise SystemExit(f"授权被拒绝或出错：{got.get('error')} {got.get('error_description', '')}")
    if "code" not in got:
        raise SystemExit("5 分钟内没有完成授权，请重新运行。")
    if got.get("state") != state:
        raise SystemExit("state 不一致，可能不是本次授权的回传，已停止。")
    return got["code"]


def main() -> int:
    print("1/4 注册本机客户端……")
    cid = register()
    verifier, challenge = pkce()
    state = secrets.token_urlsafe(16)
    url = BASE + "/oauth2/authorize/confirm?" + urllib.parse.urlencode({
        "client_id": cid, "code_challenge": challenge, "code_challenge_method": "S256",
        "redirect_uri": REDIRECT, "response_type": "code", "state": state})
    print("2/4 正在打开浏览器。请登录 moomoo，权限只勾 quote:read（读行情），然后确认。")
    print("    如果浏览器没自动打开，把下面这个网址复制到浏览器：\n    " + url)
    webbrowser.open(url)
    code = wait_for_code(state)
    print("3/4 换取令牌……")
    tok = _post("/oauth2/token", {"grant_type": "authorization_code", "code": code, "client_id": cid,
                                  "redirect_uri": REDIRECT, "code_verifier": verifier}, form=True)
    tok = tok.get("data", tok)
    access, refresh = tok.get("access_token"), tok.get("refresh_token")
    if not access or not refresh:
        raise SystemExit(f"没拿到令牌：{json.dumps({k: v for k, v in tok.items() if 'token' not in k}, ensure_ascii=False)[:300]}")
    scope = tok.get("scope", "")
    if "trade" in scope:
        print(f"⚠️ 注意：授权里包含交易权限（{scope}）。我们只需要 quote:read，建议重新运行、只勾读行情。")
    print("4/4 试取 NVDA 最近 5 天资金流……")
    try:
        r = _get("/api/v1.0/quote/US.NVDA/capital-flow/history", access, {"period_type": "DAY", "count": 5})
        rows = ((r.get("data") or {}).get("flow_list")) or []
        if rows:
            for x in rows:
                d = time.strftime("%Y-%m-%d", time.gmtime(x["capital_flow_item_time"] / 1000))
                print(f"    {d}  主力净流入 {x.get('main_in_flow', 0) / 1e6:+,.0f} 百万美元")
            print("    ✅ 美股资金流可以取到。")
        else:
            print(f"    ⚠️ 没取到数据（返回码 {r.get('code')} {r.get('message', '')}），可能要开通美股行情权限。令牌照样有效。")
    except Exception as e:  # noqa: BLE001
        print(f"    ⚠️ 试取失败：{type(e).__name__}。令牌照样有效，先存起来。")
    print("\n请把下面两个值填进 GitHub 仓库 Secrets（Settings → Secrets and variables → Actions → New repository secret）：")
    print(f"  名字 MOOMOO_CLIENT_ID      值 {cid}")
    print(f"  名字 MOOMOO_REFRESH_TOKEN  值 {refresh}")
    print("\n不要把它们发到聊天或别处。填好后告诉 Claude：“moomoo 好了”。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
