"""收数据小进程：高负载下不漏、断线说得出原因、主进程走了不留孤儿。"""
import base64
import hashlib
import socket
import struct
import threading
import time

import msgpack
import pytest

pytest.importorskip("websocket")

from quant_lab import opra_live_stream as ols
from quant_lab.opra_reader_proc import ProxyWS
from quant_lab.quote_slot_allocator import QuoteSlotAllocator


def frame(obj) -> bytes:
    body = msgpack.packb(obj)
    head = bytes([0x82, len(body)]) if len(body) < 126 else bytes([0x82, 126]) + struct.pack(">H", len(body))
    return head + body


class Server:
    """最小的本机 websocket：登录、订阅，然后尽快发 n 条。"""

    def __init__(self, n=0, auth=None, close_after=False):
        self.n, self.auth, self.close_after = n, auth or {"T": "success"}, close_after
        self.sock = socket.create_server(("127.0.0.1", 0))
        self.url = f"ws://127.0.0.1:{self.sock.getsockname()[1]}"
        self.client_gone = threading.Event()
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        c, _ = self.sock.accept()
        head = b""
        while b"\r\n\r\n" not in head:
            head += c.recv(4096)
        key = [x.split(b": ")[1] for x in head.split(b"\r\n") if x.lower().startswith(b"sec-websocket-key")][0]
        ok = base64.b64encode(hashlib.sha1(key + b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11").digest())
        c.sendall(b"HTTP/1.1 101 X\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " + ok + b"\r\n\r\n")
        c.sendall(frame([{"T": "success"}]))
        c.recv(4096)
        c.sendall(frame([self.auth]))
        try:
            c.recv(4096)
            # 订阅确认和第一笔成交紧挨着到：不能丢第一笔
            c.sendall(frame([{"T": "subscription"}]) + b"".join(frame([trade(i)]) for i in range(min(self.n, 5))))
            # 整块发出：服务器线程和忙线程同在测试进程里，一条条发会被测试自己拖慢，量的就不是收数据了
            c.sendall(b"".join(frame([trade(i)]) for i in range(5, self.n)))
            if self.close_after:
                c.close()
                return
            while c.recv(4096):
                pass
        except OSError:
            pass
        self.client_gone.set()


def trade(i):
    return {"T": "t", "S": "QQQ270115C00680000", "p": 5.0, "s": 1, "t": 1_798_000_000_000_000_000 + i, "i": i, "c": "I", "x": "C"}


def wait(check, seconds=20):
    end = time.time() + seconds
    while time.time() < end:
        if check():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("APCA_API_KEY_ID", "test-key")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "test-secret")
    monkeypatch.setenv("OPRA_READER_PROCESS", "1")


def stream(monkeypatch, server, got, status=None):
    monkeypatch.setattr(ols, "OPRA_URL", server.url)
    return ols.OpraLiveStream(QuoteSlotAllocator(), on_trade=lambda t: got.append(t["trade_id"]),
                              on_status=(lambda *a: status.append(a)) if status is not None else None)


def test_every_trade_arrives_in_order_while_other_threads_are_busy(monkeypatch):
    server, got, stop = Server(n=6000), [], threading.Event()

    def burn():
        while not stop.is_set():
            sum(i * i for i in range(2000))
    for _ in range(3):
        threading.Thread(target=burn, daemon=True).start()
    s = stream(monkeypatch, server, got)
    began = time.time()
    s.start()
    try:
        # 旧方式在同样环境里每秒只收得到约一百条，6000 条要一分钟左右
        assert wait(lambda: len(got) >= 6000, 25), (len(got), s.last_error)
    finally:
        stop.set()
        s.stop()
    assert got == [str(i) for i in range(6000)] and time.time() - began < 25


def test_alpaca_error_code_is_shown(monkeypatch):
    server, status = Server(auth={"T": "error", "code": 406, "msg": "connection limit exceeded"}), []
    s = stream(monkeypatch, server, [], status)
    s.start()
    try:
        assert wait(lambda: any(d == "opra_error_406" for _, d in status))
    finally:
        s.stop()


def test_disconnect_is_reported_after_delivered_trades(monkeypatch):
    server, got, status = Server(n=50, close_after=True), [], []
    s = stream(monkeypatch, server, got, status)
    s.start()
    try:
        assert wait(lambda: any(k == "disconnected" for k, _ in status))
    finally:
        s.stop()
    assert len(got) == 50


def test_closing_ends_child_and_socket():
    server = Server()
    ws = ProxyWS(server.url)
    assert ols._unpack(ws.recv()) == [{"T": "success"}]
    ws.send_binary(b"x")
    ws.send_binary(b"y")
    ws.close()
    assert ws._proc.poll() is not None and server.client_gone.wait(5)


def test_child_environment_has_no_keys(monkeypatch):
    import quant_lab.opra_reader_proc as rp
    seen = {}

    def popen(args, **kw):
        seen.update(kw, args=args)
        raise OSError("stop here")
    monkeypatch.setattr(rp.subprocess, "Popen", popen)
    with pytest.raises(OSError):
        ProxyWS("ws://127.0.0.1:1")
    assert not [k for k in seen["env"] if k.startswith("APCA_")]
    assert "test-secret" not in " ".join(seen["args"])


def test_no_server_fails_fast_with_reason():
    with socket.create_server(("127.0.0.1", 0)) as s:
        port = s.getsockname()[1]
    with pytest.raises(ConnectionError, match="ConnectionRefusedError"):
        ProxyWS(f"ws://127.0.0.1:{port}")
