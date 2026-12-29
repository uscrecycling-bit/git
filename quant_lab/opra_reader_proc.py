"""OPRA 收数据小进程。

看盘主进程里算画面、轮询、写盘的线程会抢同一把解释器锁；收报价的线程每收一帧都要重新排队，
高峰时一秒只收得到几十帧，随后被 Alpaca 断开并漏单。这里把“只负责收”的循环放进独立进程，
主进程一次拿一批，排一次队。只转发，不解析方向、不写盘、不打印任何钥匙。

协议（stdin / stdout，4 字节大端长度 + 1 字节类型 + 内容）：
  进 S=发送给 Alpaca  P=ping      出 F=一批原始帧（msgpack 列表） O=已连接 E=错误类型名
stdin 关闭（主进程退出）时子进程自己退出。
"""
from __future__ import annotations

import os
import queue
import struct
import subprocess
import sys
import threading
import time

BATCH_S = 0.05
BATCH_FRAMES = 4000
CONNECT_TIMEOUT_S = 40.0
HEAD = struct.Struct(">IB")
MAX_WAITING_BATCHES = 400


def write_msg(stream, kind: bytes, body: bytes = b"") -> None:
    stream.write(HEAD.pack(len(body), kind[0]) + body)
    stream.flush()


def _exact(stream, n: int) -> bytes:
    out = b""
    while len(out) < n:
        part = stream.read(n - len(out))
        if not part:
            raise EOFError
        out += part
    return out


def read_msg(stream) -> tuple[bytes, bytes]:
    size, kind = HEAD.unpack(_exact(stream, HEAD.size))
    return bytes([kind]), _exact(stream, size) if size else b""


class ReaderTimeout(TimeoutError):
    pass


class ProxyWS:
    """和 websocket-client 一样用（recv / send_binary / ping / close），真正的连接在子进程里。

    recv() 返回一批原始帧（list[bytes]）。积压超过上限时报错重连，不悄悄丢单。
    """

    def __init__(self, url: str, timeout: float = 30.0):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = dict(os.environ, PYTHONPATH=root + os.pathsep + os.environ.get("PYTHONPATH", ""))
        for name in list(env):  # 钥匙只在登录那一帧里经管道传过去，不留在子进程环境里
            if name.startswith("APCA_"):
                env.pop(name)
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.timeout = timeout
        self._lock = threading.Lock()
        self._batches: queue.Queue = queue.Queue(MAX_WAITING_BATCHES)
        self._error = ""
        self._proc = subprocess.Popen([sys.executable, "-m", "quant_lab.opra_reader_proc", url], stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env, cwd=root, creationflags=flags)
        self._ready = threading.Event()
        threading.Thread(target=self._pump, name="opra-reader-pump", daemon=True).start()
        if not self._ready.wait(CONNECT_TIMEOUT_S) or self._error:
            error = self._error or "ConnectTimeout"
            self.close()
            raise ConnectionError(error)

    def _pump(self) -> None:
        import msgpack

        try:
            while True:
                kind, body = read_msg(self._proc.stdout)
                if kind == b"F":
                    self._batches.put_nowait(msgpack.unpackb(body, raw=False))
                elif kind == b"O":
                    self._ready.set()
                elif kind == b"E":
                    self._error = body.decode("utf-8", "replace")[:80]
                    break
        except queue.Full:
            self._error = "reader_backlog"
        except Exception:  # noqa: BLE001 - 管道断开就是连接断开
            self._error = self._error or "reader_exited"
        self._ready.set()

    def recv(self) -> list[bytes]:
        end = time.monotonic() + self.timeout
        while True:
            try:
                return self._batches.get(timeout=0.25)
            except queue.Empty:
                if self._error:
                    raise ConnectionError(self._error) from None
                if time.monotonic() >= end:
                    raise ReaderTimeout("no_data") from None

    def _send(self, kind: bytes, body: bytes = b"") -> None:
        if self._error:
            raise ConnectionError(self._error)
        with self._lock:
            write_msg(self._proc.stdin, kind, body)

    def send_binary(self, body: bytes) -> None:
        self._send(b"S", body)

    def ping(self) -> None:
        self._send(b"P")

    def close(self) -> None:
        self._error = self._error or "closed"
        proc = self._proc
        try:
            proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def main(url: str) -> int:
    import msgpack
    import websocket

    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    out_lock = threading.Lock()

    def out(kind: bytes, body: bytes = b"") -> None:
        with out_lock:
            write_msg(stdout, kind, body)

    try:
        ws = websocket.create_connection(url, header=["Content-Type: application/msgpack"], timeout=30)
    except Exception as exc:  # noqa: BLE001 - 只回传错误类型
        out(b"E", type(exc).__name__.encode())
        return 1
    out(b"O")

    def control() -> None:
        try:
            while True:
                kind, body = read_msg(stdin)
                if kind == b"S":
                    ws.send_binary(body)
                elif kind == b"P":
                    ws.ping()
        except Exception:  # noqa: BLE001 - 主进程关了，跟着退出
            os._exit(0)

    threading.Thread(target=control, daemon=True).start()
    frames: list[bytes] = []
    gate = threading.Condition()

    def sender() -> None:
        nonlocal frames
        while True:
            with gate:
                while not frames:
                    gate.wait()
            time.sleep(BATCH_S)
            with gate:
                batch, frames = frames, []
            for i in range(0, len(batch), BATCH_FRAMES):
                try:
                    out(b"F", msgpack.packb(batch[i:i + BATCH_FRAMES], use_bin_type=True))
                except OSError:
                    os._exit(0)

    threading.Thread(target=sender, daemon=True).start()
    while True:
        try:
            raw = ws.recv()
            if raw in ("", b"") and not ws.connected:
                raise ConnectionError
        except websocket.WebSocketTimeoutException:
            continue  # 主进程自己会按超时发 ping
        except Exception as exc:  # noqa: BLE001
            time.sleep(BATCH_S * 3)
            out(b"E", type(exc).__name__.encode())
            return 1
        if isinstance(raw, str):
            raw = raw.encode("utf-8")
        with gate:
            frames.append(raw)
            gate.notify()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
