"""Ethernet transports for the DPP3 (TCP or UDP, port 3141 by default).

Both transports expose one call, `transact(request, expected_len, timeout)`, which sends a request
and returns exactly `expected_len` bytes of response.  Large responses (MCA, scope) arrive in
several TCP segments or UDP datagrams; the transport keeps reading until all bytes are in.
"""
from __future__ import annotations

import socket
import threading
import time

from .protocol import DEFAULT_PORT


class TransportError(IOError):
    pass


class _Base:
    def __init__(self, host: str, port: int = DEFAULT_PORT, timeout: float = 1.0):
        self.host, self.port, self.timeout = host, port, timeout
        self.sock: socket.socket | None = None
        self.lock = threading.RLock()

    @property
    def connected(self) -> bool:
        return self.sock is not None

    def close(self):
        with self.lock:
            if self.sock:
                try:
                    self.sock.close()
                finally:
                    self.sock = None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *exc):
        self.close()


class TcpTransport(_Base):
    def open(self):
        with self.lock:
            self.close()
            s = socket.create_connection((self.host, self.port), timeout=self.timeout)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.sock = s

    def _drain(self):
        """Discard stale bytes left by an earlier timed-out request."""
        self.sock.setblocking(False)
        try:
            while self.sock.recv(65536):
                pass
        except (BlockingIOError, InterruptedError):
            pass
        finally:
            self.sock.setblocking(True)

    def transact(self, req: bytes, expected: int, timeout: float | None = None) -> bytes:
        with self.lock:
            if not self.sock:
                raise TransportError("not connected")
            self._drain()
            deadline = time.monotonic() + (timeout or self.timeout)
            buf = bytearray()
            try:
                self.sock.sendall(req)
                while len(buf) < expected:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        raise socket.timeout
                    self.sock.settimeout(rem)
                    chunk = self.sock.recv(expected - len(buf))
                    if not chunk:
                        raise TransportError("connection closed by DPP3")
                    buf += chunk
                return bytes(buf)
            except socket.timeout:
                raise TransportError(f"timeout: got {len(buf)} of {expected} bytes")
            except OSError as e:
                self.close()
                raise TransportError(str(e)) from e


class UdpTransport(_Base):
    def open(self):
        with self.lock:
            self.close()
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
            s.connect((self.host, self.port))
            self.sock = s

    def _drain(self):
        self.sock.setblocking(False)
        try:
            while True:
                self.sock.recv(65536)
        except (BlockingIOError, InterruptedError, ConnectionRefusedError):
            pass
        finally:
            self.sock.setblocking(True)

    def transact(self, req: bytes, expected: int, timeout: float | None = None) -> bytes:
        with self.lock:
            if not self.sock:
                raise TransportError("not connected")
            self._drain()
            deadline = time.monotonic() + (timeout or self.timeout)
            buf = bytearray()
            try:
                self.sock.send(req)
                while len(buf) < expected:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        raise socket.timeout
                    self.sock.settimeout(rem)
                    buf += self.sock.recv(65536)
                return bytes(buf[:expected])
            except socket.timeout:
                raise TransportError(f"timeout: got {len(buf)} of {expected} bytes")
            except OSError as e:
                raise TransportError(str(e)) from e


def make_transport(host: str, port: int = DEFAULT_PORT, protocol: str = "tcp", timeout: float = 1.0):
    protocol = protocol.lower()
    if protocol == "tcp":
        return TcpTransport(host, port, timeout)
    if protocol == "udp":
        return UdpTransport(host, port, timeout)
    raise ValueError(f"unknown protocol {protocol!r} (use tcp or udp)")
