"""Minimal Redis (RESP) client for the feature store — stdlib only.

The inference endpoint reads a feature vector from Redis on every request:
if the configured key holds a valid JSON array of INPUT_SIZE floats, it is
used as the model input instead of the request tensor data. This makes the
prediction depend on the feature database (HW2 item 8).
"""
from __future__ import annotations

import json
import logging
import math
import os
import socket

logger = logging.getLogger("kserve-mnist")

VECTOR_SIZE = 784


class FeatureDBError(Exception):
    pass


def _read_line(sock: socket.socket) -> bytes:
    buf = b""
    while not buf.endswith(b"\r\n"):
        chunk = sock.recv(1)
        if not chunk:
            raise FeatureDBError("connection closed by server")
        buf += chunk
    return buf[:-2]


def _read_reply(sock: socket.socket):
    line = _read_line(sock)
    kind, rest = line[:1], line[1:]
    if kind == b"+":
        return rest.decode()
    if kind == b"-":
        raise FeatureDBError(rest.decode(errors="replace"))
    if kind == b":":
        return int(rest)
    if kind == b"$":
        n = int(rest)
        if n == -1:
            return None
        data = b""
        while len(data) < n + 2:
            chunk = sock.recv(n + 2 - len(data))
            if not chunk:
                raise FeatureDBError("connection closed by server")
            data += chunk
        return data[:n].decode()
    raise FeatureDBError(f"unexpected reply type {kind!r}")


def _command(*args: str) -> bytes:
    out = [f"*{len(args)}\r\n".encode()]
    for a in args:
        b = a.encode()
        out.append(f"${len(b)}\r\n".encode() + b + b"\r\n")
    return b"".join(out)


class RedisClient:
    def __init__(self, host: str, port: int, password: str, timeout: float = 3.0) -> None:
        self.host, self.port, self.password, self.timeout = host, port, password, timeout

    def _connect(self) -> socket.socket:
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        try:
            if self.password:
                sock.sendall(_command("AUTH", self.password))
                _read_reply(sock)
            return sock
        except Exception:
            sock.close()
            raise

    def get(self, key: str) -> str | None:
        sock = self._connect()
        try:
            sock.sendall(_command("GET", key))
            return _read_reply(sock)
        finally:
            sock.close()

    def set(self, key: str, value: str) -> None:
        sock = self._connect()
        try:
            sock.sendall(_command("SET", key, value))
            _read_reply(sock)
        finally:
            sock.close()

    def delete(self, key: str) -> None:
        sock = self._connect()
        try:
            sock.sendall(_command("DEL", key))
            _read_reply(sock)
        finally:
            sock.close()


class FeatureStore:
    def __init__(self) -> None:
        self.host = os.environ.get("FEATURE_DB_HOST", "")
        self.port = int(os.environ.get("FEATURE_DB_PORT", "6379"))
        self.password = os.environ.get("FEATURE_DB_PASSWORD", "")
        self.key = os.environ.get("FEATURE_DB_KEY", "features")

    @property
    def configured(self) -> bool:
        return bool(self.host)

    def fetch_override(self) -> list[float] | None:
        """Return the feature vector from Redis, or None if absent/invalid."""
        client = RedisClient(self.host, self.port, self.password)
        raw = client.get(self.key)
        if raw is None:
            return None
        try:
            values = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("feature key %s holds non-JSON value; ignoring", self.key)
            return None
        if not isinstance(values, list) or len(values) != VECTOR_SIZE:
            logger.warning("feature key %s: expected %d numbers; ignoring", self.key, VECTOR_SIZE)
            return None
        out = []
        for v in values:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                logger.warning("feature key %s: non-numeric element; ignoring", self.key)
                return None
            if not math.isfinite(v):
                logger.warning("feature key %s: non-finite element; ignoring", self.key)
                return None
            out.append(float(v))
        return out


feature_store = FeatureStore()