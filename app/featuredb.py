"""Minimal PostgreSQL wire-protocol client for the feature store.

Stdlib only (socket + hashlib + struct): no new runtime dependencies, so the
image SBOM stays within fastapi/uvicorn/onnx. Supports protocol v3 with
cleartext and MD5 authentication, simple queries, text-format results.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import socket
import struct

logger = logging.getLogger("kserve-mnist")

FEATURE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
VECTOR_SIZE = 784


class FeatureDBError(Exception):
    pass


class FeatureNotFound(FeatureDBError):
    pass


def _read_exact(sock: socket.socket, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise FeatureDBError("connection closed by server")
        buf += chunk
    return buf


def _read_msg(sock: socket.socket) -> tuple[bytes, bytes]:
    typ = _read_exact(sock, 1)
    (length,) = struct.unpack("!i", _read_exact(sock, 4))
    payload = _read_exact(sock, length - 4) if length > 4 else b""
    return typ, payload


def _send_msg(sock: socket.socket, typ: bytes, payload: bytes) -> None:
    sock.sendall(typ + struct.pack("!i", len(payload) + 4) + payload)


def _error_text(payload: bytes) -> str:
    fields = payload.split(b"\x00")
    for f in fields:
        if f[:1] == b"M":
            return f[1:].decode(errors="replace")
    return payload.decode(errors="replace")


def parse_vector(text: str) -> list[float]:
    """Parse a Postgres float4[] text value '{0,0.5,...}' into floats."""
    text = text.strip()
    if not (text.startswith("{") and text.endswith("}")):
        raise FeatureDBError(f"unexpected vector format: {text[:40]!r}")
    parts = text[1:-1].split(",")
    if len(parts) != VECTOR_SIZE:
        raise FeatureDBError(f"vector must have {VECTOR_SIZE} elements, got {len(parts)}")
    try:
        return [float(p) for p in parts]
    except ValueError as e:
        raise FeatureDBError(f"non-numeric vector element: {e}") from e


class FeatureDB:
    def __init__(
        self,
        host: str,
        port: int,
        user: str,
        password: str,
        database: str,
        timeout: float = 5.0,
    ) -> None:
        self.host, self.port = host, port
        self.user, self.password, self.database = user, password, database
        self.timeout = timeout

    def _connect(self) -> socket.socket:
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        try:
            params = (
                b"user\x00" + self.user.encode() + b"\x00"
                b"database\x00" + self.database.encode() + b"\x00"
                b"client_encoding\x00UTF8\x00\x00"
            )
            body = struct.pack("!i", 196608) + params  # protocol 3.0
            sock.sendall(struct.pack("!i", len(body) + 4) + body)

            while True:
                typ, payload = _read_msg(sock)
                if typ == b"R":
                    (code,) = struct.unpack("!i", payload[:4])
                    if code == 0:  # AuthenticationOk
                        break
                    if code == 3:  # cleartext password
                        _send_msg(sock, b"p", self.password.encode() + b"\x00")
                    elif code == 5:  # MD5 password
                        salt = payload[4:8]
                        inner = hashlib.md5((self.password + self.user).encode()).hexdigest()
                        token = "md5" + hashlib.md5(inner.encode() + salt).hexdigest()
                        _send_msg(sock, b"p", token.encode() + b"\x00")
                    else:
                        raise FeatureDBError(f"unsupported auth method {code} (need cleartext/md5)")
                elif typ == b"E":
                    raise FeatureDBError(_error_text(payload))
                elif typ in (b"S", b"K", b"N"):
                    continue
                else:
                    raise FeatureDBError(f"unexpected message {typ!r} during startup")

            while True:
                typ, payload = _read_msg(sock)
                if typ == b"Z":  # ReadyForQuery
                    return sock
                if typ == b"E":
                    raise FeatureDBError(_error_text(payload))
        except Exception:
            sock.close()
            raise

    def query(self, sql: str) -> list[list[str | None]]:
        sock = self._connect()
        try:
            _send_msg(sock, b"Q", sql.encode() + b"\x00")
            rows: list[list[str | None]] = []
            while True:
                typ, payload = _read_msg(sock)
                if typ == b"D":
                    (n,) = struct.unpack("!h", payload[:2])
                    off, row = 2, []
                    for _ in range(n):
                        (size,) = struct.unpack("!i", payload[off : off + 4])
                        off += 4
                        if size == -1:
                            row.append(None)
                        else:
                            row.append(payload[off : off + size].decode())
                            off += size
                    rows.append(row)
                elif typ == b"E":
                    raise FeatureDBError(_error_text(payload))
                elif typ == b"Z":
                    return rows
                # T (RowDescription), C (CommandComplete), S, N, etc. — skip
        finally:
            sock.close()


class FeatureStore:
    """Feature lookup used by the inference endpoint (parameters.feature_id)."""

    def __init__(self) -> None:
        self.host = os.environ.get("FEATURE_DB_HOST", "")
        self.port = int(os.environ.get("FEATURE_DB_PORT", "5432"))
        self.database = os.environ.get("FEATURE_DB_NAME", "features")
        self.user = os.environ.get("FEATURE_DB_USER", "")
        self.password = os.environ.get("FEATURE_DB_PASSWORD", "")

    @property
    def configured(self) -> bool:
        return bool(self.host and self.user)

    def fetch(self, feature_id: str) -> tuple[list[float], int]:
        if not FEATURE_ID_RE.match(feature_id):
            raise FeatureDBError("feature_id must match [A-Za-z0-9_-]{1,64}")
        db = FeatureDB(self.host, self.port, self.user, self.password, self.database)
        # feature_id is whitelist-validated above, safe to inline.
        rows = db.query(
            f"SELECT label, vector::text FROM features WHERE feature_id = '{feature_id}'"
        )
        if not rows:
            raise FeatureNotFound(f"feature_id '{feature_id}' not found")
        label_text, vector_text = rows[0]
        if vector_text is None:
            raise FeatureDBError(f"feature '{feature_id}' has NULL vector")
        return parse_vector(vector_text), int(label_text)


feature_store = FeatureStore()