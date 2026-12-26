"""Non-blocking loopback TCP JSON-RPC 2.0 server for the Marvelous Designer bridge.

Protocol & transport safeguards:
- Loopback-only bind (`127.0.0.1`), port auto-probe `9878..9888`.
- 4-byte big-endian uint32 length prefix + UTF-8 JSON-RPC 2.0 payload (max 16 MiB).
- First frame must be `bridge.hello` within 3.0s, verified with constant-time
  `hmac.compare_digest` against a 256-bit per-instance token stored in a private
  ACL-restricted `.token` file (never returned in discovery metadata or logs).
- Half-frame stagnation timeout (`10.0s`), outbound queue cap (`16 MiB`) with
  partial-write continuation, max 4 concurrent connections, and per-tick CPU budget
  (`12ms` for reads / max 1 mutating RPC per tick).
"""

from __future__ import annotations

import errno
import hmac
import json
import os
import secrets
import socket
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import BRIDGE_PROTOCOL_VERSION
from .errors import ERR_AUTH_REQUIRED, BridgeMethodError
from .handlers_scene import SceneBridgeDispatcher
from .policy import default_state_dir, restrict_path_to_current_user

MAX_FRAME_BYTES = 16 * 1024 * 1024  # 16 MiB
MAX_SEND_BUFFER_BYTES = MAX_FRAME_BYTES + 4
IO_SLICE_BYTES = 256 * 1024
MAX_CONCURRENT_CLIENTS = 4
AUTH_DEADLINE_SEC = 3.0
HALF_FRAME_DEADLINE_SEC = 10.0
READ_TICK_BUDGET_SEC = 0.012  # 12ms
DEFAULT_PORT_START = 9878
DEFAULT_PORT_SPAN = 11  # 9878..9888

_WOULD_BLOCK_ERRNOS = frozenset(
    code
    for code in (
        errno.EAGAIN,
        errno.EWOULDBLOCK,
        getattr(errno, "WSAEWOULDBLOCK", 10035),
    )
    if code is not None
)


@dataclass
class _ClientConn:
    sock: socket.socket
    peer: str
    connected_at: float = field(default_factory=time.monotonic)
    authenticated: bool = False
    recv_buf: bytearray = field(default_factory=bytearray)
    send_buf: bytearray = field(default_factory=bytearray)
    partial_frame_since: float | None = None
    closing_after_send: bool = False


class NonBlockingFramingServer:
    """Single-threaded non-blocking JSON-RPC 2.0 server driven by main-thread ticks."""

    def __init__(
        self,
        dispatcher: SceneBridgeDispatcher,
        *,
        host: str = "127.0.0.1",
        port: int | None = None,
        state_dir: Path | None = None,
    ) -> None:
        if host != "127.0.0.1":
            raise ValueError("Marvelous Designer internal bridge must bind strictly to 127.0.0.1.")
        self.dispatcher = dispatcher
        self.host = host
        self.requested_port = port
        self.bound_port: int = 0
        self.state_dir = (state_dir or default_state_dir()).resolve(strict=False)
        self.instances_dir = (self.state_dir / "instances").resolve(strict=False)

        self.auth_token: str = secrets.token_hex(32)
        self.instance_meta_path: Path | None = None
        self.instance_token_path: Path | None = None

        self._listen_sock: socket.socket | None = None
        self._clients: list[_ClientConn] = []
        self.running: bool = False

    def start(self) -> int:
        if self.running:
            return self.bound_port

        env_port = os.environ.get("MD_MCP_PORT")
        base_port = (
            self.requested_port
            if self.requested_port is not None
            else (int(env_port) if env_port and env_port.strip().isdigit() else DEFAULT_PORT_START)
        )
        candidates = (
            [base_port]
            if self.requested_port is not None
            else list(range(base_port, base_port + DEFAULT_PORT_SPAN))
        )

        sock: socket.socket | None = None
        bound_port = 0
        last_err: OSError | None = None
        for cand_port in candidates:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                s.setblocking(False)
                s.bind((self.host, cand_port))
                s.listen(8)
                sock = s
                bound_port = s.getsockname()[1]
                break
            except OSError as exc:
                last_err = exc
                s.close()

        if sock is None:
            raise OSError(f"Failed to bind MD bridge on {self.host}:{candidates}: {last_err}")

        self._listen_sock = sock
        self.bound_port = bound_port
        self.auth_token = secrets.token_hex(32)
        try:
            self._write_instance_registration()
        except Exception:
            self.stop()
            raise
        self.running = True
        return bound_port

    def _write_instance_registration(self) -> None:
        self.instances_dir.mkdir(parents=True, exist_ok=True)
        restrict_path_to_current_user(self.state_dir)
        restrict_path_to_current_user(self.instances_dir)

        inst_id = self.dispatcher.instance_id
        # Prune any stale registration files left behind by older generations of this exact OS process
        current_pid = os.getpid()
        for stale_meta in list(self.instances_dir.glob("*.json")):
            if stale_meta.stem == inst_id or stale_meta.is_symlink():
                continue
            try:
                stale_raw = json.loads(stale_meta.read_text(encoding="utf-8"))
                if (
                    int(stale_raw.get("pid", -1)) == current_pid
                    and int(stale_raw.get("instance_gen", 0)) < self.dispatcher.instance_gen
                ):
                    stale_id = str(stale_raw.get("instance_id", ""))
                    if stale_id == stale_meta.stem:
                        stale_meta.unlink(missing_ok=True)
                        (self.instances_dir / f"{stale_id}.token").unlink(missing_ok=True)
            except Exception:
                continue

        token_path = self.instances_dir / f"{inst_id}.token"
        token_tmp = self.instances_dir / f"{inst_id}.token.tmp"
        try:
            token_tmp.write_text(self.auth_token, encoding="utf-8")
            os.replace(token_tmp, token_path)
        finally:
            token_tmp.unlink(missing_ok=True)
        self.instance_token_path = token_path
        restrict_path_to_current_user(token_path)

        meta = {
            "instance_id": inst_id,
            "instance_gen": self.dispatcher.instance_gen,
            "pid": os.getpid(),
            "host": self.host,
            "port": self.bound_port,
            "protocol_version": BRIDGE_PROTOCOL_VERSION,
            "md_version": self.dispatcher.capabilities.host_version,
            "started_at": time.time(),
        }
        meta_path = self.instances_dir / f"{inst_id}.json"
        meta_tmp = self.instances_dir / f"{inst_id}.json.tmp"
        try:
            meta_tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(meta_tmp, meta_path)
        finally:
            meta_tmp.unlink(missing_ok=True)
        self.instance_meta_path = meta_path
        restrict_path_to_current_user(meta_path)

    def _remove_instance_registration(self) -> None:
        for p in (self.instance_meta_path, self.instance_token_path):
            if p is not None:
                try:
                    if p.exists():
                        p.unlink()
                except OSError:
                    pass
        self.instance_meta_path = None
        self.instance_token_path = None

    def stop(self) -> None:
        self.running = False
        for c in list(self._clients):
            self._close_client(c)
        self._clients.clear()
        if self._listen_sock is not None:
            try:
                self._listen_sock.close()
            except OSError:
                pass
            self._listen_sock = None
        self._remove_instance_registration()

    def _close_client(self, client: _ClientConn) -> None:
        try:
            client.sock.close()
        except OSError:
            pass
        if client in self._clients:
            self._clients.remove(client)

    def _queue_frame(self, client: _ClientConn, payload: dict[str, Any]) -> bool:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(body) > MAX_FRAME_BYTES:
            err_body = json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": payload.get("id"),
                    "error": {
                        "code": -32603,
                        "message": f"Response frame ({len(body)} bytes) exceeds 16 MiB limit.",
                    },
                }
            ).encode("utf-8")
            body = err_body

        frame = struct.pack(">I", len(body)) + body
        if len(client.send_buf) + len(frame) > MAX_SEND_BUFFER_BYTES:
            # Slow client / stalled reader protection
            self._close_client(client)
            return False
        client.send_buf.extend(frame)
        return True

    def _accept_new_clients(self) -> None:
        if self._listen_sock is None:
            return
        for _ in range(MAX_CONCURRENT_CLIENTS * 2):
            try:
                conn, addr = self._listen_sock.accept()
            except BlockingIOError:
                break
            except OSError as exc:
                if exc.errno in _WOULD_BLOCK_ERRNOS:
                    break
                break

            conn.setblocking(False)
            if len(self._clients) >= MAX_CONCURRENT_CLIENTS:
                try:
                    conn.close()
                except OSError:
                    pass
                continue
            self._clients.append(_ClientConn(sock=conn, peer=f"{addr[0]}:{addr[1]}"))

    def _read_from_client(self, client: _ClientConn, now: float) -> None:
        for _ in range(IO_SLICE_BYTES // 65536):
            remaining = MAX_FRAME_BYTES + 4 - len(client.recv_buf)
            if not remaining:
                break
            try:
                chunk = client.sock.recv(min(65536, remaining))
            except BlockingIOError:
                break
            except OSError as exc:
                if exc.errno in _WOULD_BLOCK_ERRNOS:
                    break
                self._close_client(client)
                return

            if not chunk:
                # EOF from peer
                self._close_client(client)
                return

            if len(client.recv_buf) + len(chunk) > MAX_FRAME_BYTES + 4:
                self._close_client(client)
                return

            if not client.recv_buf:
                client.partial_frame_since = now
            client.recv_buf.extend(chunk)
            # Yield back once we buffered at least one header to inspect frame bounds promptly
            if len(client.recv_buf) >= 4:
                declared_len = struct.unpack_from(">I", client.recv_buf, 0)[0]
                if declared_len == 0 or declared_len > MAX_FRAME_BYTES:
                    self._close_client(client)
                    return

    def _flush_to_client(self, client: _ClientConn) -> None:
        if client not in self._clients or not client.send_buf:
            if client.closing_after_send and not client.send_buf:
                self._close_client(client)
            return
        if client.send_buf:
            try:
                sent = client.sock.send(memoryview(client.send_buf)[:IO_SLICE_BYTES])
            except OSError as exc:
                if exc.errno not in _WOULD_BLOCK_ERRNOS:
                    self._close_client(client)
                return
            if sent <= 0:
                self._close_client(client)
                return
            del client.send_buf[:sent]

        if client.closing_after_send and not client.send_buf:
            self._close_client(client)

    def _pop_next_frame(self, client: _ClientConn, now: float) -> bytes | None:
        buf_len = len(client.recv_buf)
        if buf_len == 0:
            client.partial_frame_since = None
            return None
        if buf_len < 4:
            if client.partial_frame_since is None:
                client.partial_frame_since = now
            return None

        payload_len = struct.unpack_from(">I", client.recv_buf, 0)[0]
        if payload_len == 0 or payload_len > MAX_FRAME_BYTES:
            self._close_client(client)
            return None

        total_len = 4 + payload_len
        if buf_len < total_len:
            if client.partial_frame_since is None:
                client.partial_frame_since = now
            return None

        body = bytes(client.recv_buf[4:total_len])
        del client.recv_buf[:total_len]
        client.partial_frame_since = now if client.recv_buf else None
        return body

    def _handle_hello(self, client: _ClientConn, req_id: Any, params: dict[str, Any]) -> None:
        proto = str(params.get("protocol_version", ""))
        target_inst = str(params.get("instance_id", ""))
        supplied_token = str(params.get("auth_token", ""))

        if proto != BRIDGE_PROTOCOL_VERSION:
            self._queue_frame(
                client,
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32016,
                        "message": f"Unsupported bridge protocol_version '{proto}' (expected '{BRIDGE_PROTOCOL_VERSION}').",
                        "data": {"error_type": "PROTOCOL_MISMATCH"},
                    },
                },
            )
            client.closing_after_send = True
            return

        if target_inst != self.dispatcher.instance_id:
            self._queue_frame(
                client,
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32009,
                        "message": f"Target instance_id '{target_inst}' does not match '{self.dispatcher.instance_id}'.",
                        "data": {"error_type": "STALE_TARGET"},
                    },
                },
            )
            client.closing_after_send = True
            return

        if not supplied_token.isascii() or not hmac.compare_digest(supplied_token, self.auth_token):
            self._queue_frame(
                client,
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": ERR_AUTH_REQUIRED[0],
                        "message": "Invalid bridge authentication token.",
                        "data": {"error_type": ERR_AUTH_REQUIRED[1]},
                    },
                },
            )
            client.closing_after_send = True
            return

        client.authenticated = True
        self._queue_frame(
            client,
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "authenticated": True,
                    "protocol_version": BRIDGE_PROTOCOL_VERSION,
                    "instance_id": self.dispatcher.instance_id,
                    "instance_gen": self.dispatcher.instance_gen,
                    "md_version": self.dispatcher.capabilities.host_version,
                },
            },
        )

    def _process_one_frame(self, client: _ClientConn, raw_body: bytes) -> bool:
        """Process a single JSON-RPC frame. Returns True if a mutating method ran."""
        try:
            msg = json.loads(raw_body.decode("utf-8"))
        except Exception:
            self._queue_frame(
                client,
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": "Parse error: invalid UTF-8 JSON."},
                },
            )
            client.closing_after_send = True
            return False

        if (
            not isinstance(msg, dict)
            or msg.get("jsonrpc") != "2.0"
            or not isinstance(msg.get("method"), str)
        ):
            self._queue_frame(
                client,
                {
                    "jsonrpc": "2.0",
                    "id": msg.get("id") if isinstance(msg, dict) else None,
                    "error": {
                        "code": -32600,
                        "message": "Invalid Request: expected JSON-RPC 2.0 object.",
                    },
                },
            )
            return False

        req_id = msg.get("id")
        method = str(msg["method"])
        params = msg.get("params", {})
        if not isinstance(params, dict):
            self._queue_frame(
                client,
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Invalid params: expected JSON object."},
                },
            )
            return False

        if method == "bridge.hello":
            self._handle_hello(client, req_id, params)
            return False

        if not client.authenticated:
            self._queue_frame(
                client,
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": ERR_AUTH_REQUIRED[0],
                        "message": "First frame must be authenticated 'bridge.hello'.",
                        "data": {"error_type": ERR_AUTH_REQUIRED[1]},
                    },
                },
            )
            client.closing_after_send = True
            return False

        mutating = self.dispatcher.is_mutating(method)
        t0 = time.perf_counter()
        try:
            result = self.dispatcher.dispatch(method, params)
            if isinstance(result, dict):
                result.setdefault("elapsed_ms", round((time.perf_counter() - t0) * 1000.0, 2))
            if req_id is not None:
                self._queue_frame(client, {"jsonrpc": "2.0", "id": req_id, "result": result})
        except BridgeMethodError as b_err:
            if req_id is not None:
                self._queue_frame(
                    client,
                    {"jsonrpc": "2.0", "id": req_id, "error": b_err.to_rpc_error()},
                )
        except Exception as exc:
            if req_id is not None:
                self._queue_frame(
                    client,
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {
                            "code": -32603,
                            "message": f"{type(exc).__name__}: {exc}",
                            "data": {"error_type": "HOST_EXECUTION_ERROR"},
                        },
                    },
                )
        return mutating

    def tick(self) -> None:
        """Execute one non-blocking main-thread server slice."""
        if not self.running:
            return

        now = time.monotonic()
        tick_start = time.perf_counter()

        # Only advance jobs that were already active at the start of this tick.
        had_job = self.dispatcher.operations.has_active_job

        # 2. Accept new loopback connections
        self._accept_new_clients()

        # 3. Drain socket reads and enforce auth / half-frame deadlines
        for client in list(self._clients):
            if not client.closing_after_send:
                self._read_from_client(client, now)
            if client not in self._clients:
                continue
            if not client.authenticated and (now - client.connected_at) > AUTH_DEADLINE_SEC:
                self._close_client(client)
                continue
            if (
                client.partial_frame_since is not None
                and (now - client.partial_frame_since) > HALF_FRAME_DEADLINE_SEC
            ):
                self._close_client(client)
                continue

        # Rotate the first slot so a busy connection cannot monopolize every tick.
        if self._clients:
            self._clients.append(self._clients.pop(0))

        # 4. Dispatch complete frames within per-tick budget (max 1 mutating call)
        mutating_executed = False
        budget_exhausted = False
        for client in list(self._clients):
            if budget_exhausted or mutating_executed:
                break
            if client.closing_after_send or client.send_buf:
                continue
            while client in self._clients and not client.closing_after_send:
                frame_body = self._pop_next_frame(client, now)
                if frame_body is None:
                    break
                ran_mutating = self._process_one_frame(client, frame_body)
                if ran_mutating:
                    mutating_executed = True
                    break
                if (time.perf_counter() - tick_start) >= READ_TICK_BUDGET_SEC:
                    budget_exhausted = True
                    break

        # A cancellation received this tick must take effect before the next step.
        if had_job:
            self.dispatcher.operations.tick_active_job()

        # 5. Flush outbound response buffers
        for client in list(self._clients):
            self._flush_to_client(client)
