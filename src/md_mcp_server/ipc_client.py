"""Instance discovery and authenticated length-prefixed JSON-RPC 2.0 IPC client."""

from __future__ import annotations

import ctypes
import json
import os
import socket
import struct
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import ServerConfig
from .protocol import BRIDGE_PROTOCOL_VERSION, MAX_IPC_FRAME_BYTES, BridgeRPCError


def _is_tcp_port_reachable(host: str, port: int, timeout_sec: float = 0.15) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_sec):
            return True
    except OSError:
        return False


def is_pid_alive(pid: int) -> bool:
    """Check whether an OS process ID is currently alive without killing or signaling it."""
    if pid <= 0:
        return False
    if os.name == "nt":
        process_query_limited_info = 0x1000
        still_active = 259
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        kernel32.GetExitCodeProcess.restype = ctypes.c_int
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.CloseHandle.restype = ctypes.c_int

        handle = kernel32.OpenProcess(process_query_limited_info, 0, int(pid))
        if not handle:
            err = ctypes.get_last_error()
            # ERROR_ACCESS_DENIED (5) means process exists under another token
            return err == 5
        try:
            exit_code = ctypes.c_uint32(0)
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return int(exit_code.value) == still_active
            return True
        finally:
            kernel32.CloseHandle(handle)
    else:
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True


def _recv_exact(sock: socket.socket, num_bytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < num_bytes:
        chunk = sock.recv(num_bytes - len(buf))
        if not chunk:
            raise EOFError(f"Socket closed while reading frame ({len(buf)}/{num_bytes} bytes).")
        buf.extend(chunk)
    return bytes(buf)


@dataclass
class DiscoveredInstance:
    instance_id: str
    instance_gen: int
    pid: int
    host: str
    port: int
    protocol_version: str
    md_version: str
    started_at: float
    meta_path: Path
    token_path: Path

    def to_public_dict(self) -> dict[str, Any]:
        """Public metadata safe to return to MCP clients (never includes token)."""
        return {
            "instance_id": self.instance_id,
            "instance_gen": self.instance_gen,
            "pid": self.pid,
            "host": self.host,
            "port": self.port,
            "protocol_version": self.protocol_version,
            "md_version": self.md_version,
            "started_at": self.started_at,
        }


class _AuthenticatedConnection:
    """Thread-safe persistent TCP connection to one MD plugin instance."""

    def __init__(self, instance: DiscoveredInstance, timeout_sec: float) -> None:
        self.instance = instance
        self.timeout_sec = timeout_sec
        self._sock: socket.socket | None = None
        self._lock = threading.Lock()

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def _ensure_connected(self) -> socket.socket:
        if self._sock is not None:
            return self._sock

        if not self.instance.token_path.is_file():
            raise BridgeRPCError(
                "AUTH_TOKEN_MISSING",
                f"Authentication token file missing for instance '{self.instance.instance_id}'.",
                suggestion="Re-run md_mcp_plugin.py inside Marvelous Designer to refresh credentials.",
                instance_id=self.instance.instance_id,
            )
        token = self.instance.token_path.read_text(encoding="utf-8").strip()

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(min(5.0, self.timeout_sec))
        try:
            sock.connect((self.instance.host, self.instance.port))
            hello_res = self._send_and_recv_raw(
                sock,
                "bridge.hello",
                {
                    "protocol_version": BRIDGE_PROTOCOL_VERSION,
                    "instance_id": self.instance.instance_id,
                    "auth_token": token,
                },
            )
            if (
                hello_res.get("authenticated") is not True
                or hello_res.get("instance_id") != self.instance.instance_id
                or hello_res.get("instance_gen") != self.instance.instance_gen
                or hello_res.get("protocol_version") != BRIDGE_PROTOCOL_VERSION
            ):
                raise BridgeRPCError(
                    "AUTH_FAILED",
                    f"Handshake failed for instance '{self.instance.instance_id}'.",
                    instance_id=self.instance.instance_id,
                )
            sock.settimeout(self.timeout_sec)
            self._sock = sock
            return sock
        except Exception:
            try:
                sock.close()
            except OSError:
                pass
            raise

    def _send_and_recv_raw(
        self,
        sock: socket.socket,
        method: str,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        req_id = f"req_{uuid.uuid4().hex[:12]}"
        body = json.dumps(
            {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params},
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        if len(body) > MAX_IPC_FRAME_BYTES:
            raise BridgeRPCError(
                "FRAME_TOO_LARGE", f"Outbound request ({len(body)} B) exceeds 16 MiB limit."
            )

        sock.sendall(struct.pack(">I", len(body)) + body)

        hdr = _recv_exact(sock, 4)
        resp_len = struct.unpack(">I", hdr)[0]
        if resp_len == 0 or resp_len > MAX_IPC_FRAME_BYTES:
            raise BridgeRPCError(
                "INVALID_FRAME", f"Invalid response frame length {resp_len} from plugin."
            )

        resp_bytes = _recv_exact(sock, resp_len)
        try:
            msg = json.loads(resp_bytes.decode("utf-8"))
        except (ValueError, RecursionError) as exc:
            raise BridgeRPCError("INVALID_FRAME", "Invalid response JSON.") from exc
        if (
            not isinstance(msg, dict)
            or msg.get("jsonrpc") != "2.0"
            or ("error" in msg) == ("result" in msg)
            or ("error" in msg and not isinstance(msg["error"], dict))
        ):
            raise BridgeRPCError("INVALID_FRAME", "Malformed JSON-RPC response.")
        if msg.get("id") != req_id:
            raise BridgeRPCError("RPC_ID_MISMATCH", "Mismatched JSON-RPC response ID.")

        if "error" in msg and msg["error"] is not None:
            err = msg["error"]
            data = err.get("data") if isinstance(err.get("data"), dict) else {}
            err_type = str(data.get("error_type", "BRIDGE_RPC_ERROR"))
            suggestion = str(data.get("suggestion", ""))
            clean_details = {k: v for k, v in data.items() if k not in ("error_type", "suggestion")}
            raise BridgeRPCError(
                err_type,
                str(err.get("message", "Unknown bridge error")),
                code=int(err.get("code", -32000)),
                suggestion=suggestion,
                instance_id=self.instance.instance_id,
                operation_id=params.get("operation_id"),
                data=clean_details,
            )

        res = msg.get("result")
        return res if isinstance(res, dict) else {"value": res}

    def call(
        self,
        method: str,
        params: dict[str, Any],
        *,
        is_mutating: bool = False,
        timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            op_id = params.get("operation_id")
            for attempt in range(2):
                try:
                    sock = self._ensure_connected()
                    sock.settimeout(timeout_sec or self.timeout_sec)
                    return self._send_and_recv_raw(sock, method, params)
                except BridgeRPCError as exc:
                    if exc.error_type in ("INVALID_FRAME", "RPC_ID_MISMATCH"):
                        self.close()
                    raise
                except TimeoutError as exc:
                    self.close()
                    if is_mutating:
                        raise BridgeRPCError(
                            "OUTCOME_UNKNOWN",
                            f"Timed out waiting for mutating call '{method}'; outcome is unknown.",
                            code=-32010,
                            suggestion="The host may still be executing. Do not retry, open another project or reload the bridge until it responds. Query md_get_operation_status with operation_id first.",
                            instance_id=self.instance.instance_id,
                            operation_id=str(op_id) if op_id else None,
                        ) from exc
                    raise BridgeRPCError(
                        "MAIN_THREAD_TIMEOUT",
                        f"Timed out waiting for '{method}' on Marvelous Designer main thread.",
                        code=-32007,
                        suggestion="Check if a modal dialog is blocking Marvelous Designer's UI.",
                        instance_id=self.instance.instance_id,
                    ) from exc
                except (OSError, EOFError) as exc:
                    self.close()
                    if attempt == 0 and not is_mutating:
                        # Safe to retry read-only call once on stale keep-alive socket
                        continue
                    if is_mutating:
                        raise BridgeRPCError(
                            "OUTCOME_UNKNOWN",
                            f"Connection dropped during mutating call '{method}': {exc}",
                            code=-32010,
                            suggestion="Query md_get_operation_status with operation_id or re-read md_get_scene_summary.",
                            instance_id=self.instance.instance_id,
                            operation_id=str(op_id) if op_id else None,
                        ) from exc
                    raise BridgeRPCError(
                        "PLUGIN_OFFLINE",
                        f"Cannot reach Marvelous Designer bridge '{self.instance.instance_id}': {exc}",
                        suggestion="Ensure Marvelous Designer is open and md_mcp_plugin.py is running.",
                        instance_id=self.instance.instance_id,
                    ) from exc
            raise BridgeRPCError(
                "PLUGIN_OFFLINE", "Failed to communicate with Marvelous Designer plugin."
            )


class BridgeClientManager:
    """Discovers live local MD plugin instances and routes RPC requests safely."""

    def __init__(self, config: ServerConfig) -> None:
        self.config = config
        self.instances_dir = (self.config.state_dir / "instances").resolve(strict=False)
        self._pool: dict[str, _AuthenticatedConnection] = {}
        self._lock = threading.Lock()

    def close_all(self) -> None:
        with self._lock:
            for conn in self._pool.values():
                conn.close()
            self._pool.clear()

    def discover_instances(self, *, prune_dead: bool = True) -> list[DiscoveredInstance]:
        if not self.instances_dir.is_dir():
            return []

        discovered: list[DiscoveredInstance] = []
        for meta_file in sorted(self.instances_dir.glob("*.json")):
            try:
                raw = json.loads(meta_file.read_text(encoding="utf-8"))
                inst_id = str(raw["instance_id"])
                if (
                    not inst_id
                    or inst_id != meta_file.stem
                    or meta_file.is_symlink()
                    or not all(ch.isalnum() or ch in "_-." for ch in inst_id)
                ):
                    continue
                pid = int(raw["pid"])
                host = str(raw.get("host", "127.0.0.1"))
                if host != "127.0.0.1":
                    continue
                if not is_pid_alive(pid):
                    if prune_dead:
                        self._cleanup_dead_files(inst_id, meta_file)
                    continue
                token_path = self.instances_dir / f"{inst_id}.token"
                if token_path.is_symlink() or not token_path.is_file():
                    continue
                discovered.append(
                    DiscoveredInstance(
                        instance_id=inst_id,
                        instance_gen=int(raw.get("instance_gen", 1)),
                        pid=pid,
                        host=host,
                        port=int(raw["port"]),
                        protocol_version=str(raw.get("protocol_version", "1.0")),
                        md_version=str(raw.get("md_version", "unknown")),
                        started_at=float(raw.get("started_at", 0.0)),
                        meta_path=meta_file,
                        token_path=token_path,
                    )
                )
            except Exception:
                continue
        # Deduplicate same-PID registrations when manage_singleton replaced an older generation
        # without clean teardown (note: multi-bridge in-process tests use distinct ports & manage_singleton=False,
        # so only collapse same-PID entries if an older port is no longer listening).
        if len(discovered) > 1:
            by_pid: dict[int, list[DiscoveredInstance]] = {}
            for item in discovered:
                by_pid.setdefault(item.pid, []).append(item)
            filtered: list[DiscoveredInstance] = []
            for _pid, group in by_pid.items():
                if len(group) == 1:
                    filtered.append(group[0])
                    continue
                group_sorted = sorted(
                    group, key=lambda g: (g.instance_gen, g.started_at), reverse=True
                )
                live_in_group: list[DiscoveredInstance] = []
                for idx, cand in enumerate(group_sorted):
                    if idx == 0 or _is_tcp_port_reachable(cand.host, cand.port):
                        live_in_group.append(cand)
                    elif prune_dead:
                        self._cleanup_dead_files(cand.instance_id, cand.meta_path)
                filtered.extend(live_in_group)
            discovered = sorted(filtered, key=lambda d: d.instance_id)

        return discovered

    def _cleanup_dead_files(self, inst_id: str, meta_file: Path) -> None:
        token_file = self.instances_dir / f"{inst_id}.token"
        for p in (meta_file, token_file):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass
        with self._lock:
            old = self._pool.pop(inst_id, None)
            if old is not None:
                old.close()

    def resolve_instance(self, instance_id: str | None = None) -> DiscoveredInstance:
        instances = self.discover_instances(prune_dead=True)
        if not instances:
            raise BridgeRPCError(
                "PLUGIN_OFFLINE",
                "No running Marvelous Designer MCP bridge instances were found.",
                suggestion=(
                    "Open Marvelous Designer and run plugin/md_mcp_plugin.py "
                    "(via Plugins -> Plug-in Manager or Python Editor)."
                ),
            )

        if instance_id and instance_id.strip():
            target = instance_id.strip()
            for inst in instances:
                if inst.instance_id == target:
                    return inst
            raise BridgeRPCError(
                "STALE_TARGET",
                f"Instance '{target}' is no longer online.",
                code=-32009,
                suggestion="Call md_list_instances to view currently running Marvelous Designer instances.",
                data={"available_instances": [i.to_public_dict() for i in instances]},
            )

        if len(instances) == 1:
            return instances[0]

        raise BridgeRPCError(
            "INSTANCE_REQUIRED",
            f"Multiple Marvelous Designer instances ({len(instances)}) are online; explicit instance_id is required.",
            code=-32001,
            suggestion="Call md_list_instances and pass the chosen instance_id explicitly.",
            data={"candidates": [i.to_public_dict() for i in instances]},
        )

    def call(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        instance_id: str | None = None,
        is_mutating: bool = False,
        timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        inst = self.resolve_instance(instance_id)
        with self._lock:
            conn = self._pool.get(inst.instance_id)
            if (
                conn is None
                or conn.instance.port != inst.port
                or conn.instance.instance_gen != inst.instance_gen
            ):
                if conn is not None:
                    conn.close()
                conn = _AuthenticatedConnection(inst, self.config.default_timeout_sec)
                self._pool[inst.instance_id] = conn
        return conn.call(
            method,
            params or {},
            is_mutating=is_mutating,
            timeout_sec=timeout_sec,
        )
