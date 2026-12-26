"""Protocol constants and structured error representation for MD MCP Server."""

from __future__ import annotations

from typing import Any

BRIDGE_PROTOCOL_VERSION = "1.0"
MAX_IPC_FRAME_BYTES = 16 * 1024 * 1024


class BridgeRPCError(Exception):
    """Structured error mapped into MCP `CallToolResult(is_error=True)`."""

    def __init__(
        self,
        error_type: str,
        message: str,
        *,
        code: int = -32000,
        suggestion: str = "",
        instance_id: str | None = None,
        operation_id: str | None = None,
        data: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.message = message
        self.code = code
        self.suggestion = suggestion
        self.instance_id = instance_id
        self.operation_id = operation_id
        self.data = data or {}

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": False,
            "error_type": self.error_type,
            "code": self.code,
            "message": self.message,
        }
        if self.suggestion:
            payload["suggestion"] = self.suggestion
        if self.instance_id:
            payload["instance_id"] = self.instance_id
        if self.operation_id:
            payload["operation_id"] = self.operation_id
        if self.data:
            payload["details"] = self.data
        return payload
