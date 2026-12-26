"""Standardized internal JSON-RPC error codes for the Marvelous Designer bridge."""

from __future__ import annotations

from typing import Any

ERR_INSTANCE_REQUIRED = (-32001, "INSTANCE_REQUIRED")
ERR_PATTERN_NOT_FOUND = (-32002, "PATTERN_NOT_FOUND")
ERR_LINE_INDEX_OUT_OF_RANGE = (-32003, "LINE_INDEX_OUT_OF_RANGE")
ERR_SEAMLINE_TOPOLOGY_ERROR = (-32004, "SEAMLINE_TOPOLOGY_ERROR")
ERR_GEOMETRY_INVALID = (-32005, "GEOMETRY_INVALID")
ERR_FABRIC_NOT_FOUND = (-32006, "FABRIC_NOT_FOUND")
ERR_SIMULATION_ABORTED = (-32007, "SIMULATION_ABORTED")
ERR_PERMISSION_DENIED = (-32008, "PERMISSION_DENIED")
ERR_STALE_TARGET = (-32009, "STALE_TARGET")
ERR_UNSUPPORTED_CAPABILITY = (-32010, "UNSUPPORTED_CAPABILITY")
ERR_CHECKPOINT_FAILED = (-32011, "CHECKPOINT_FAILED")
ERR_BUSY = (-32012, "BUSY")
ERR_AMBIGUOUS_PATTERN_NAME = (-32013, "AMBIGUOUS_PATTERN_NAME")
ERR_ARRANGEMENT_REQUIRED = (-32014, "ARRANGEMENT_REQUIRED")
ERR_PREVIEW_UNAVAILABLE = (-32015, "PREVIEW_UNAVAILABLE")
ERR_AUTH_REQUIRED = (-32016, "AUTH_REQUIRED")
ERR_OPERATION_ID_CONFLICT = (-32017, "OPERATION_ID_CONFLICT")


class BridgeMethodError(Exception):
    """Structured domain error raised by internal bridge handlers."""

    def __init__(
        self,
        code_pair: tuple[int, str],
        message: str,
        *,
        suggestion: str = "",
        data: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code_pair[0]
        self.error_type = code_pair[1]
        self.message = message
        self.suggestion = suggestion
        self.extra_data = data or {}

    def to_rpc_error(self) -> dict[str, Any]:
        payload_data: dict[str, Any] = {
            "error_type": self.error_type,
        }
        if self.suggestion:
            payload_data["suggestion"] = self.suggestion
        payload_data.update(self.extra_data)
        return {
            "code": self.code,
            "message": self.message,
            "data": payload_data,
        }
