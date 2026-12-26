"""Shared MCP CallToolResult helpers for Marvelous Designer MCP tools."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from typing import Any

from mcp.types import CallToolResult, ImageContent, TextContent, ToolAnnotations

from ..protocol import BridgeRPCError

OFFLINE = ToolAnnotations(
    read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False
)


def ensure_operation_id(operation_id: str | None, prefix: str = "op") -> str:
    if operation_id and operation_id.strip():
        return operation_id.strip()
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def json_text(payload: dict[str, Any]) -> TextContent:
    return TextContent(
        type="text",
        text=json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
    )


def ok_result(payload: dict[str, Any]) -> CallToolResult:
    data = {"ok": True, **payload}
    return CallToolResult(
        content=[json_text(data)],
        structured_content=data,
        is_error=False,
    )


def error_result(err: BridgeRPCError) -> CallToolResult:
    return CallToolResult(
        content=[json_text(err.to_payload())],
        is_error=True,
    )


def run_bridge_tool(fn: Callable[[], dict[str, Any]]) -> CallToolResult:
    try:
        return ok_result(fn())
    except BridgeRPCError as err:
        return error_result(err)
    except Exception as exc:
        return CallToolResult(
            content=[
                json_text(
                    {
                        "ok": False,
                        "error_type": "INTERNAL_SERVER_ERROR",
                        "message": f"{type(exc).__name__}: {exc}",
                    }
                )
            ],
            is_error=True,
        )


def multi_image_and_text_result(
    images_b64_png: list[str],
    metadata: dict[str, Any],
) -> CallToolResult:
    data = {"ok": True, **metadata}
    contents: list[ImageContent | TextContent] = [
        ImageContent(type="image", data=b64, mime_type="image/png") for b64 in images_b64_png
    ]
    contents.append(json_text(data))
    return CallToolResult(
        content=contents,
        structured_content=data,
        is_error=False,
    )
