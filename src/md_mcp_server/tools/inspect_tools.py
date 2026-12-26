"""Phase 1 read-only inspection, diagnostics, and operation control MCP tools."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult

from ..config import ServerConfig
from ..ipc_client import BridgeClientManager
from ..protocol import BridgeRPCError
from .common import error_result, ok_result, run_bridge_tool


def _read_measurement(raw: Any, units: tuple[str, ...]) -> float | None:
    """Parse only explicitly labelled quantities. Never guess the host unit."""
    if not isinstance(raw, str):
        return None
    match = re.fullmatch(r"([0-9]+(?:[.,][0-9]+)?)\s*(\S+)", raw.strip())
    if not match or match[2] not in units:
        return None
    value = float(match[1].replace(",", "."))
    return value if math.isfinite(value) else None


def _normalize_fabrics(result: dict[str, Any]) -> dict[str, Any]:
    """MD 2025.1 reports absent texture paths as the literal NONE."""
    for fabric in result.get("scene_fabrics", result.get("fabrics", [])):
        details = fabric.get("host_details")
        info = details.get("GetFabricInformation") if isinstance(details, dict) else None
        if isinstance(info, dict):
            fabric["thickness_mm"] = _read_measurement(info.get("Thickness"), ("mm",))
            fabric["weight_g_per_m2"] = _read_measurement(info.get("Weight"), ("g/m2", "g/m²"))
        maps = fabric.get("maps", {})
        for channel, value in maps.items():
            if isinstance(value, str) and value.strip().upper() in ("", "NONE"):
                maps[channel] = None
    return result


def _scan_presets(config: ServerConfig, roots: list[str], query: str, limit: int) -> list[dict]:
    """Walk only roots approved by both processes, outside the host GUI thread."""
    approved = {
        Path(value).expanduser().resolve()
        for value in config.read_policy().get("read_only_asset_roots", [])
        if value
    }
    matches = []
    query = query.strip().casefold()
    for raw_root in roots:
        root = Path(raw_root)
        if root not in approved or not root.is_dir():
            continue
        for path in root.rglob("*.zfab"):
            if query not in path.stem.casefold() or not path.is_file():
                continue
            if path.resolve().is_relative_to(root):
                matches.append({"name": path.stem, "filename": path.name, "path": str(path)})
                if len(matches) >= limit:
                    return matches
    return matches


def register_inspect_tools(
    mcp: MCPServer,
    client: BridgeClientManager,
    config: ServerConfig,
) -> None:
    @mcp.tool(
        name="md_list_instances",
        description=(
            "Read-only. Discover running local Marvelous Designer MCP bridge instances "
            "(instance_id, PID, port, MD version). Never returns authentication tokens."
        ),
    )
    def md_list_instances() -> CallToolResult:
        instances = client.discover_instances(prune_dead=True)
        return ok_result(
            {
                "server_online": True,
                "instance_count": len(instances),
                "instances": [inst.to_public_dict() for inst in instances],
            }
        )

    @mcp.tool(
        name="md_get_status",
        description=(
            "Read-only. Report MCP server health and query the target Marvelous Designer "
            "instance's 4-tier capability matrix, main-thread timer diagnostics, active job, "
            "composite scene revision, and local security policy summary. Distinguishes "
            "server-online/plugin-offline cleanly without failing when MD is closed."
        ),
    )
    def md_get_status(instance_id: str | None = None) -> CallToolResult:
        instances = client.discover_instances(prune_dead=True)
        if not instances and not instance_id:
            return ok_result(
                {
                    "server_online": True,
                    "plugin_online": False,
                    "instance_count": 0,
                    "message": (
                        "MD MCP Server is online, but no running Marvelous Designer bridge "
                        "instance was detected. Open Marvelous Designer and run plugin/md_mcp_plugin.py."
                    ),
                }
            )
        try:
            status = client.call("bridge.get_status", {}, instance_id=instance_id)
            return ok_result(
                {
                    "server_online": True,
                    "plugin_online": True,
                    **status,
                }
            )
        except BridgeRPCError as err:
            return error_result(err)

    @mcp.tool(
        name="md_get_operation_status",
        description=(
            "Read-only. Query the execution state (queued, running, succeeded, failed, "
            "cancelled, unknown) and completed_steps/total_steps progress of an operation "
            "by operation_id. Always call this after a timeout or disconnect before retrying."
        ),
    )
    def md_get_operation_status(
        operation_id: str | None = None,
        instance_id: str | None = None,
    ) -> CallToolResult:
        params: dict[str, Any] = {}
        if operation_id:
            params["operation_id"] = operation_id
        return run_bridge_tool(
            lambda: client.call("operation.status", params, instance_id=instance_id)
        )

    @mcp.tool(
        name="md_cancel_operation",
        description=(
            "Control action. Request cancellation of an active chunked simulation or queued "
            "operation on the target Marvelous Designer instance via IPC and local STOP_SIM beacon."
        ),
    )
    def md_cancel_operation(
        operation_id: str | None = None,
        write_stop_beacon: bool = True,
        instance_id: str | None = None,
    ) -> CallToolResult:
        def _cancel() -> dict[str, Any]:
            inst = client.resolve_instance(instance_id)
            beacon_written = False
            if write_stop_beacon and not operation_id:
                runtime_dir = config.runtime_dir(inst.instance_id)
                if runtime_dir.is_dir():
                    beacon: Path = runtime_dir / "STOP_SIM"
                    beacon.write_text("stop\n", encoding="utf-8")
                    beacon_written = True

            params: dict[str, Any] = {}
            if operation_id:
                params["operation_id"] = operation_id
            rpc_res = client.call(
                "operation.cancel", params, instance_id=inst.instance_id, is_mutating=True
            )
            return {
                "instance_id": inst.instance_id,
                "stop_beacon_written": beacon_written,
                **rpc_res,
            }

        return run_bridge_tool(_cancel)

    @mcp.tool(
        name="md_get_scene_summary",
        description=(
            "Read-only. Retrieve the composite scene revision, active project metadata, "
            "avatars, all 2D/3D pattern pieces (name, duplicate-name warning, area_mm2, "
            "bounding_box, line_count, line_lengths_mm, particle_distance_mm, layer, fabric_index, "
            "arrangement, seamline_groups), fabrics, and seamline group count."
        ),
    )
    def md_get_scene_summary(instance_id: str | None = None) -> CallToolResult:
        return run_bridge_tool(
            lambda: _normalize_fabrics(
                client.call("scene.get_summary", {}, instance_id=instance_id)
            )
        )

    @mcp.tool(
        name="md_inspect_pattern",
        description=(
            "Read-only. Deeply inspect a specific pattern piece by unique pattern_name "
            "(and optional pattern_index to disambiguate duplicate names). Returns host "
            "line_index -> arc_length_mm table, attached seamline groups, and raw host "
            "pattern geometry information."
        ),
    )
    def md_inspect_pattern(
        pattern_name: str | None = None,
        pattern_index: int | None = None,
        instance_id: str | None = None,
    ) -> CallToolResult:
        params: dict[str, Any] = {}
        if pattern_name is not None:
            params["pattern_name"] = pattern_name
        if pattern_index is not None:
            params["pattern_index"] = pattern_index
        return run_bridge_tool(
            lambda: client.call("pattern.inspect", params, instance_id=instance_id)
        )

    @mcp.tool(
        name="md_list_seamlines",
        description=(
            "Read-only. List all seamline pair groups in the active scene, optionally "
            "filtered to seamlines attached to a target pattern_name / pattern_index."
        ),
    )
    def md_list_seamlines(
        pattern_name: str | None = None,
        pattern_index: int | None = None,
        instance_id: str | None = None,
    ) -> CallToolResult:
        params: dict[str, Any] = {}
        if pattern_name is not None:
            params["pattern_name"] = pattern_name
        if pattern_index is not None:
            params["pattern_index"] = pattern_index
        return run_bridge_tool(
            lambda: client.call("seamline.list", params, instance_id=instance_id)
        )

    @mcp.tool(
        name="md_list_fabrics",
        description=(
            "Read-only. List fabrics in the active Object Browser (material type, texture map "
            "paths, assigned patterns) and optionally scan authorized read-only asset roots "
            "for built-in .zfab fabric presets. include_details returns raw host metadata and, when available, thickness_mm and weight_g_per_m2."
        ),
    )
    def md_list_fabrics(
        include_builtin_presets: bool = False,
        preset_query: str = "",
        max_presets: int = 50,
        fabric_index: int | None = None,
        include_details: bool = False,
        instance_id: str | None = None,
    ) -> CallToolResult:
        params: dict[str, Any] = {
            "include_builtin_presets": include_builtin_presets,
            "include_details": include_details,
        }
        if fabric_index is not None:
            params["fabric_index"] = fabric_index

        def list_fabrics() -> dict[str, Any]:
            result = client.call("fabric.list", params, instance_id=instance_id)
            _normalize_fabrics(result)
            if include_details and any("host_details" not in f for f in result["scene_fabrics"]):
                raise BridgeRPCError(
                    "UNSUPPORTED_CAPABILITY", "Reload the MD bridge to read fabric details."
                )
            roots = result.pop("asset_roots", [])
            presets = (
                _scan_presets(config, roots, preset_query, max(1, min(500, max_presets)))
                if roots
                else []
            )
            return {**result, "preset_count": len(presets), "available_presets": presets}

        return run_bridge_tool(list_fabrics)

    @mcp.tool(
        name="md_list_arrangement_points",
        description=(
            "Read-only. List available 3D Avatar arrangement points in the active scene "
            "and current per-pattern 3D arrangement bindings."
        ),
    )
    def md_list_arrangement_points(instance_id: str | None = None) -> CallToolResult:
        return run_bridge_tool(lambda: client.call("arrangement.list", {}, instance_id=instance_id))
