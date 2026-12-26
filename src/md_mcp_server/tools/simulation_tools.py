"""Phase 2 3D arrangement placement, wind controller, and progressive chunked simulation tools."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from functools import partial
from typing import Any, Literal

import anyio
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult

from .._plugin.md_bridge.inputs import binding_notice, validate_binding
from ..config import ServerConfig
from ..ipc_client import BridgeClientManager
from ..protocol import BridgeRPCError
from .common import ensure_operation_id, error_result, ok_result, run_bridge_tool


def register_simulation_tools(
    mcp: MCPServer,
    client: BridgeClientManager,
    config: ServerConfig,
) -> Callable[..., Awaitable[CallToolResult]]:
    @mcp.tool(
        name="md_set_pattern_arrangement",
        description=(
            "Bind one or more patterns onto 3D Avatar arrangement points before simulation. "
            "Each assignment entry accepts `{pattern_name, arrangement_index | arrangement_name, "
            "position_offset: [x, y, offset], orientation}`. Use integer offsets. Binding does not prove movement. Verify views and crossings. Never reset fitted layers."
        ),
    )
    def md_set_pattern_arrangement(
        assignments: list[dict[str, Any]],
        expected_revision: str,
        operation_id: str | None = None,
        instance_id: str | None = None,
    ) -> CallToolResult:
        if not assignments:
            return error_result(
                BridgeRPCError("INVALID_PARAMETERS", "Provide at least one assignment.")
            )
        try:
            for spec in assignments:
                validate_binding(spec)
        except ValueError as exc:
            return error_result(BridgeRPCError("INVALID_PARAMETERS", str(exc)))
        op_id = ensure_operation_id(operation_id, "arr")
        return run_bridge_tool(
            lambda: (
                binding_notice()
                | client.call(
                    "arrangement.set",
                    {
                        "operation_id": op_id,
                        "expected_revision": expected_revision,
                        "assignments": assignments,
                    },
                    instance_id=instance_id,
                    is_mutating=True,
                )
            )
        )

    @mcp.tool(
        name="md_reset_arrangement",
        description=(
            "Reset 3D cloth arrangement (`mode='reset'` -> ResetClothArrangement, or "
            "`mode='redrape'` -> ReDrape3DArrangement) after creating a fail-closed .zprj checkpoint."
        ),
    )
    def md_reset_arrangement(
        expected_revision: str,
        mode: str = "reset",
        create_checkpoint: bool = True,
        operation_id: str | None = None,
        instance_id: str | None = None,
    ) -> CallToolResult:
        op_id = ensure_operation_id(operation_id, "rstarr")
        return run_bridge_tool(
            lambda: client.call(
                "arrangement.reset",
                {
                    "operation_id": op_id,
                    "expected_revision": expected_revision,
                    "mode": mode,
                    "create_checkpoint": create_checkpoint,
                },
                instance_id=instance_id,
                is_mutating=True,
            )
        )

    @mcp.tool(
        name="md_configure_wind",
        description=(
            "Configure Marvelous Designer's WindControllerOptions (strength, decay, frequency, "
            "turbulence, wind_type, direction [x, y, z], active). Reports host capability for "
            "explicit active toggle vs strength=0 deactivation."
        ),
    )
    def md_configure_wind(
        expected_revision: str,
        active: bool | None = None,
        strength: float | None = None,
        decay: float | None = None,
        frequency: float | None = None,
        turbulence: float | None = None,
        wind_type: int | None = None,
        direction: list[float] | None = None,
        controller_index: int = 0,
        operation_id: str | None = None,
        instance_id: str | None = None,
    ) -> CallToolResult:
        op_id = ensure_operation_id(operation_id, "wind")
        params: dict[str, Any] = {
            "operation_id": op_id,
            "expected_revision": expected_revision,
            "controller_index": controller_index,
        }
        for key, val in (
            ("active", active),
            ("strength", strength),
            ("decay", decay),
            ("frequency", frequency),
            ("turbulence", turbulence),
            ("wind_type", wind_type),
            ("direction", direction),
        ):
            if val is not None:
                params[key] = val

        return run_bridge_tool(
            lambda: client.call(
                "wind.configure",
                params,
                instance_id=instance_id,
                is_mutating=True,
            )
        )

    @mcp.tool(
        name="md_simulate_drape",
        description=(
            "Run progressive chunked cloth physics simulation on Marvelous Designer's main "
            "thread without freezing the viewport. Automatically checks 3D arrangement "
            "bindings or per-call confirmed_placements mapping exact scene names to manual, supported, attached or wrapped after visual verification. Never use this to position cloth. Saves a fail-closed .zprj checkpoint before simulating, supports "
            "multi-stage coarse-to-fine draping (`stages=[{particle_distance_mm: 20, steps: 80}, "
            "{particle_distance_mm: 8, steps: 60}]`), and responds between chunks to "
            "`md_cancel_operation` or `md-mcp stop`. Set `async_run=True` to return the "
            "running `operation_id` handle immediately without waiting."
        ),
    )
    async def md_simulate_drape(
        expected_revision: str,
        steps: int = 100,
        chunk_size: int = 20,
        stages: list[dict[str, Any]] | None = None,
        particle_distance_mm: float | None = None,
        quality: int | None = None,
        layer_collision: bool | None = None,
        create_checkpoint: bool = True,
        allow_unarranged_flat_sim: bool = False,
        confirmed_placements: dict[str, Literal["manual", "supported", "attached", "wrapped"]]
        | None = None,
        async_run: bool = False,
        wait_timeout_sec: float = 90.0,
        operation_id: str | None = None,
        instance_id: str | None = None,
    ) -> CallToolResult:
        op_id = ensure_operation_id(operation_id, "sim")
        try:
            inst = await anyio.to_thread.run_sync(client.resolve_instance, instance_id)
            start_res = await anyio.to_thread.run_sync(
                partial(
                    client.call,
                    "sim.drape",
                    {
                        "operation_id": op_id,
                        "expected_revision": expected_revision,
                        "steps": steps,
                        "chunk_size": chunk_size,
                        "stages": stages,
                        "particle_distance_mm": particle_distance_mm,
                        "quality": quality,
                        "layer_collision": layer_collision,
                        "create_checkpoint": create_checkpoint,
                        "allow_unarranged_flat_sim": allow_unarranged_flat_sim,
                        **(
                            {"confirmed_placements": confirmed_placements}
                            if confirmed_placements is not None
                            else {}
                        ),
                    },
                    instance_id=inst.instance_id,
                    is_mutating=True,
                )
            )
        except BridgeRPCError as err:
            return error_result(err)

        if async_run and start_res.get("status") not in ("failed", "cancelled"):
            return ok_result(start_res)

        # Wait progressively via non-blocking operation.status polling so the plugin's
        # main-thread message loop and TCP socket stay unblocked and cancellable!
        deadline = time.monotonic() + max(2.0, min(300.0, float(wait_timeout_sec)))
        last_status = start_res
        while True:
            st = last_status.get("status")
            if st == "succeeded":
                res_payload = last_status.get("result") or last_status
                return ok_result(res_payload)
            if st == "cancelled":
                res_payload = last_status.get("result") or {}
                return error_result(
                    BridgeRPCError(
                        "SIMULATION_ABORTED",
                        f"Simulation '{op_id}' was cancelled after {last_status.get('completed_steps', 0)}/{last_status.get('total_steps', 0)} steps.",
                        code=-32007,
                        suggestion="Inspect current drape with md_capture_views or roll back via md_restore_checkpoint.",
                        instance_id=inst.instance_id,
                        operation_id=op_id,
                        data={**last_status, **res_payload},
                    )
                )
            if st == "failed":
                err_obj = last_status.get("error") or {}
                res_payload = last_status.get("result") or {}
                return error_result(
                    BridgeRPCError(
                        str(err_obj.get("error_type", "SIMULATION_FAILED")),
                        str(err_obj.get("message", f"Simulation '{op_id}' failed.")),
                        code=int(err_obj.get("code", -32007)),
                        suggestion="Restore pre-simulation state via md_restore_checkpoint with checkpoint_id.",
                        instance_id=inst.instance_id,
                        operation_id=op_id,
                        data={**last_status, **res_payload},
                    )
                )

            if st == "unknown":
                return error_result(
                    BridgeRPCError(
                        "OUTCOME_UNKNOWN",
                        "Simulation record no longer available.",
                        operation_id=op_id,
                        instance_id=inst.instance_id,
                    )
                )
            if time.monotonic() >= deadline:
                break
            await anyio.sleep(0.04)
            try:
                last_status = await anyio.to_thread.run_sync(
                    partial(
                        client.call,
                        "operation.status",
                        {"operation_id": op_id},
                        instance_id=inst.instance_id,
                        is_mutating=False,
                        timeout_sec=max(0.1, deadline - time.monotonic()),
                    )
                )
            except BridgeRPCError as err:
                return error_result(err)

        return error_result(
            BridgeRPCError(
                "OUTCOME_UNKNOWN",
                f"Simulation '{op_id}' is still running after {wait_timeout_sec}s ({last_status.get('completed_steps')}/{last_status.get('total_steps')} steps).",
                code=-32010,
                suggestion="Poll md_get_operation_status with operation_id or cancel with md_cancel_operation.",
                instance_id=inst.instance_id,
                operation_id=op_id,
                data=last_status,
            )
        )

    return md_simulate_drape
