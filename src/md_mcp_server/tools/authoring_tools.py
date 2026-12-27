"""Phase 2 checkpoint, 2D pattern authoring, declarative garment batch, and seamline tools."""

from __future__ import annotations

import base64
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult

from .._plugin.md_bridge.detailing import validate_texture
from .._plugin.md_bridge.inputs import validate_binding
from .._plugin.md_bridge.policy import PolicyViolationError, SecurityPolicy
from ..cad import (
    GarmentDSLCompileError,
    GeometryValidationError,
    apply_straight_edge_splits,
    compile_garment_batch,
    validate_and_normalize_pattern,
)
from ..cad.garment_dsl import _resolve_builtin_fabric_path, validate_internal_shapes
from ..cad.plaid import Repeat, encode_tile, plaid_tile, windowpane
from ..config import ServerConfig
from ..ipc_client import BridgeClientManager
from ..knowledge import Knowledge
from ..protocol import BridgeRPCError
from ..vision import render_2d_blueprint_png
from .common import (
    ensure_operation_id,
    error_result,
    multi_image_and_text_result,
    ok_result,
    run_bridge_tool,
)
from .spatial_tools import register_spatial_tools
from .template_tools import register_template_tools


def register_authoring_tools(
    mcp: MCPServer,
    client: BridgeClientManager,
    config: ServerConfig,
    knowledge: Knowledge | None = None,
) -> None:
    register_spatial_tools(mcp, client, config, knowledge)

    @mcp.tool(
        name="md_create_plaid_texture",
        description=(
            "Preview a seamless plaid PNG offline. Default is a pine windowpane. "
            "Supply custom warp (vertical) and optional weft (horizontal, defaults to warp) "
            "as lists of {color:'#RRGGBB', width:pixel_count}. Each axis must total 4..2048 "
            "pixels, divisible by four. Omit output_path for preview only or give a new absolute "
            ".png path under an authorized export root. Does not change MD. Check the fabric "
            "index before applying via md_set_fabric_texture. Inspect scale and seam alignment in MD."
        ),
    )
    def create_plaid_texture(
        warp: Repeat | None = None,
        weft: Repeat | None = None,
        output_path: str | None = None,
    ) -> CallToolResult:
        try:
            tile = plaid_tile(windowpane() if warp is None else warp, weft)
            data = encode_tile(tile)
            path = None
            if output_path is not None:
                policy = SecurityPolicy.from_dict(
                    config.read_policy(),
                    policy_file=config.policy_file or config.state_dir / "policy.json",
                )
                path = policy.project_path("texture.create", output_path)
                with path.open("xb") as handle:
                    handle.write(data)
            size = list(tile.size)
            if max(size) > 512:
                tile.thumbnail((512, 512))
                data = encode_tile(tile)
            return multi_image_and_text_result(
                [base64.b64encode(data).decode("ascii")],
                dict(size_px=size, path=str(path) if path else None, created=path is not None),
            )
        except (PolicyViolationError, OSError, ValueError, RuntimeError) as exc:
            return error_result(BridgeRPCError("INVALID_PARAMETERS", str(exc)))

    @mcp.tool(
        name="md_set_fabric_texture",
        description="Assign a local PNG base texture to an existing assigned fabric. Changes ALL pieces sharing that index. Use md_list_fabrics first. Requires an authorized absolute asset or export path, creates a checkpoint, and verifies the returned file name.",
    )
    def set_texture(
        fabric_index: int,
        path: str,
        expected_revision: str,
        operation_id: str | None = None,
        instance_id: str | None = None,
    ):
        try:
            policy = SecurityPolicy.from_dict(
                config.read_policy(),
                policy_file=config.policy_file or config.state_dir / "policy.json",
            )
            texture = policy.validate_read_path(path, must_exist=True)
            validate_texture(texture)
        except (PolicyViolationError, OSError, ValueError, RuntimeError) as exc:
            return error_result(BridgeRPCError("INVALID_PARAMETERS", str(exc)))
        return run_bridge_tool(
            lambda: client.call(
                "fabric.texture",
                dict(
                    fabric_index=fabric_index,
                    path=str(texture),
                    expected_revision=expected_revision,
                    operation_id=ensure_operation_id(operation_id, "texture"),
                ),
                instance_id=instance_id,
                is_mutating=True,
                timeout_sec=max(90, config.default_timeout_sec),
            )
        )

    @mcp.tool(
        name="md_assign_fabric_preset",
        description="Load one library .zfab by filename from md_list_fabrics, assign to uniquely named existing panels, and check indices. Creates a checkpoint. MD may change the current fabric. Reuse the returned fabric_index via md_set_pattern_properties for later pieces.",
    )
    def assign_preset(
        preset: str,
        patterns: list[str],
        expected_revision: str,
        operation_id: str | None = None,
        instance_id: str | None = None,
    ) -> CallToolResult:
        try:
            roots = config.read_policy().get("read_only_asset_roots", [])
            path = _resolve_builtin_fabric_path(preset, roots)
            if not path:
                raise ValueError("Preset not found in authorized library.")
            if (
                not patterns
                or len(set(patterns)) != len(patterns)
                or not all(n.strip() for n in patterns)
            ):
                raise ValueError("Supply distinct target pattern names.")
        except ValueError as exc:
            return error_result(BridgeRPCError("INVALID_PARAMETERS", str(exc)))
        op = ensure_operation_id(operation_id, "preset")
        return run_bridge_tool(
            lambda: dict(
                operation_id=op,
                **client.call(
                    "fabric.assign",
                    dict(
                        resolved_path=path,
                        patterns=patterns,
                        operation_id=op,
                        expected_revision=expected_revision,
                    ),
                    instance_id=instance_id,
                    is_mutating=True,
                    timeout_sec=max(config.default_timeout_sec, 90),
                ),
            )
        )

    @mcp.tool(
        name="md_import_avatar_with_points",
        description="Import a trusted authorized OBJ into an empty scene, request MD auto-generated arrangement points and verify readback. Does not modify an existing avatar. Requires updated host bridge.",
    )
    def import_avatar(
        obj_path: str,
        expected_revision: str,
        scale: float = 1.0,
        operation_id: str | None = None,
        instance_id: str | None = None,
    ) -> CallToolResult:
        return run_bridge_tool(
            lambda: client.call(
                "avatar.import_with_points",
                dict(
                    obj_path=obj_path,
                    scale=scale,
                    expected_revision=expected_revision,
                    operation_id=ensure_operation_id(operation_id, "avatar"),
                ),
                instance_id=instance_id,
                is_mutating=True,
                timeout_sec=max(90, config.default_timeout_sec),
            )
        )

    @mcp.tool(
        name="md_create_checkpoint",
        description=(
            "Save a full-project (.zprj) checkpoint into the instance's private ring buffer "
            "via ExportZPrjW. The active Ctrl+S target can change to a private copy. Check save_notice and use md_save_project for a permanent copy."
        ),
    )
    def md_create_checkpoint(
        label: str = "manual_checkpoint",
        protected_baseline: bool = False,
        operation_id: str | None = None,
        instance_id: str | None = None,
    ) -> CallToolResult:
        op_id = ensure_operation_id(operation_id, "chk")
        return run_bridge_tool(
            lambda: client.call(
                "checkpoint.create",
                {
                    "operation_id": op_id,
                    "label": label,
                    "protected_baseline": protected_baseline,
                },
                instance_id=instance_id,
                is_mutating=True,
            )
        )

    @mcp.tool(
        name="md_restore_checkpoint",
        description=(
            "Restore the active Marvelous Designer session to a previously saved .zprj "
            "checkpoint_id. Automatically saves a pre_restore escape snapshot first, "
            "increments project_gen to invalidate stale handles, and verifies restored "
            "avatar, pattern, fabric, and seamline counts."
        ),
    )
    def md_restore_checkpoint(
        checkpoint_id: str,
        expected_revision: str,
        save_escape_copy: bool = True,
        operation_id: str | None = None,
        instance_id: str | None = None,
    ) -> CallToolResult:
        op_id = ensure_operation_id(operation_id, "restore")
        params: dict[str, Any] = {
            "operation_id": op_id,
            "checkpoint_id": checkpoint_id,
            "save_escape_copy": save_escape_copy,
        }
        params["expected_revision"] = expected_revision
        return run_bridge_tool(
            lambda: client.call(
                "checkpoint.restore",
                params,
                instance_id=instance_id,
                is_mutating=True,
            )
        )

    @mcp.tool(
        name="md_new_project",
        description=(
            "Initialize a fresh empty project in Marvelous Designer. Requires current "
            "expected_revision and saves a fail-closed .zprj checkpoint first if the "
            "current scene is non-empty."
        ),
    )
    def md_new_project(
        expected_revision: str,
        create_checkpoint: bool = True,
        operation_id: str | None = None,
        instance_id: str | None = None,
    ) -> CallToolResult:
        op_id = ensure_operation_id(operation_id, "newproj")
        return run_bridge_tool(
            lambda: client.call(
                "project.new",
                {
                    "operation_id": op_id,
                    "expected_revision": expected_revision,
                    "create_checkpoint": create_checkpoint,
                },
                instance_id=instance_id,
                is_mutating=True,
            )
        )

    @mcp.tool(
        name="md_create_pattern",
        description=(
            "Create a single validated 2D pattern piece from millimeter coordinates "
            "`[{x, y, type}]` (type 0=corner, 2/3=spline curve control points). Automatically "
            "rejects self-intersections/NaN, normalizes CW contours to CCW (returning any "
            "old->new edge index mapping), verifies host readback edge count, and optionally "
            "binds layer, particle_distance_mm, fabric_index, internal_shapes, and 3D arrangement. "
            "Internal points are absolute 2D positions. Apply offset_2d_mm to them before submission."
        ),
    )
    def md_create_pattern(
        name: str,
        points: list[dict[str, Any]],
        expected_revision: str,
        offset_2d_mm: list[float] | None = None,
        edge_splits: list[dict[str, Any]] | None = None,
        normalize_winding: bool = True,
        particle_distance_mm: float = 15.0,
        layer: int = 0,
        freeze: bool | None = None,
        strengthen: bool | None = None,
        solidify: bool | None = None,
        mesh_type: str | None = None,
        fabric_index: int | None = None,
        internal_shapes: list[dict[str, Any]] | None = None,
        arrangement: dict[str, Any] | None = None,
        create_checkpoint: bool = True,
        operation_id: str | None = None,
        instance_id: str | None = None,
    ) -> CallToolResult:
        try:
            if offset_2d_mm is not None and len(offset_2d_mm) != 2:
                raise GarmentDSLCompileError("offset_2d_mm must have exactly two values.")
            if particle_distance_mm is not None and not 1 <= particle_distance_mm <= 200:
                raise GarmentDSLCompileError("particle_distance_mm must be in [1,200].")
            if arrangement is not None:
                validate_binding(arrangement)
            split_pts = apply_straight_edge_splits(points, edge_splits)
            ox, oy = (
                (float(offset_2d_mm[0]), float(offset_2d_mm[1])) if offset_2d_mm else (0.0, 0.0)
            )
            shifted = [
                {"x": round(pt["x"] + ox, 4), "y": round(pt["y"] + oy, 4), "type": pt["type"]}
                for pt in split_pts
            ]
            geom = validate_and_normalize_pattern(shifted, normalize_winding=normalize_winding)
            validate_internal_shapes(internal_shapes, geometry=geom, pattern_name=name)
        except (GeometryValidationError, GarmentDSLCompileError, ValueError, TypeError) as exc:
            return error_result(
                BridgeRPCError(
                    "GEOMETRY_INVALID",
                    str(exc),
                    code=-32005,
                    suggestion="Check vertex coordinates (mm), non-self-intersection, and VertexType (0, 2, 3).",
                )
            )

        op_id = ensure_operation_id(operation_id, "pat")
        rpc_params: dict[str, Any] = {
            "operation_id": op_id,
            "expected_revision": expected_revision,
            "create_checkpoint": create_checkpoint,
            "name": name,
            "points": [v.as_tuple() for v in geom.normalized_vertices],
            "expected_segment_count": len(geom.segments),
            "particle_distance_mm": particle_distance_mm,
            "layer": layer,
            "freeze": freeze,
            "strengthen": strengthen,
            "solidify": solidify,
            "mesh_type": mesh_type,
            "fabric_index": fabric_index,
            "internal_shapes": internal_shapes or [],
            "arrangement": arrangement,
        }

        def _call() -> dict[str, Any]:
            res = client.call(
                "pattern.create",
                rpc_params,
                instance_id=instance_id,
                is_mutating=True,
            )
            res["cad_preflight"] = {
                "original_winding": geom.original_winding,
                "winding_reversed": geom.winding_reversed,
                "area_mm2": geom.area_mm2,
                "old_to_new_edge_map": geom.old_to_new_segment_map,
            }
            return res

        return run_bridge_tool(_call)

    @mcp.tool(
        name="md_build_garment_batch",
        description=(
            "Primary declarative garment authoring tool. Validates and builds multiple 2D "
            "patterns, loads/binds fabrics, sets 3D Avatar arrangement points, verifies true "
            "host edge arc-length ratios, and stitches all seamlines in one checkpoint-guarded "
            "batch (with automatic rollback on mid-batch failure). Always run with dry_run=True "
            "first to preflight geometry, CW->CCW edge remappings, and seam length ratios!"
        ),
    )
    def md_build_garment_batch(
        patterns: list[dict[str, Any]],
        seams: list[dict[str, Any]] | None = None,
        fabrics: list[dict[str, Any]] | None = None,
        garment_name: str = "Garment_Batch",
        expected_revision: str | None = None,
        dry_run: bool = False,
        include_preview_on_dry_run: bool = False,
        normalize_winding: bool = True,
        default_particle_distance_mm: float = 15.0,
        create_checkpoint: bool = True,
        auto_rollback_on_failure: bool = True,
        operation_id: str | None = None,
        instance_id: str | None = None,
    ) -> CallToolResult:
        asset_roots = [str(p) for p in config.read_policy().get("read_only_asset_roots", []) if p]

        # When online, fetch current pattern names during dry_run if possible to warn on collisions early
        existing_names: set[str] = set()
        current_rev: str | None = None
        if dry_run:
            try:
                if client.discover_instances(prune_dead=True):
                    summary = client.call("scene.get_summary", {}, instance_id=instance_id)
                    existing_names = {
                        str(p["name"]) for p in summary.get("patterns", []) if p.get("name")
                    }
                    current_rev = summary.get("revision")
            except BridgeRPCError as err:
                return error_result(err)

        dsl_input = {
            "garment_name": garment_name,
            "dry_run": dry_run,
            "normalize_winding": normalize_winding,
            "default_particle_distance_mm": default_particle_distance_mm,
            "create_checkpoint": create_checkpoint,
            "auto_rollback_on_failure": auto_rollback_on_failure,
            "fabrics": fabrics or [],
            "patterns": patterns,
            "seams": seams or [],
        }

        try:
            compiled = compile_garment_batch(
                dsl_input,
                read_only_asset_roots=asset_roots,
                existing_pattern_names=existing_names,
            )
        except (GarmentDSLCompileError, GeometryValidationError, ValueError, TypeError) as exc:
            return error_result(
                BridgeRPCError(
                    "GEOMETRY_INVALID",
                    str(exc),
                    code=-32005,
                    suggestion="Fix the reported pattern contour or seam edge pairing and re-run dry_run=True.",
                )
            )

        if dry_run:
            report_payload: dict[str, Any] = {
                "dry_run": True,
                "preflight_passed": True,
                "observed_revision": current_rev,
                "preflight": compiled.preflight_report,
            }
            if include_preview_on_dry_run:
                b64, bp_meta = render_2d_blueprint_png(
                    compiled.blueprint_patterns,
                    provenance="dsl_preview",
                    max_size=config.view_max_size,
                )
                report_payload["dsl_preview_2d"] = bp_meta
                return multi_image_and_text_result([b64], report_payload)
            return ok_result(report_payload)

        if not expected_revision or not expected_revision.strip():
            return error_result(
                BridgeRPCError(
                    "STALE_TARGET",
                    "expected_revision is required when dry_run=False.",
                    code=-32009,
                    suggestion="Call md_get_scene_summary (or dry_run=True) to obtain current revision first.",
                )
            )

        op_id = ensure_operation_id(operation_id, "batch")
        rpc_payload = {
            **compiled.bridge_payload,
            "operation_id": op_id,
            "expected_revision": expected_revision.strip(),
        }

        def _submit() -> dict[str, Any]:
            res = client.call(
                "garment.build_batch",
                rpc_payload,
                timeout_sec=max(
                    config.default_timeout_sec,
                    min(
                        600,
                        10
                        + len(patterns) * 2
                        + 4 * len(seams or [])
                        + sum(len(p.get("internal_shapes") or []) for p in patterns),
                    ),
                ),
                instance_id=instance_id,
                is_mutating=True,
            )
            res["winding_remaps"] = compiled.preflight_report["winding_remaps"]
            return res

        return run_bridge_tool(_submit)

    @mcp.tool(
        name="md_set_pattern_properties",
        description=(
            "Batch-modify properties on existing uniquely-named patterns: new_name, "
            "particle_distance_mm, layer, freeze, strengthen, solidify, mesh_type "
            "('quad' or 'triangle'), fabric_index, pos_2d_mm, move_2d_mm, width_shrinkage_pct "
            "or height_shrinkage_pct (50..150), edge_elastic=[{edge:0,enabled:true,ratio_pct:70,strength:10}] "
            "or [{edge:0,enabled:false}]. Use verified zero-based contour edges. No elastic or "
            "freeze readback. Checkpoint first. Mesh changes can take minutes. Read back and "
            "recheck crossings before simulating. See md_plan_tension for progressive release."
        ),
    )
    def md_set_pattern_properties(
        updates: list[dict[str, Any]],
        expected_revision: str,
        operation_id: str | None = None,
        instance_id: str | None = None,
    ) -> CallToolResult:
        op_id = ensure_operation_id(operation_id, "props")
        # Changing topology on dense, sewn layers can block the host for minutes.
        remesh = any(
            u.get("mesh_type") is not None or u.get("particle_distance_mm") is not None
            for u in updates
        )
        return run_bridge_tool(
            lambda: client.call(
                "pattern.set_properties",
                {
                    "operation_id": op_id,
                    "expected_revision": expected_revision,
                    "updates": updates,
                },
                timeout_sec=max(config.default_timeout_sec, 600)
                if remesh
                else config.default_timeout_sec,
                instance_id=instance_id,
                is_mutating=True,
            )
        )

    @mcp.tool(
        name="md_delete_patterns",
        description=(
            "Safely delete one or more uniquely-named pattern pieces after creating a "
            "fail-closed .zprj checkpoint. Deletes strictly in descending index order "
            "to prevent mid-batch index shift."
        ),
    )
    def md_delete_patterns(
        pattern_names: list[str],
        expected_revision: str,
        operation_id: str | None = None,
        instance_id: str | None = None,
    ) -> CallToolResult:
        op_id = ensure_operation_id(operation_id, "delpat")
        return run_bridge_tool(
            lambda: client.call(
                "pattern.delete",
                {
                    "operation_id": op_id,
                    "expected_revision": expected_revision,
                    "pattern_names": pattern_names,
                },
                instance_id=instance_id,
                is_mutating=True,
            )
        )

    @mcp.tool(
        name="md_add_seamlines",
        description=(
            "Stitch whole-edge seamlines between existing uniquely-named patterns. "
            "Each seam entry accepts `{pattern_a, edge_a, pattern_b, edge_b, pairing}` "
            "where pairing is 'start_to_end' (default facing edges -> dir_a=True, dir_b=False), "
            "'start_to_start' (dir_a=True, dir_b=True), or explicit `direction_a`/`direction_b` "
            "booleans. For an open straight internal line also set internal_a or internal_b to its zero-based shape index, and use edge_a or edge_b as the segment within that shape. Inspect the 2D readback first. Verifies lengths and new seams. No native Turned setting."
        ),
    )
    def md_add_seamlines(
        seams: list[dict[str, Any]],
        expected_revision: str,
        create_checkpoint: bool = True,
        operation_id: str | None = None,
        instance_id: str | None = None,
    ) -> CallToolResult:
        normalized_seams: list[dict[str, Any]] = []
        for idx, item in enumerate(seams):
            if not isinstance(item, dict):
                return error_result(
                    BridgeRPCError(
                        "GEOMETRY_INVALID", f"Seam #{idx} must be an object.", code=-32005
                    )
                )
            pat_a = str(item.get("pattern_a", "")).strip()
            pat_b = str(item.get("pattern_b", "")).strip()
            if not pat_a or not pat_b or item.get("edge_a") is None or item.get("edge_b") is None:
                return error_result(
                    BridgeRPCError(
                        "GEOMETRY_INVALID",
                        f"Seam #{idx} requires pattern_a, edge_a, pattern_b, and edge_b.",
                        code=-32005,
                    )
                )

            if (
                type(item["edge_a"]) is not int
                or type(item["edge_b"]) is not int
                or type(item.get("allow_gather_pleat", False)) is not bool
            ):
                return error_result(
                    BridgeRPCError(
                        "GEOMETRY_INVALID",
                        "Expected integer edge indices and a boolean gathering flag.",
                    )
                )
            if item.get("direction_a") is not None or item.get("direction_b") is not None:
                if (
                    type(item.get("direction_a")) is not bool
                    or type(item.get("direction_b")) is not bool
                ):
                    return error_result(
                        BridgeRPCError("GEOMETRY_INVALID", "Both seam directions must be booleans.")
                    )
                dir_a = bool(item["direction_a"])
                dir_b = bool(item["direction_b"])
            else:
                pairing = str(item.get("pairing", "start_to_end")).strip().lower()
                if pairing == "start_to_end":
                    dir_a, dir_b = True, False
                elif pairing == "start_to_start":
                    dir_a, dir_b = True, True
                else:
                    return error_result(
                        BridgeRPCError(
                            "SEAMLINE_TOPOLOGY_ERROR",
                            f"Seam #{idx}: md_add_seamlines on existing host patterns requires explicit "
                            "pairing='start_to_end', pairing='start_to_start', or direction_a/direction_b booleans.",
                            code=-32004,
                        )
                    )

            internal = {k: item[k] for k in ("internal_a", "internal_b") if k in item}
            if any(type(v) is not int or v < 0 for v in internal.values()) or (
                internal and not create_checkpoint
            ):
                return error_result(
                    BridgeRPCError(
                        "GEOMETRY_INVALID",
                        "Use nonnegative internal shape indices and enable the checkpoint.",
                    )
                )
            allow_gather = bool(item.get("allow_gather_pleat", False))
            normalized_seams.append(
                {
                    **internal,
                    "pattern_a": pat_a,
                    "edge_a": int(item["edge_a"]),
                    "pattern_b": pat_b,
                    "edge_b": int(item["edge_b"]),
                    "direction_a": dir_a,
                    "direction_b": dir_b,
                    "allow_gather_pleat": allow_gather,
                    "min_length_ratio": 0.25 if allow_gather else 0.88,
                    "max_length_ratio": 4.00 if allow_gather else 1.14,
                }
            )

        op_id = ensure_operation_id(operation_id, "seam")
        internal_join = any("internal_a" in x or "internal_b" in x for x in normalized_seams)
        return run_bridge_tool(
            lambda: client.call(
                "seamline.segments" if internal_join else "seamline.add",
                {
                    "operation_id": op_id,
                    "expected_revision": expected_revision,
                    "create_checkpoint": create_checkpoint,
                    "seams": normalized_seams,
                },
                timeout_sec=max(
                    config.default_timeout_sec, min(600, 10 + 5 * len(normalized_seams))
                ),
                instance_id=instance_id,
                is_mutating=True,
            )
        )

    register_template_tools(mcp, md_build_garment_batch, client, md_add_seamlines, knowledge)
