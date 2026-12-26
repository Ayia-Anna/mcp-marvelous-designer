"""MCP surface for the prototype library. Delegate scene writes to guarded batches and cross-stage seam connections."""

from collections import defaultdict
from collections.abc import Callable
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult

from ..cad.arrangement import apply_anchor_offsets, plan_arrangement
from ..cad.assembly import filter_fold_edits, select_stage
from ..cad.blocks import catalog, generate
from ..cad.blocks.pleats import folded_mesh
from ..cad.tension import DeltaInput, GripInput, PullInput, ScaleInput, schedule
from ..cad.wardrobe import Layer, plan
from ..ipc_client import BridgeClientManager
from ..knowledge import Knowledge
from ..protocol import BridgeRPCError
from .common import OFFLINE, error_result, json_text, ok_result


def _bind_presets(patterns: list[dict], presets: dict[str, str]) -> list[dict]:
    """Resolve all roles explicitly. AddFabric can change MD's current fabric."""
    roles = {p["ref"] for p in patterns}
    if unknown := set(presets) - roles - {"*"}:
        raise ValueError(f"Unknown fabric roles: {sorted(unknown)}")
    if "*" not in presets and set(presets) != roles:
        raise ValueError(
            "Set a '*' fabric preset or specify every piece to avoid inheriting the last loaded fabric."
        )
    refs = {}
    for piece in patterns:
        filename = presets.get(piece["ref"], presets.get("*", "")).strip()
        if not filename.lower().endswith(".zfab") or any(c in filename for c in "/\\:"):
            raise ValueError("Use a .zfab filename from md_list_fabrics, without a directory.")
        piece["fabric_ref"] = refs.setdefault(filename, f"fabric{len(refs)}")
    return [dict(ref=ref, builtin_name=name) for name, ref in refs.items()]


def _stage(info, order, stage, dry_run):
    groups = info["components"]
    if not groups:
        if stage or order is not None:
            raise ValueError("wear_order and wear_stage require a combination.")
        return set(info["edge_ids"])
    if order is None:
        order = list(groups)
        if order[0] == "jacket":
            order.reverse()
    if sorted(order) != sorted(groups):
        raise ValueError("wear_order must list each component once from inside to outside.")
    info["wear_order"] = order
    info["next_action"] = (
        "Choose one component. Inspect and settle supported piece groups before adding the next."
    )
    if not stage and dry_run:
        return set(info["edge_ids"])
    if stage not in groups:
        raise ValueError(f"Select one wear_stage. Recommended order: {order}")
    active = set(groups[stage])
    info["wear_stage"] = stage
    info["patterns"] = [p for p in info["patterns"] if p["ref"] in active]
    filter_fold_edits(info)
    info["seams"] = [
        j for j in info["seams"] if j["pattern_a"] in active and j["pattern_b"] in active
    ]
    for key in ("edge_ids", "guide_labels", "pleat_plans", "requested_arrangements"):
        info[key] = {k: v for k, v in info[key].items() if k in active}
    info["unassigned_roles"] = sorted(active - info["requested_arrangements"].keys())
    info["outer_groups"] = [g for g in info["outer_groups"] if set(g) <= active]
    return active


def register_template_tools(
    mcp: MCPServer,
    build_batch: Callable[..., CallToolResult],
    client: BridgeClientManager,
    connect: Callable[..., CallToolResult] | None = None,
    knowledge: Knowledge | None = None,
) -> None:
    @mcp.tool(
        name="md_plan_tension",
        annotations=OFFLINE,
        description=(
            "Offline. Plan free-edge traction with temporary frozen helpers (grips), elastic contraction, "
            "temporary width/height shrinkage and staged unfreezing. Use measured lengths, world target "
            "endpoints in contour order and a perpendicular tail offset in mm. After placement check "
            "edge_review.contact_edge and endpoint direction before sewing. release_groups lists initially "
            "free carriers in unfreeze order. Checkpoint first. No native pins."
        ),
    )
    def plan_tension(
        pulls: list[PullInput] | None = None,
        scales: list[ScaleInput] | None = None,
        release_groups: list[list[str]] | None = None,
        max_delta_pct: DeltaInput = 10,
        grips: list[GripInput] | None = None,
    ) -> CallToolResult:
        try:
            data = schedule(pulls or [], scales or [], release_groups or [], max_delta_pct, grips)
            if knowledge:
                signals = [
                    key
                    for key, value in (
                        ("grips", grips),
                        ("pulls", pulls),
                        ("scales", scales),
                        ("release_groups", release_groups),
                    )
                    if value
                ]
                data.update(knowledge.hints(signals=signals))
            return ok_result(data)
        except ValueError as exc:
            return error_result(BridgeRPCError("GEOMETRY_INVALID", str(exc)))

    @mcp.tool(
        name="md_plan_layers",
        annotations=OFFLINE,
        description="Offline plan for a custom list of components, usually inside first. For a library ID use md_plan_construction. Return assembly groups, separate build requests, ease and colour review. attachments link free named edges across components and return external_seams to add before simulation. support_path budgets a panel edge or strip in material order without placing it. No scene changes. Choose components from md_list_pattern_templates.",
    )
    def plan_layers(
        layers: list[Layer],
        body: dict[str, Any] | None = None,
        unit: Literal["mm", "cm", "in"] = "mm",
        prefix: str = "Layer",
        require_body: bool = False,
    ) -> CallToolResult:
        try:
            data = plan(layers, body or {}, unit, prefix, require_body)
            if knowledge:
                for step, layer in zip(data["steps"], layers, strict=True):
                    signals = [
                        key
                        for key in ("attachments", "support_path", "colors", "fabric_presets")
                        if getattr(layer, key)
                    ]
                    if len(layers) > 1:
                        signals.append("layered")
                    signals.extend("attach:" + link.support_edge for link in layer.attachments)
                    if any(link.fullness > 1 for link in layer.attachments):
                        signals.append("gathered_edge")
                    if layer.component == "fullness_panel" and any(
                        other is not layer
                        and other.component == "fullness_panel"
                        and set(layer.overlap_zones or ()).intersection(other.overlap_zones or ())
                        for other in layers
                    ):
                        signals.append("overlapping_panels")
                    step.update(knowledge.for_draft(layer.component, layer.parameters, signals))
            return ok_result(data)
        except (ValueError, OverflowError) as exc:
            return error_result(BridgeRPCError("GEOMETRY_INVALID", str(exc)))

    @mcp.tool(
        name="md_list_pattern_templates",
        annotations=OFFLINE,
        description=(
            "List apparel, drape and home textile blocks. Pass a template name for body and parameter "
            "fields, measurement definitions, units, defaults and bounds. Search md_search_knowledge for methods and symptoms. Offline, read-only."
        ),
    )
    def list_templates(template: str | None = None) -> CallToolResult:
        try:
            data = catalog(template)
            if knowledge and template:
                data.update(knowledge.hints(template))
            return ok_result(data)
        except ValueError as exc:
            return error_result(BridgeRPCError("GEOMETRY_INVALID", str(exc), code=-32005))

    @mcp.tool(
        name="md_build_pattern_template",
        description=(
            "Preview or build one measured template or a scheduled stage. For custom assemblies use md_plan_layers first. "
            "Preview draft.assembly. To settle pieces in support order pass one-based piece_stage and optionally piece_groups. "
            "Keep the same prefix and parameters. Cross-stage seams are added when both endpoints exist. "
            "Inspect and simulate each supported group before continuing. "
            "Combination writes require one wear_stage at a time. Follow wear_order (inside out), check four views before and after simulation per stage. "
            "Combine separates e.g. jacket+pleated_skirt with component.field parameters. First call md_list_pattern_templates(template=...). Pass net measurements in body, "
            "style, ease or object dimensions in parameters. unit applies to both, excluding counts "
            "and ratios. require_body rejects missing body data. For a fitted bodice use md_fit_darts "
            "first to estimate measurements without arrangement points, then pass reviewed values. "
            "No seam allowances or native fasteners. Optional arrangement_points maps draft piece roles "
            "to exact names from md_list_arrangement_points, never inferred from body size. "
            "auto_arrange uses one live Avatar and semantic point names for apparel. Explicit "
            "names override matches. Explicitly map all shared roles. Review draft.arrangement_plan before writing. "
            "fabric_presets maps roles to .zfab filenames with '*' as default. "
            "auto_layers places outer groups above the base. anchor_offsets adds per-role native "
            "[dx,dy,dz] to live anchors with auto_arrange. Host offsets may be ignored. "
            "include_fold_mesh returns 3D reference panels, not applied MD crease angles. "
            "Use pleat_grid to prepare a free flat panel with three edge intervals per repeat for native Pleats Fold and Pleats Sewing. "
            "For sewn returns set grid_mode=triplet, or waist_finish=triplet on pleated_skirt. Finish each stage's pending_joins and verify native angles before simulation. "
            "layers optionally maps piece roles to nonnegative integer layer numbers. "
            "Preview first (default). To create, "
            "repeat with dry_run=false and expected_revision. Cross-stage seams use a second write. Inspect failures before restoring the pre-stage checkpoint."
        ),
    )
    def build_template(
        template: str,
        body: dict[str, Any] | None = None,
        parameters: dict[str, Any] | None = None,
        unit: Literal["mm", "cm", "in"] = "mm",
        prefix: str | None = None,
        require_body: bool = False,
        piece_groups: list[list[str]] | None = None,
        piece_stage: int | None = None,
        wear_order: list[str] | None = None,
        wear_stage: str | None = None,
        auto_arrange: bool = False,
        auto_layers: bool = False,
        anchor_offsets: dict[str, list[Any]] | None = None,
        arrangement_points: dict[str, str] | None = None,
        fabric_presets: dict[str, str] | None = None,
        layers: dict[str, Any] | None = None,
        dry_run: bool = True,
        include_preview_on_dry_run: bool = True,
        include_dsl: bool = False,
        include_fold_mesh: bool = False,
        default_particle_distance_mm: float = 15.0,
        expected_revision: str | None = None,
        operation_id: str | None = None,
        instance_id: str | None = None,
    ) -> CallToolResult:
        try:
            info = generate(
                template,
                body=body,
                parameters=parameters,
                unit=unit,
                prefix=prefix,
                require_body=require_body,
                arrangement_points=arrangement_points,
            )
            all_roles = set(info["edge_ids"])
            _stage(info, wear_order, wear_stage, dry_run)
            select_stage(info, piece_groups, piece_stage)
            active = set(info["edge_ids"])
            if not dry_run and piece_groups is not None and piece_stage is None:
                raise ValueError("Choose a piece_stage for grouped writes.")
            if not dry_run and info.get("connections") and not connect:
                raise ValueError("Missing seam connector.")
            if include_fold_mesh:
                info["reference_meshes"] = {
                    name: folded_mesh(p, p["length_mm"]) for name, p in info["pleat_plans"].items()
                }

            def local(mapping, extra=()):
                if not mapping:
                    return mapping
                if mapping.keys() - all_roles - set(extra):
                    raise ValueError("Unknown piece roles in component settings.")
                return {k: v for k, v in mapping.items() if k in active or k in extra}

            scene = None
            if wear_stage or piece_stage is not None:
                layers = local(layers)
                anchor_offsets = local(anchor_offsets)
                if fabric_presets:
                    fabric_presets = local(fabric_presets, ("*",))
                    if not fabric_presets:
                        raise ValueError("Missing fabric for this stage.")
                if not dry_run:
                    instance_id = client.resolve_instance(instance_id).instance_id
                    scene = client.call("scene.get_summary", {}, instance_id=instance_id)
                    if scene["revision"] != expected_revision:
                        raise BridgeRPCError("STALE_TARGET", "Preview the stage again.")
                    by_name = defaultdict(list)
                    for piece in scene["patterns"]:
                        by_name[piece["name"]].append(piece)
                    if any(p["name"] in by_name for p in info["patterns"]):
                        raise ValueError(
                            "Stage pieces already exist. Inspect the scene before retrying."
                        )
                    for name, n in info.get("required_pieces", {}).items():
                        matches = by_name[name]
                        if len(matches) != 1 or matches[0]["line_count"] != n:
                            raise ValueError(f"Missing, ambiguous or changed support: {name}.")
                    for part in (
                        info["wear_order"][: info["wear_order"].index(wear_stage)]
                        if wear_stage
                        else []
                    ):
                        if any(
                            len(by_name[f"{info['prefix']}_{role}"]) != 1
                            for role in info["components"][part]
                        ):
                            raise ValueError(f"Fit {part} first.")
            if auto_arrange:
                if info["category"] == "home":
                    raise ValueError("Use object-relative placement for home textiles.")
                if scene is None:
                    instance_id = client.resolve_instance(instance_id).instance_id
                    scene = client.call("scene.get_summary", {}, instance_id=instance_id)
                rig = (
                    client.call("arrangement.list", {}, instance_id=instance_id)
                    if scene["avatar_count"] == 1
                    else {"revision": scene["revision"], "arrangement_points": []}
                )
                if scene["revision"] != rig["revision"] or (
                    not dry_run and expected_revision != scene["revision"]
                ):
                    raise BridgeRPCError("STALE_TARGET", "Refresh the placement preview.")
                plan = plan_arrangement(info, rig["arrangement_points"], scene["avatar_count"])
                if scene["avatar_count"] == 1 and not rig["arrangement_points"]:
                    plan["missing_anchors"] = (
                        "No native points. Disable auto_arrange for manual support and inspect before confirming placements. For a source OBJ use md_import_avatar_with_points in an empty project. For this avatar add bounding volumes and points in Avatar Editor."
                    )
                if (plan["unresolved"] or plan["require_explicit_roles"]) and not dry_run:
                    raise BridgeRPCError(
                        "GEOMETRY_INVALID",
                        "Incomplete or unconfirmed shared Avatar placement.",
                        code=-32005,
                        data={"arrangement_plan": plan},
                        suggestion="Use one Avatar, inspect md_list_arrangement_points and supply exact arrangement_points overrides, or disable auto_arrange and verify manual placement.",
                    )
                info["arrangement_plan"] = plan
                info["requested_arrangements"] = plan["assignments"]
                info["unassigned_roles"] = sorted(plan["unresolved"])
                for piece in info["patterns"]:
                    piece.pop("arrangement", None)
                    if name := plan["assignments"].get(piece["ref"]):
                        piece["arrangement"] = {"arrangement_name": name}
            if anchor_offsets:
                if not auto_arrange:
                    raise ValueError("anchor_offsets needs auto_arrange and live anchor data.")
                plan["requested_offsets_unverified"] = apply_anchor_offsets(
                    info["patterns"], rig["arrangement_points"], anchor_offsets
                )
            if auto_layers:
                layers = {role: 1 for group in info["outer_groups"] for role in group} | (
                    layers or {}
                )
            if layers:
                if layers.keys() - info["edge_ids"].keys() or any(
                    type(v) is not int or not 0 <= v < 2**31 for v in layers.values()
                ):
                    raise ValueError("Use known piece roles and nonnegative integer layers.")
                info["requested_layers"] = layers
                for p in info["patterns"]:
                    p["layer"] = layers.get(p["ref"], 0)
            fabrics = _bind_presets(info["patterns"], fabric_presets) if fabric_presets else []
        except BridgeRPCError as exc:
            return error_result(exc)
        except (ValueError, OverflowError) as exc:
            return error_result(
                BridgeRPCError(
                    "GEOMETRY_INVALID",
                    str(exc),
                    code=-32005,
                    suggestion="Check the units and field names in md_list_pattern_templates.",
                )
            )
        payload = {key: info.pop(key) for key in ("patterns", "seams")}
        if fabrics:
            payload["fabrics"] = fabrics
        payload.update(
            garment_name=info["prefix"], default_particle_distance_mm=default_particle_distance_mm
        )
        result = build_batch(
            **payload,
            dry_run=dry_run,
            include_preview_on_dry_run=include_preview_on_dry_run,
            expected_revision=expected_revision,
            operation_id=operation_id,
            instance_id=instance_id,
        )
        if result.is_error or not result.structured_content:
            return result
        if (
            auto_arrange
            and dry_run
            and result.structured_content.get("observed_revision") != scene["revision"]
        ):
            return error_result(BridgeRPCError("STALE_TARGET", "Scene changed during preview."))
        data = dict(result.structured_content, draft=info)
        if knowledge and dry_run:
            signals = ["role:" + key for key in info["edge_ids"]]
            if piece_stage or wear_stage or auto_layers or layers:
                signals.append("stage")
            if fabric_presets:
                signals.append("fabric_presets")
            signals.extend(key for key, value in info.get("arrangement_plan", {}).items() if value)
            data.update(knowledge.for_draft(wear_stage or template, parameters or {}, signals))
        if not dry_run and info.get("connections"):
            joined = connect(
                seams=info["connections"],
                expected_revision=data["revision"],
                instance_id=instance_id,
                create_checkpoint=False,
                operation_id=operation_id + "_join" if operation_id else None,
            )
            if joined.is_error or not joined.structured_content:
                joined.content.append(
                    json_text(
                        dict(
                            before_stage_checkpoint=data.get("checkpoint_id"),
                            suggestion="Stop. Check operation status and inspect before restoring the pre-stage checkpoint.",
                        )
                    )
                )
                return joined
            data["connection_result"] = joined.structured_content
            data["revision"] = joined.structured_content["revision"]
        if include_dsl:
            data["dsl"] = payload
        # Both plain text and structured clients receive identical measurements.
        return CallToolResult(
            content=[*[c for c in result.content if c.type == "image"], json_text(data)],
            structured_content=data,
        )
