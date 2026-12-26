"""Prepare a pre-positioned, UV-traceable sheet without a rig binding."""

import hashlib
import json
import shutil
import time
import uuid
from contextlib import contextmanager, nullcontext
from functools import partial
from typing import Literal

import anyio

from .._plugin.md_bridge.sheet_geometry import MAX_BATCH_BYTES, MAX_OBJ_BYTES, sheet_obj
from ..cad.spatial import ArcSector, Wrap, draft_sheet, segmented_arc, trace_grid, vertices
from ..cad.tension import grip_edge_review
from ..protocol import BridgeRPCError
from ..vision.crossings import avatar_reader, crossings, thin_mesh
from ..vision.silhouette import drape_profile
from .common import OFFLINE, ensure_operation_id, error_result, ok_result


def arc_edge_review(report, lengths):
    """Compare the traced contour with the candidate UV order, never authorize sewing."""
    side = report["side_length_mm"]
    edges = report.get("trace_edges", dict(start=0, bottom=1, end=2, top=3))
    expected = [side] * 4
    expected[edges["top"]] = report["top_cut_mm"]
    expected[edges["bottom"]] = report["bottom_cut_mm"]
    result = dict(expected_mm=expected, verify_endpoints=True, matches_lengths=False)
    if len(lengths) != 4 or not all(isinstance(x, (int, float)) and x > 0 for x in lengths):
        return result
    pairs = list(zip(lengths, expected, strict=True))
    result.update(
        actual_over_planned=[a / b for a, b in pairs],
        matches_lengths=all(abs(a - b) <= max(0.5, 0.02 * min(a, b)) for a, b in pairs),
    )
    return result


def _cleanup(folder):
    if not folder.is_symlink() and folder.resolve() == folder:
        shutil.rmtree(folder, ignore_errors=True)


def sample(client, config, instance, revision, source, reader=vertices):
    key, retry_key = uuid.uuid4().hex, uuid.uuid4().hex
    root = config.runtime_dir(instance)
    candidates = {root / ("surface_" + k) for k in (key, retry_key)}
    if any(p.exists() for p in candidates):
        raise ValueError("Capture destination must be new.")
    try:
        data = client.call(
            "surface.capture",
            dict(
                expected_revision=revision,
                source=source,
                capture_id=key,
                retry_capture_id=retry_key,
            ),
            instance_id=instance,
            is_mutating=False,
            timeout_sec=max(90, config.default_timeout_sec),
        )
        returned = data.get("capture_id", key)
        if returned not in (key, retry_key):
            raise ValueError("Invalid capture ID.")
        folder = root / ("surface_" + returned)
        path = folder / "surface.obj"
        if data["revision"] != revision:
            raise BridgeRPCError("STALE_TARGET", "Surface changed while sampling.")
        if (
            folder.is_symlink()
            or path.is_symlink()
            or path.resolve().parent != folder
            or path.stat().st_size != data["size"]
        ):
            raise ValueError("Invalid private surface capture.")
        return reader(path)
    finally:
        for folder in candidates:
            _cleanup(folder)


@contextmanager
def _transfer(root):
    key = uuid.uuid4().hex
    folder = root / ("sheets_" + key)
    folder.mkdir(mode=0o700, exist_ok=False)
    try:
        yield folder
    finally:
        # The bridge owns a verified private copy before it starts any host import.
        _cleanup(folder)


def _wait_sheets(client, inst, op, status):
    deadline = time.monotonic() + 300
    while status.get("status") in ("running", "queued") and time.monotonic() < deadline:
        time.sleep(0.06)
        try:
            status = client.call("operation.status", dict(operation_id=op), instance_id=inst)
        except BridgeRPCError as exc:
            raise BridgeRPCError(
                "OUTCOME_UNKNOWN",
                "Sheet import status unavailable.",
                operation_id=op,
                instance_id=inst,
                suggestion="Query md_get_operation_status before retrying.",
            ) from exc
    if status.get("status") == "succeeded":
        return status["result"]
    if status.get("status") in ("failed", "cancelled"):
        err = status.get("error") or {}
        raise BridgeRPCError(
            err.get("error_type", "IMPORT_ABORTED"),
            err.get("message", "Sheet import cancelled."),
            code=err.get("code", -32000),
            operation_id=op,
            instance_id=inst,
            data=status.get("result") or err.get("details") or {},
        )
    raise BridgeRPCError(
        "OUTCOME_UNKNOWN",
        "Sheet import has not completed.",
        operation_id=op,
        instance_id=inst,
        suggestion="Query md_get_operation_status before retrying.",
    )


def _review_sheet(report, result, warnings):
    lengths = result.get("edge_lengths_mm") or []
    if "grip_contact_mm" in report:
        result["edge_review"] = grip_edge_review(report, lengths)
    elif "trace_edges" in report:
        result["edge_review"] = arc_edge_review(report, lengths)
    elif "shoulder_return_mm" in report:
        target = report["shoulder_return_mm"]
        result["inspect_shoulder_edges"] = [
            i for i, value in enumerate(lengths) if abs(value - target) <= max(2, 0.15 * target)
        ]
        warnings.append(
            "Shoulder edges are length candidates. Verify actual endpoints and direction."
        )
    if not result.get("edge_review", {}).get("matches_lengths", True):
        msg = "Unexpected traced edges. Stop before sewing. Verify topology, direction and attachment lengths."
        if msg not in warnings:
            warnings.append(msg)


def _placement_specs(spec, name, segment_count, segment_role):
    if segment_count is None:
        if segment_role != "Face":
            raise ValueError("segment_role needs segment_count.")
        return [(name, spec)]
    plan = segmented_arc(spec, segment_count, prefix=name)
    return [
        (f"{name}_{segment_role}_{i}", Wrap.model_validate(item["spec"]))
        for i, item in enumerate(plan["placements"], 1)
    ]


def _place(
    client,
    config,
    knowledge,
    spec,
    name,
    source,
    dry_run,
    preview_id,
    expected_revision,
    operation_id,
    instance_id,
    segment_count,
    segment_role,
):
    if not name.strip() or name != name.strip() or not name.isprintable() or len(name) > 96:
        raise ValueError("Supply a short, unique pattern name.")
    # Distinct cloth regions can be intentional supports. Only remove them on request.
    if (
        source == "garment"
        and spec.section_y_mm is not None
        and "section_mode" not in spec.model_fields_set
    ):
        spec = spec.model_copy(update={"section_mode": "all"})
    specs = _placement_specs(spec, name, segment_count, segment_role)
    inst = client.resolve_instance(instance_id).instance_id
    scene = client.call("scene.get_summary", {}, instance_id=inst)
    rev = scene["revision"]
    if (expected_revision is not None and expected_revision != rev) or (
        not dry_run and not expected_revision
    ):
        raise BridgeRPCError(
            "STALE_TARGET", "Refresh the surface preview and supply expected_revision."
        )
    exists = {p["name"] for p in scene["patterns"]}
    if any(n in exists for n, _ in specs):
        raise ValueError("Pattern already exists. Inspect the scene before retrying.")
    staged = scene.get("sheet_transport") == "obj_manifest_v1"
    if segment_count and not staged:
        raise BridgeRPCError(
            "UNSUPPORTED_CAPABILITY", "Reload the bridge before placing a segmented group."
        )
    points = []
    if spec.form != "custom" and spec.center_mm is None:
        if source == "avatar" and scene["avatar_count"] != 1:
            raise ValueError("Use a single avatar or explicit profile.")
        if source == "garment" and (not scene["pattern_count"] or spec.section_y_mm is None):
            raise ValueError("Choose a section_y_mm on existing cloth.")
        points = sample(client, config, inst, rev, source)
    warnings = [
        "Inspect the native remesh. A placement report cannot establish contact, clearance or support."
    ]
    if spec.form == "open_loop":
        warnings.append(
            "Open ends can slide under unequal weight. Inspect both ends after settling."
        )
    if spec.form == "pleated_arc":
        warnings.append(
            "Geometric preform only. Inspect seam endpoints and local compression before release. No native fold angles set."
        )
    if spec.form == "threaded_loop":
        warnings.append(
            "Experimental loose crossing. Check slipping and intersection before tightening."
        )
    if spec.form == "shoulder_wrap":
        warnings.append(
            "Open side. Verify two matching shoulder return edges in MD and provide support before release."
        )
    if spec.section_y_mm is not None:
        warnings.append(
            "Check section contributors and excluded points. Use section_mode=all to keep separated regions."
        )
    entries = []
    sheets = []
    total = 0
    op = ensure_operation_id(operation_id, "sheet")
    with _transfer(config.runtime_dir(inst)) if staged and not dry_run else nullcontext() as folder:
        for i, (piece, shape) in enumerate(specs):
            rows, report = draft_sheet(shape, points)
            rows = trace_grid(shape, rows, report)
            blob = sheet_obj({"rows": rows}).encode("ascii")
            total += len(blob)
            if len(blob) > MAX_OBJ_BYTES or total > MAX_BATCH_BYTES:
                raise ValueError("OBJ budget exceeded. Increase spacing or reduce the panel count.")
            entries.append(
                dict(name=piece, size=len(blob), sha256=hashlib.sha256(blob).hexdigest())
            )
            sheets.append(dict(name=piece, geometry=report))
            if folder:
                with (folder / f"{i}.obj").open("xb") as stream:
                    stream.write(blob)
        # World-space drags can be invisible to the composite revision. Bind
        # every preview to the computed OBJ bytes, placement inputs and names.
        signature = hashlib.sha256(
            json.dumps(
                [inst, rev, source, spec.model_dump(), entries],
                sort_keys=True,
                allow_nan=False,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        data = dict(dry_run=dry_run, observed_revision=rev, preview_id=signature, warnings=warnings)
        if segment_count:
            data.update(sheets=sheets, segment_role=segment_role, segment_count=segment_count)
        else:
            data.update(sheets[0])
        signals = ["form:" + spec.form]
        if spec.grip:
            signals.append("grips")
        if dry_run:
            if knowledge:
                data.update(knowledge.hints(signals=signals))
            return ok_result(data)
        if preview_id != signature:
            raise BridgeRPCError(
                "STALE_TARGET", "Preview again. Sheet or support geometry changed."
            )
        request = dict(expected_revision=rev, operation_id=op)
        if staged:
            request.update(transfer_id=folder.name.removeprefix("sheets_"), sheets=entries)
        else:
            request.update(rows=rows, name=name)
        result = client.call(
            "garment.sheet_batch" if staged else "garment.sheet",
            request,
            instance_id=inst,
            is_mutating=True,
            timeout_sec=max(90, config.default_timeout_sec),
        )
    if staged:
        result = dict(_wait_sheets(client, inst, op, result))
        imported = [dict(item) for item in result.pop("sheets")]
    else:
        result = dict(result)
        imported = [result]
    for sheet, item in zip(sheets, imported, strict=True):
        _review_sheet(sheet["geometry"], item, warnings)
        if segment_count:
            sheet.update(item)
        if not item.get("edge_review", {}).get("matches_lengths", True):
            signals.append("seam")
    if staged and not segment_count:
        result.update(imported[0])
    if knowledge and (spec.grip or "seam" in signals):
        data.update(knowledge.hints(signals=signals))
    return ok_result(dict(data, operation_id=op, **result))


def register_spatial_tools(mcp, client, config, knowledge=None):
    @mcp.tool(
        name="md_plan_segmented_arc",
        annotations=OFFLINE,
        description="Offline plan for a ring of 2..48 independently sewn panels. Supply panel and optional support as ONE explicit pleated_arc sector each (sweep_deg slightly below 360/count). Set pleats.seam_at_ridge to join along the outer fold. For a smooth panel or band use kind plain, count 1, relief_mm 0. Returns md_place_surface_sheet inputs and unverified seam candidates in assembly order.",
    )
    def plan_arc(
        panel: ArcSector, count: int, support: ArcSector | None = None, prefix: str = "Arc"
    ):
        try:
            data = segmented_arc(panel, count, support, prefix)
            for stage, role, shape in zip(
                data["stages"],
                (["Support", "Face"] if support else ["Face"]),
                ([support, panel] if support else [panel]),
                strict=True,
            ):
                stage["place_preview"] = dict(
                    tool="md_place_surface_sheet",
                    arguments=dict(
                        name=prefix,
                        segment_count=count,
                        segment_role=role,
                        spec=shape.model_dump(exclude_unset=True),
                        dry_run=True,
                    ),
                )
            data["review"][0] = (
                "Follow each stage's place_preview once, then commit with its preview_id and revision. Check actual edge IDs before sewing."
            )
            if knowledge:
                data.update(knowledge.hints(signals=["form:pleated_arc"]))
            return ok_result(data)
        except ValueError as exc:
            return error_result(BridgeRPCError("GEOMETRY_INVALID", str(exc)))

    @mcp.tool(
        name="md_measure_drape",
        description="Measure the combined visible cloth silhouette in world mm. Supply center_xz_mm and section_y_mm for an upright ring or flared panel. Returns upper and lower envelope heights across 36 sectors (+Z front), section widths/depths and sampling coverage. Isolate the target first. Sleeves, multiple layers, slits and intentionally asymmetric designs affect extrema. Compare stages against the intended shape, not an automatic fit grade.",
    )
    def measure(
        expected_revision: str,
        center_xz_mm: tuple[float, float],
        section_y_mm: list[float],
        band_mm: float = 16,
        instance_id: str | None = None,
    ):
        try:
            inst = client.resolve_instance(instance_id).instance_id
            points = sample(client, config, inst, expected_revision, "garment")
            result = drape_profile(points, center_xz_mm, section_y_mm, band_mm)
            if (
                client.call("scene.get_summary", {}, instance_id=inst)["revision"]
                != expected_revision
            ):
                raise BridgeRPCError("STALE_TARGET", "Scene changed during measurement.")
            return ok_result(
                dict(
                    revision=expected_revision, band_mm=band_mm, center_xz_mm=center_xz_mm, **result
                )
            )
        except BridgeRPCError as exc:
            return error_result(exc)
        except (ValueError, OverflowError, OSError) as exc:
            return error_result(BridgeRPCError("GEOMETRY_INVALID", str(exc)))

    @mcp.tool(
        name="md_check_surface_crossings",
        description=(
            "Check exported thin garment triangles against each other and optionally the visible "
            "avatar. Returns strict transverse triangle pair counts and example XYZ locations in mm. "
            "Cloth components connect faces sharing OBJ vertex indices and are labeled by their "
            "minimum one-based vertex number in this export. Up to eight component pairs include "
            "bounds_mm for sampled crossing points as X, Y, Z min/max ranges. These diagnostics "
            "cannot identify pattern names, separate defects or penetration depth. Misses coplanar "
            "contact, thickness, shared vertices and motion. Also inspect views."
        ),
    )
    def check(expected_revision: str, include_avatar: bool = True, instance_id: str | None = None):
        try:
            instance = client.resolve_instance(instance_id).instance_id

            def current():
                scene = client.call("scene.get_summary", {}, instance_id=instance)
                if scene["revision"] != expected_revision:
                    raise BridgeRPCError("STALE_TARGET", "Scene changed during mesh checks.")
                return scene

            before = current()
            if not before["pattern_count"] or (include_avatar and not before["avatar_count"]):
                raise ValueError("Requested surfaces are not present.")
            cloth = sample(client, config, instance, expected_revision, "garment", thin_mesh)
            avatar = (
                sample(client, config, instance, expected_revision, "avatar", avatar_reader(cloth))
                if include_avatar
                else None
            )
            report = dict(
                revision=expected_revision,
                garment_triangles=len(cloth),
                cloth_crossings=crossings(cloth, components=True),
                avatar_crossings=crossings(cloth, avatar) if avatar is not None else None,
                visual_review_required=True,
            )
            current()
            if knowledge:
                signals = [
                    key
                    for key in ("cloth_crossings", "avatar_crossings")
                    if report[key] and report[key]["triangle_pairs"]
                ]
                report.update(knowledge.hints(signals=signals))
            return ok_result(report)
        except BridgeRPCError as exc:
            return error_result(exc)
        except (ValueError, OverflowError, OSError) as exc:
            return error_result(BridgeRPCError("GEOMETRY_INVALID", str(exc)))

    @mcp.tool(
        name="md_place_surface_sheet",
        description=(
            "Preview and optionally add one sheet, or one ring stage with segment_count=2..48 and segment_role=Support or Face, using name as prefix. One checkpoint per submission. "
            "World millimetres, Y up, +Z front. Use form=open_loop for hanging ends, shoulder_wrap for an OPEN "
            "one-shoulder panel needing support, threaded_loop for experimental loose crossings (no tightening), "
            "arc for a partial cylinder (azimuth_deg 0 front, 180 back, cut_length_mm fits radius to length at sweep_deg), pleated_arc for a pre-shaped sheet with fall_mm and pleats {kind,count,relief_mm,top_scale,release_fraction,flare_mm}, or custom with stations [{center:[x,y,z],across:[dx,dy,dz],width_mm}]. "
            "Use explicit center_mm and radius_mm, or section_y_mm to sample a horizontal band (auto filters separated side regions on upright bodies, all keeps them and is the default on garment), "
            "or estimate the neck on one upright avatar. Preview first, inspect bounds and pass preview_id plus "
            "expected_revision to add through OBJ garment UV tracing. Inspect actual edges, support and views before "
            "simulation. No implicit sewing, reset or simulation. Requires the updated bridge."
        ),
    )
    async def place(
        spec: Wrap,
        name: str = "Sheet",
        source: Literal["avatar", "garment"] = "avatar",
        dry_run: bool = True,
        preview_id: str | None = None,
        expected_revision: str | None = None,
        operation_id: str | None = None,
        instance_id: str | None = None,
        segment_count: int | None = None,
        segment_role: Literal["Support", "Face"] = "Face",
    ):
        try:
            return await anyio.to_thread.run_sync(
                partial(
                    _place,
                    client,
                    config,
                    knowledge,
                    spec,
                    name,
                    source,
                    dry_run,
                    preview_id,
                    expected_revision,
                    operation_id,
                    instance_id,
                    segment_count,
                    segment_role,
                )
            )
        except BridgeRPCError as exc:
            return error_result(exc)
        except (ValueError, OverflowError, OSError) as exc:
            return error_result(BridgeRPCError("GEOMETRY_INVALID", str(exc)))
