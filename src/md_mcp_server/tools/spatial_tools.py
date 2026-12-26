"""Prepare a pre-positioned, UV-traceable sheet without a rig binding."""

import hashlib
import json
import shutil
import uuid
from typing import Literal

from ..cad.spatial import Wrap, draft_sheet, segmented_arc, trace_grid, vertices
from ..protocol import BridgeRPCError
from ..vision.crossings import crossings, thin_mesh
from ..vision.silhouette import drape_profile
from .common import ensure_operation_id, error_result, ok_result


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


def sample(client, config, instance, revision, source, reader=vertices):
    key = uuid.uuid4().hex
    folder = config.runtime_dir(instance) / ("surface_" + key)
    data = client.call(
        "surface.capture",
        dict(expected_revision=revision, source=source, capture_id=key),
        instance_id=instance,
        is_mutating=True,
        timeout_sec=max(90, config.default_timeout_sec),
    )
    try:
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
        if not folder.is_symlink():
            shutil.rmtree(folder, ignore_errors=True)


def register_spatial_tools(mcp, client, config, knowledge=None):
    @mcp.tool(
        name="md_plan_segmented_arc",
        description="Offline plan for a ring of 2..48 independently sewn panels. Supply panel and optional support as ONE explicit pleated_arc sector each (sweep_deg slightly below 360/count). Set pleats.seam_at_ridge to join along the outer fold. For a smooth panel or band use kind plain, count 1, relief_mm 0. Returns md_place_surface_sheet inputs and unverified seam candidates in assembly order.",
    )
    def plan_arc(panel: Wrap, count: int, support: Wrap | None = None, prefix: str = "Arc"):
        try:
            data = segmented_arc(panel, count, support, prefix)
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
        description="Check exported thin garment triangles against each other and optionally the visible avatar. Returns strict transverse triangle pair counts and example XYZ locations in mm. Bounded diagnostic only. Misses coplanar contact, thickness, shared vertices and motion. Also inspect views.",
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
                sample(client, config, instance, expected_revision, "avatar", thin_mesh)
                if include_avatar
                else None
            )
            report = dict(
                revision=expected_revision,
                garment_triangles=len(cloth),
                cloth_crossings=crossings(cloth),
                avatar_crossings=crossings(cloth, avatar) if avatar else None,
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
            "Preview and optionally add ONE pre-positioned continuous sheet without arrangement points. "
            "World millimetres, Y up, +Z front. Use form=open_loop for hanging ends, shoulder_wrap for an OPEN "
            "one-shoulder panel needing support, threaded_loop for experimental loose crossings (no tightening), "
            "arc for a partial cylinder (azimuth_deg 0 front, 180 back, cut_length_mm fits radius to length at sweep_deg), pleated_arc for a pre-shaped sheet with fall_mm and pleats {kind,count,relief_mm,top_scale,release_fraction,flare_mm}, or custom with stations [{center:[x,y,z],across:[dx,dy,dz],width_mm}]. "
            "Use explicit center_mm and radius_mm, or section_y_mm to sample a horizontal band (all visible parts), "
            "or estimate the neck on one upright avatar. Preview first, inspect bounds and pass preview_id plus "
            "expected_revision to add through OBJ garment UV tracing. Inspect actual edges, support and views before "
            "simulation. No implicit sewing, reset or simulation. Requires the updated bridge."
        ),
    )
    def place(
        spec: Wrap,
        name: str = "Sheet",
        source: Literal["avatar", "garment"] = "avatar",
        dry_run: bool = True,
        preview_id: str | None = None,
        expected_revision: str | None = None,
        operation_id: str | None = None,
        instance_id: str | None = None,
    ):
        try:
            if not name.strip() or name != name.strip() or not name.isprintable() or len(name) > 96:
                raise ValueError("Supply a short, unique pattern name.")
            inst = client.resolve_instance(instance_id).instance_id
            scene = client.call("scene.get_summary", {}, instance_id=inst)
            rev = scene["revision"]
            if (expected_revision is not None and expected_revision != rev) or (
                not dry_run and not expected_revision
            ):
                raise BridgeRPCError(
                    "STALE_TARGET", "Refresh the surface preview and supply expected_revision."
                )
            if any(p["name"] == name for p in scene["patterns"]):
                raise ValueError("Pattern already exists. Inspect the scene before retrying.")
            points = []
            if spec.form != "custom" and spec.center_mm is None:
                if source == "avatar" and scene["avatar_count"] != 1:
                    raise ValueError("Use a single avatar or explicit profile.")
                if source == "garment" and (
                    not scene["pattern_count"] or spec.section_y_mm is None
                ):
                    raise ValueError("Choose a section_y_mm on existing cloth.")
                points = sample(client, config, inst, rev, source)
            rows, report = draft_sheet(spec, points)
            rows = trace_grid(spec, rows, report)
            if any(not -50000 < value < 50000 for row in rows for pt in row for value in pt):
                raise ValueError("Grid outside supported coordinates.")
            # 3D-only drags may not change MD's revision. Match the actual generated coordinates as well.
            signature = hashlib.sha256(
                json.dumps(
                    [inst, rev, name, source, spec.form, rows],
                    allow_nan=False,
                    separators=(",", ":"),
                ).encode()
            ).hexdigest()
            warnings = [
                "Inspect the native remesh. A placement report cannot establish contact, clearance or support."
            ]
            if spec.form == "open_loop":
                warnings.append(
                    "Open ends can slide under unequal weight. Inspect both ends after settling."
                )
            if spec.form == "pleated_arc":
                warnings.append(
                    "Geometric preform only. Remeshing and simulation can soften creases. Inspect seam endpoints and local compression before release. No native fold angles set."
                )
            if spec.form == "threaded_loop":
                warnings.append(
                    "Experimental. A loose loop can slip or intersect. Not a tightened knot."
                )
            if spec.form == "shoulder_wrap":
                warnings.append(
                    "Open side. Verify two matching shoulder return edges in MD and provide support before release."
                )
            if spec.section_y_mm is not None:
                warnings.append(
                    "All sampled parts contribute, including arms, hair or loose cloth at that height."
                )
            data = dict(
                dry_run=dry_run,
                name=name,
                observed_revision=rev,
                preview_id=signature,
                geometry=report,
                warnings=warnings,
            )
            if dry_run:
                if knowledge:
                    data.update(knowledge.hints(signals=["form:" + spec.form]))
                return ok_result(data)
            if preview_id != signature:
                raise BridgeRPCError(
                    "STALE_TARGET", "Preview again. Sheet or support geometry changed."
                )
            op = ensure_operation_id(operation_id, "sheet")
            result = client.call(
                "garment.sheet",
                dict(rows=rows, name=name, expected_revision=rev, operation_id=op),
                instance_id=inst,
                is_mutating=True,
                timeout_sec=max(90, config.default_timeout_sec),
            )
            if spec.form == "pleated_arc":
                review = arc_edge_review(report, result.get("edge_lengths_mm") or [])
                data["edge_review"] = review
                if not review["matches_lengths"]:
                    warnings.append(
                        "Traced edges differ from the plan or are unavailable. Recheck actual "
                        "edge IDs, lengths, direction and gathering ratios before joining."
                    )
                    if knowledge:
                        data.update(knowledge.hints(signals=["form:pleated_arc", "seam"]))
            if spec.form == "shoulder_wrap":
                target = report["shoulder_return_mm"]
                candidates = [
                    i
                    for i, value in enumerate(result.get("edge_lengths_mm", []))
                    if abs(value - target) <= max(2, 0.15 * target)
                ]
                data["inspect_shoulder_edges"] = candidates
                warnings.append(
                    "Indices are length candidates only. Verify location, direction and numbering before attaching."
                )
            return ok_result(dict(data, operation_id=op, **result))
        except BridgeRPCError as exc:
            return error_result(exc)
        except (ValueError, OverflowError, OSError) as exc:
            return error_result(BridgeRPCError("GEOMETRY_INVALID", str(exc)))
