"""Declarative garment pattern & seamline batch DSL compiler (`md_build_garment_batch`).

Supports zero-side-effect `dry_run=True` preflight compilation (with optional
`[DSL Design Preview]` 2D Blueprint rendering) and compiles validated, CCW-normalized,
edge-remapped payloads for the internal Marvelous Designer plugin.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .._plugin.md_bridge.inputs import MAX_VERTICES_PER_PATTERN, validate_binding
from ..vision.blueprint_renderer import BlueprintEdge, BlueprintPattern
from .geometry_validator import (
    GeometryValidationError,
    PatternVertex,
    ValidatedPatternGeometry,
    parse_raw_vertices,
    sample_spline,
    validate_and_normalize_pattern,
)
from .seam_solver import (
    ResolvedSeamSpec,
    SeamValidationError,
    resolve_seam_between_validated_patterns,
)

MAX_PATTERNS_PER_BATCH = 64
_INTERNAL_BOUNDS_TOLERANCE_MM = 0.5


class GarmentDSLCompileError(ValueError):
    """Raised when a declarative garment batch payload fails CAD or reference checks."""


@dataclass
class CompiledGarmentBatch:
    garment_name: str
    bridge_payload: dict[str, Any]
    preflight_report: dict[str, Any]
    blueprint_patterns: list[BlueprintPattern] = field(default_factory=list)


def validate_internal_shapes(
    shapes: Any, *, geometry: ValidatedPatternGeometry | None = None, pattern_name: str = ""
) -> None:
    if shapes is None:
        return
    if not isinstance(shapes, list):
        raise GarmentDSLCompileError("internal_shapes must be a list.")
    # The bridge receives absolute internal coordinates. Only the host contour
    # is shifted by offset_2d_mm. Reject disjoint boxes, not partial overhangs.
    if geometry is not None and shapes:
        xs = [v.x for v in geometry.normalized_vertices]
        ys = [v.y for v in geometry.normalized_vertices]
        margin = _INTERNAL_BOUNDS_TOLERANCE_MM
        left, right = min(xs) - margin, max(xs) + margin
        bottom, top = min(ys) - margin, max(ys) + margin
    for index, shape in enumerate(shapes):
        if not isinstance(shape, dict) or type(shape.get("closed", True)) is not bool:
            raise GarmentDSLCompileError(
                "Each internal shape needs points and an optional boolean closed flag."
            )
        pts = shape.get("points")
        if not isinstance(pts, list) or len(pts) > MAX_VERTICES_PER_PATTERN:
            raise GarmentDSLCompileError("Invalid internal shape points.")
        vertices = parse_raw_vertices(pts, minimum=3 if shape.get("closed", True) else 2)
        if geometry is not None and (
            all(v.x < left for v in vertices)
            or all(v.x > right for v in vertices)
            or all(v.y < bottom for v in vertices)
            or all(v.y > top for v in vertices)
        ):
            raise GarmentDSLCompileError(
                f"Pattern '{pattern_name}' internal_shapes[{index}] lies entirely outside "
                "its 2D bounds. Internal points use absolute 2D coordinates in mm. "
                "When changing offset_2d_mm, translate them by the same delta."
            )


def apply_straight_edge_splits(
    raw_points: list[Any],
    edge_splits: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Split straight boundary segments at requested `(0 < ratio < 1)` ratios.

    Provides clean partial-edge sewing support on MD 2025.1 (where `AddSeamlinePairGroup`
    always stitches whole `lineIndex` edges) by inserting collinear `VertexType=0` corners.
    """
    if not isinstance(raw_points, list) or len(raw_points) > MAX_VERTICES_PER_PATTERN:
        raise GarmentDSLCompileError("Invalid or oversized point list.")
    verts = parse_raw_vertices(raw_points)
    if not edge_splits:
        return [{"x": v.x, "y": v.y, "type": v.vertex_type} for v in verts]

    corner_indices = [i for i, v in enumerate(verts) if v.vertex_type == 0]
    num_segs = len(corner_indices)
    splits_by_seg: dict[int, list[float]] = {}
    for item in edge_splits:
        if not isinstance(item, dict) or type(item.get("edge")) is not int:
            raise GarmentDSLCompileError("Each split requires an integer edge.")
        seg_idx = item["edge"]
        if seg_idx in splits_by_seg:
            raise GarmentDSLCompileError("Duplicate split edge; supply all ratios together.")
        if not (0 <= seg_idx < num_segs):
            raise GarmentDSLCompileError(
                f"edge_splits edge={seg_idx} out of range (0..{num_segs - 1})."
            )
        ratios = item.get("ratios") or []
        clean_ratios: list[float] = []
        for r in ratios:
            fr = float(r)
            if not math.isfinite(fr) or not (0.02 <= fr <= 0.98):
                raise GarmentDSLCompileError(
                    f"Split ratio {r} on edge {seg_idx} must be finite and within [0.02, 0.98]."
                )
            clean_ratios.append(fr)
        splits_by_seg[seg_idx] = sorted(set(clean_ratios))

    out: list[dict[str, Any]] = []
    n_total = len(verts)
    for seg_idx, c_start in enumerate(corner_indices):
        c_end = corner_indices[(seg_idx + 1) % num_segs]
        v_start = verts[c_start]
        v_end = verts[c_end]
        out.append({"x": v_start.x, "y": v_start.y, "type": 0})

        # Collect intermediate points if curved
        inter: list[PatternVertex] = []
        cur = (c_start + 1) % n_total
        while cur != c_end:
            inter.append(verts[cur])
            cur = (cur + 1) % n_total

        if seg_idx in splits_by_seg:
            if inter:
                raise GarmentDSLCompileError(
                    f"edge_splits on curved segment {seg_idx} is unsupported; place explicit corner points (type=0) instead."
                )
            for r in splits_by_seg[seg_idx]:
                sx = v_start.x + r * (v_end.x - v_start.x)
                sy = v_start.y + r * (v_end.y - v_start.y)
                out.append({"x": round(sx, 4), "y": round(sy, 4), "type": 0})
        else:
            for iv in inter:
                out.append({"x": iv.x, "y": iv.y, "type": iv.vertex_type})

    if len(out) > MAX_VERTICES_PER_PATTERN:
        raise GarmentDSLCompileError("Split contour exceeds the vertex limit.")
    return out


def _resolve_builtin_fabric_path(builtin_name: str, read_only_roots: list[str]) -> str | None:
    target = builtin_name.strip()
    if Path(target).name != target or any(ch in target for ch in "*?[]"):
        raise GarmentDSLCompileError("builtin_name must be a literal asset filename.")
    if not target:
        return None
    if not target.lower().endswith(".zfab"):
        target_with_ext = f"{target}.zfab"
    else:
        target_with_ext = target

    for raw_root in read_only_roots:
        root = Path(raw_root).expanduser().resolve(strict=False)
        if not root.is_dir():
            continue
        for cand in (root / "Fabric" / target_with_ext, root / target_with_ext):
            if cand.is_file() and cand.resolve().is_relative_to(root):
                return str(cand.resolve())
        for found in root.rglob(target_with_ext):
            if found.is_file() and found.resolve().is_relative_to(root):
                return str(found.resolve())
    return None


def compile_garment_batch(
    payload: dict[str, Any],
    *,
    read_only_asset_roots: list[str] | None = None,
    existing_pattern_names: set[str] | None = None,
) -> CompiledGarmentBatch:
    """Validate and compile a `md_build_garment_batch` DSL dictionary."""
    garment_name = str(payload.get("garment_name") or "Garment_Batch").strip()
    normalize_winding = bool(payload.get("normalize_winding", True))
    default_pd = float(payload.get("default_particle_distance_mm", 15.0))
    if not math.isfinite(default_pd) or not (1.0 <= default_pd <= 200.0):
        raise GarmentDSLCompileError("default_particle_distance_mm must be within [1.0, 200.0] mm.")

    raw_patterns = payload.get("patterns")
    if not isinstance(raw_patterns, list) or not raw_patterns:
        raise GarmentDSLCompileError("patterns must be a non-empty list.")
    if len(raw_patterns) > MAX_PATTERNS_PER_BATCH:
        raise GarmentDSLCompileError(
            f"Batch pattern count ({len(raw_patterns)}) exceeds limit ({MAX_PATTERNS_PER_BATCH})."
        )

    raw_fabrics = payload.get("fabrics") or []
    raw_seams = payload.get("seams") or []
    asset_roots = read_only_asset_roots or []
    scene_names = set(existing_pattern_names or set())

    # 1. Compile fabric references
    compiled_fabrics: list[dict[str, Any]] = []
    fabric_refs: set[str] = set()
    for idx, f_item in enumerate(raw_fabrics):
        if not isinstance(f_item, dict):
            raise GarmentDSLCompileError(f"Fabric entry #{idx} must be an object.")
        ref = str(f_item.get("ref", "")).strip()
        if not ref:
            raise GarmentDSLCompileError(f"Fabric entry #{idx} requires a non-empty 'ref'.")
        if ref in fabric_refs:
            raise GarmentDSLCompileError(f"Duplicate fabric ref '{ref}'.")
        fabric_refs.add(ref)

        if f_item.get("fabric_index") is not None and (
            type(f_item["fabric_index"]) is not int or f_item["fabric_index"] < 0
        ):
            raise GarmentDSLCompileError("Expected a non-negative fabric_index.")
        if (
            sum(bool(f_item.get(key)) for key in ("source_path", "builtin_name", "existing_name"))
            + (f_item.get("fabric_index") is not None)
            != 1
        ):
            raise GarmentDSLCompileError(f"Fabric '{ref}' must specify exactly one source.")
        resolved_path: str | None = None
        if f_item.get("source_path"):
            resolved_path = str(Path(str(f_item["source_path"])).expanduser().resolve(strict=False))
        elif f_item.get("builtin_name"):
            resolved_path = _resolve_builtin_fabric_path(str(f_item["builtin_name"]), asset_roots)
            if resolved_path is None:
                raise GarmentDSLCompileError(
                    f"Built-in fabric '{f_item['builtin_name']}' not found in authorized read_only_asset_roots."
                )
        elif f_item.get("fabric_index") is None and not f_item.get("existing_name"):
            raise GarmentDSLCompileError(
                f"Fabric '{ref}' must specify one of: source_path, builtin_name, existing_name, or fabric_index."
            )

        compiled_fabrics.append(
            {
                "ref": ref,
                "resolved_path": resolved_path,
                "builtin_name": f_item.get("builtin_name"),
                "existing_name": f_item.get("existing_name"),
                "fabric_index": f_item.get("fabric_index"),
            }
        )

    # 2. Validate & normalize each pattern
    pattern_refs: dict[str, str] = {}  # ref -> unique pattern_name
    validated_by_key: dict[str, ValidatedPatternGeometry] = {}  # ref AND name -> geometry
    compiled_patterns: list[dict[str, Any]] = []
    winding_remaps: list[dict[str, Any]] = []
    used_names: set[str] = set()

    for idx, p_item in enumerate(raw_patterns):
        if not isinstance(p_item, dict):
            raise GarmentDSLCompileError(f"Pattern entry #{idx} must be an object.")
        ref = str(p_item.get("ref") or p_item.get("name") or "").strip()
        name = str(p_item.get("name") or ref).strip()
        if not ref or not name:
            raise GarmentDSLCompileError(f"Pattern entry #{idx} requires non-empty 'ref'/'name'.")
        if ref in pattern_refs:
            raise GarmentDSLCompileError(f"Duplicate pattern ref '{ref}'.")
        if name in used_names:
            raise GarmentDSLCompileError(f"Duplicate pattern name '{name}' in batch.")
        if ref in used_names or name in pattern_refs:
            raise GarmentDSLCompileError("Pattern name conflicts with another pattern reference.")
        for flag in ("freeze", "strengthen", "solidify"):
            if p_item.get(flag) is not None and type(p_item[flag]) is not bool:
                raise GarmentDSLCompileError(f"{flag} must be a boolean.")
        if name in scene_names:
            raise GarmentDSLCompileError(
                f"Pattern name '{name}' already exists in active Marvelous Designer scene."
            )

        if p_item.get("arrangement") is not None:
            try:
                validate_binding(p_item["arrangement"])
            except ValueError as exc:
                raise GarmentDSLCompileError(str(exc)) from exc
        if type(p_item.get("layer", 0)) is not int:
            raise GarmentDSLCompileError("layer must be an integer.")
        if p_item.get("mesh_type") is not None and str(p_item["mesh_type"]).strip().lower() not in (
            "quad",
            "triangle",
            "quadrilateral",
        ):
            raise GarmentDSLCompileError("Invalid mesh_type.")
        if p_item.get("fabric_index") is not None and (
            type(p_item["fabric_index"]) is not int
            or p_item["fabric_index"] < 0
            or p_item.get("fabric_ref") is not None
        ):
            raise GarmentDSLCompileError("Expected a non-negative fabric_index without fabric_ref.")
        raw_pts = p_item.get("points")
        if not isinstance(raw_pts, list) or len(raw_pts) > MAX_VERTICES_PER_PATTERN:
            raise GarmentDSLCompileError(
                f"Pattern '{name}' points must be a list of 3..{MAX_VERTICES_PER_PATTERN} vertices."
            )

        split_pts = apply_straight_edge_splits(raw_pts, p_item.get("edge_splits"))

        # Apply 2D world placement offset directly to vertices so 2D blueprints & auto_2d_antiparallel reflect true layout
        off = p_item.get("offset_2d_mm", p_item.get("offset_2d", [0.0, 0.0]))
        if not isinstance(off, (list, tuple)) or len(off) != 2:
            raise GarmentDSLCompileError(f"Pattern '{name}' offset_2d_mm must be [dx, dy].")
        ox, oy = float(off[0]), float(off[1])
        if not (math.isfinite(ox) and math.isfinite(oy)):
            raise GarmentDSLCompileError(f"Pattern '{name}' has non-finite offset_2d_mm.")

        shifted_pts = [
            {"x": round(pt["x"] + ox, 4), "y": round(pt["y"] + oy, 4), "type": pt["type"]}
            for pt in split_pts
        ]

        try:
            geom = validate_and_normalize_pattern(shifted_pts, normalize_winding=normalize_winding)
        except GeometryValidationError as exc:
            raise GarmentDSLCompileError(f"Pattern '{name}' ({ref}): {exc}") from exc
        validate_internal_shapes(p_item.get("internal_shapes"), geometry=geom, pattern_name=name)

        fab_ref = p_item.get("fabric_ref")
        if fab_ref is not None and str(fab_ref) not in fabric_refs:
            raise GarmentDSLCompileError(
                f"Pattern '{name}' references undefined fabric_ref '{fab_ref}'."
            )

        if geom.winding_reversed:
            winding_remaps.append(
                {
                    "pattern_ref": ref,
                    "pattern_name": name,
                    "original_winding": geom.original_winding,
                    "normalized_to": "CCW",
                    "old_to_new_edge_map": geom.old_to_new_segment_map,
                }
            )

        pattern_refs[ref] = name
        used_names.add(name)
        validated_by_key[ref] = geom
        validated_by_key[name] = geom

        pd_mm = float(p_item.get("particle_distance_mm", default_pd))
        if not math.isfinite(pd_mm) or not (1.0 <= pd_mm <= 200.0):
            raise GarmentDSLCompileError(
                f"Pattern '{name}' particle_distance_mm out of [1.0, 200.0]."
            )

        compiled_patterns.append(
            {
                "ref": ref,
                "name": name,
                "points": [v.as_tuple() for v in geom.normalized_vertices],
                "expected_segment_count": len(geom.segments),
                "area_mm2": geom.area_mm2,
                "particle_distance_mm": pd_mm,
                "layer": int(p_item.get("layer", 0)),
                "freeze": p_item.get("freeze"),
                "strengthen": p_item.get("strengthen"),
                "solidify": p_item.get("solidify"),
                "mesh_type": p_item.get("mesh_type"),
                "fabric_ref": str(fab_ref) if fab_ref is not None else None,
                "fabric_index": p_item.get("fabric_index"),
                "internal_shapes": p_item.get("internal_shapes") or [],
                "arrangement": p_item.get("arrangement"),
            }
        )

    # 3. Validate & remap seams
    resolved_seams: list[ResolvedSeamSpec] = []
    seam_pairs = set()
    seamed_edges: set[tuple[str, int]] = set()
    for s_idx, s_item in enumerate(raw_seams):
        if not isinstance(s_item, dict):
            raise GarmentDSLCompileError(f"Seam entry #{s_idx} must be an object.")
        if "internal_a" in s_item or "internal_b" in s_item:
            raise GarmentDSLCompileError(
                f"Seam #{s_idx}: inspect the created internal lines, then use md_add_seamlines "
                "with their host shape and segment indices."
            )
        ref_a = str(s_item.get("pattern_a", "")).strip()
        ref_b = str(s_item.get("pattern_b", "")).strip()
        if ref_a not in validated_by_key:
            raise GarmentDSLCompileError(f"Seam #{s_idx} references unknown pattern_a '{ref_a}'.")
        if ref_b not in validated_by_key:
            raise GarmentDSLCompileError(f"Seam #{s_idx} references unknown pattern_b '{ref_b}'.")
        name_a = pattern_refs.get(ref_a, ref_a)
        name_b = pattern_refs.get(ref_b, ref_b)

        if type(s_item.get("edge_a")) is not int or type(s_item.get("edge_b")) is not int:
            raise GarmentDSLCompileError(f"Seam #{s_idx} requires integer edge_a and edge_b.")

        if type(s_item.get("allow_gather_pleat", False)) is not bool:
            raise GarmentDSLCompileError("allow_gather_pleat must be boolean.")
        pairing = s_item.get("pairing") or s_item.get("winding")
        try:
            resolved = resolve_seam_between_validated_patterns(
                seam_index=s_idx,
                pattern_a_name=name_a,
                geom_a=validated_by_key[ref_a],
                raw_edge_a=int(s_item["edge_a"]),
                pattern_b_name=name_b,
                geom_b=validated_by_key[ref_b],
                raw_edge_b=int(s_item["edge_b"]),
                pairing=str(pairing) if pairing is not None else None,
                direction_a=s_item.get("direction_a"),
                direction_b=s_item.get("direction_b"),
                allow_gather_pleat=bool(s_item.get("allow_gather_pleat", False)),
            )
        except SeamValidationError as exc:
            raise GarmentDSLCompileError(str(exc)) from exc

        pair = frozenset(((name_a, resolved.edge_a), (name_b, resolved.edge_b)))
        if pair in seam_pairs:
            raise GarmentDSLCompileError("Duplicate seam pair.")
        seam_pairs.add(pair)
        resolved_seams.append(resolved)
        seamed_edges.add((resolved.pattern_a_name, resolved.edge_a))
        seamed_edges.add((resolved.pattern_b_name, resolved.edge_b))

    # 4. Build BlueprintPattern list for `[DSL Design Preview]` visual preflight
    bp_patterns: list[BlueprintPattern] = []
    for idx, p_comp in enumerate(compiled_patterns):
        nm = p_comp["name"]
        geom = validated_by_key[nm]
        bp_edges = [
            BlueprintEdge(
                index=seg.segment_index,
                start=seg.start,
                end=seg.end,
                midpoints=sample_spline(
                    [seg.start, *[(c[0], c[1]) for c in seg.control_points], seg.end], 8
                )[1:-1],
                arc_length_mm=seg.approx_arc_length_mm,
                has_seam=((nm, seg.segment_index) in seamed_edges),
            )
            for seg in geom.segments
        ]
        bp_patterns.append(
            BlueprintPattern(
                name=nm,
                index=idx,
                outline=[point for edge in bp_edges for point in [edge.start, *edge.midpoints]],
                edges=bp_edges,
                guides=[
                    [(v.x, v.y) for v in parse_raw_vertices(shape["points"], minimum=2)]
                    for shape in p_comp["internal_shapes"]
                    if not shape.get("closed", True)
                ],
                layer=p_comp["layer"],
                particle_distance_mm=p_comp["particle_distance_mm"],
                has_seam_groups=any(e.has_seam for e in bp_edges),
            )
        )

    bridge_payload = {
        "garment_name": garment_name,
        "create_checkpoint": bool(payload.get("create_checkpoint", True)),
        "auto_rollback_on_failure": bool(payload.get("auto_rollback_on_failure", True)),
        "fabrics": compiled_fabrics,
        "patterns": compiled_patterns,
        "seams": [s.to_bridge_dict() for s in resolved_seams],
    }

    preflight_report = {
        "garment_name": garment_name,
        "pattern_count": len(compiled_patterns),
        "fabric_count": len(compiled_fabrics),
        "seam_count": len(resolved_seams),
        "winding_remaps": winding_remaps,
        "patterns": [
            {
                "ref": p["ref"],
                "name": p["name"],
                "area_mm2": p["area_mm2"],
                "segment_count": p["expected_segment_count"],
                "particle_distance_mm": p["particle_distance_mm"],
                "layer": p["layer"],
                "segments": [
                    {
                        "edge_index": seg.segment_index,
                        "approx_arc_length_mm": seg.approx_arc_length_mm,
                        "is_curved": seg.is_curved,
                        "compass_side": seg.compass_side,
                    }
                    for seg in validated_by_key[p["name"]].segments
                ],
            }
            for p in compiled_patterns
        ],
        "seams": [s.to_report_dict() for s in resolved_seams],
    }

    return CompiledGarmentBatch(
        garment_name=garment_name,
        bridge_payload=bridge_payload,
        preflight_report=preflight_report,
        blueprint_patterns=bp_patterns,
    )
