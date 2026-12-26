"""2D garment CAD geometry validation, winding normalization, and edge remapping.

1. Rejects NaN/Inf coordinates, < 3 corner points, < 0.5mm degenerate adjacent points,
   zero-area polygons (< 1.0 mm^2), and self-intersecting 2D polylines.
2. Groups intermediate spline control points (`VertexType` 2 or 3) into single
   logical boundary segments anchored by straight corner points (`VertexType` 0),
   so curve control points are never miscounted as independent host `lineIndex` edges.
3. Normalizes clockwise (CW) contours to counter-clockwise (CCW) while keeping
   corner 0 anchored and deterministically remapping every boundary segment:
       k_new = (M - 1) - k_old,   direction_inverted = True
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

MIN_POINT_SPACING_MM = 0.5
MIN_POLYGON_AREA_MM2 = 1.0
VALID_VERTEX_TYPES = frozenset({0, 2, 3})


class GeometryValidationError(ValueError):
    """Raised when a 2D pattern contour violates CAD geometry invariants."""


@dataclass(frozen=True)
class PatternVertex:
    x: float
    y: float
    vertex_type: int = 0  # 0 = corner, 2 / 3 = spline curve control points

    def as_tuple(self) -> tuple[float, float, int]:
        return (self.x, self.y, self.vertex_type)


@dataclass
class LogicalBoundarySegment:
    segment_index: int
    start: tuple[float, float]
    end: tuple[float, float]
    control_points: list[tuple[float, float, int]] = field(default_factory=list)
    is_curved: bool = False
    approx_arc_length_mm: float = 0.0
    compass_side: str = "unknown"


@dataclass
class ValidatedPatternGeometry:
    original_winding: str  # "CCW" | "CW"
    winding_reversed: bool
    signed_area_mm2: float
    area_mm2: float
    normalized_vertices: list[PatternVertex]
    segments: list[LogicalBoundarySegment]
    old_to_new_segment_map: dict[int, int]

    def remap_edge_reference(
        self, old_edge_index: int, old_forward: bool = True
    ) -> tuple[int, bool]:
        if old_edge_index not in self.old_to_new_segment_map:
            raise GeometryValidationError(
                f"Edge index {old_edge_index} is out of range (valid logical segments: 0..{len(self.segments) - 1})."
            )
        new_idx = self.old_to_new_segment_map[old_edge_index]
        new_forward = (not old_forward) if self.winding_reversed else old_forward
        return new_idx, new_forward


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _signed_polygon_area(pts: list[tuple[float, float]]) -> float:
    area2 = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area2 += x1 * y2 - x2 * y1
    return 0.5 * area2


def _segments_properly_intersect(
    p1: tuple[float, float],
    p2: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
    eps: float = 1e-6,
) -> bool:
    def orient(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def on_seg(a: tuple[float, float], b: tuple[float, float], p: tuple[float, float]) -> bool:
        return (
            min(a[0], b[0]) - eps <= p[0] <= max(a[0], b[0]) + eps
            and min(a[1], b[1]) - eps <= p[1] <= max(a[1], b[1]) + eps
        )

    o1 = orient(p1, p2, q1)
    o2 = orient(p1, p2, q2)
    o3 = orient(q1, q2, p1)
    o4 = orient(q1, q2, p2)

    if ((o1 > eps and o2 < -eps) or (o1 < -eps and o2 > eps)) and (
        (o3 > eps and o4 < -eps) or (o3 < -eps and o4 > eps)
    ):
        return True

    if abs(o1) <= eps and on_seg(p1, p2, q1):
        return True
    if abs(o2) <= eps and on_seg(p1, p2, q2):
        return True
    if abs(o3) <= eps and on_seg(q1, q2, p1):
        return True
    if abs(o4) <= eps and on_seg(q1, q2, p2):
        return True
    return False


def sample_spline(
    chain: list[tuple[float, float]], samples_per_span: int = 16
) -> list[tuple[float, float]]:
    """Sample the same interpolating spline for preview and seam estimation."""
    if len(chain) <= 2:
        return chain
    samples = [chain[0]]
    pts = [chain[0], *chain, chain[-1]]
    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]
        for step in range(1, samples_per_span + 1):
            t = step / samples_per_span
            t2 = t * t
            t3 = t2 * t
            x = 0.5 * (
                (2.0 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                (2.0 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3
            )
            samples.append((x, y))
    return samples


def estimate_arc_length(chain: list[tuple[float, float]], samples_per_span: int = 16) -> float:
    pts = sample_spline(chain, samples_per_span)
    return sum(_dist(a, b) for a, b in zip(pts, pts[1:], strict=False))


def _classify_compass_side(
    mid: tuple[float, float],
    dx: float,
    dy: float,
    bbox: tuple[float, float, float, float],
) -> str:
    min_x, min_y, max_x, max_y = bbox
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    w = max(1.0, max_x - min_x)
    h = max(1.0, max_y - min_y)
    nx = (mid[0] - cx) / (0.5 * w)
    ny = (mid[1] - cy) / (0.5 * h)

    if abs(dx) >= abs(dy) * 1.5:
        return "top" if ny >= 0 else "bottom"
    if abs(dy) >= abs(dx) * 1.5:
        return "right" if nx >= 0 else "left"
    horiz = "right" if nx >= 0 else "left"
    vert = "top" if ny >= 0 else "bottom"
    return f"{vert}_{horiz}"


def parse_raw_vertices(raw_points: list[Any], *, minimum: int = 3) -> list[PatternVertex]:
    if not isinstance(raw_points, list) or len(raw_points) < minimum:
        raise GeometryValidationError(f"Expected at least {minimum} vertices.")

    parsed: list[PatternVertex] = []
    for idx, item in enumerate(raw_points):
        if isinstance(item, dict):
            x_raw = item.get("x")
            y_raw = item.get("y")
            t_raw = item.get("type", 0)
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            x_raw = item[0]
            y_raw = item[1]
            t_raw = item[2] if len(item) >= 3 else 0
        else:
            raise GeometryValidationError(f"Invalid vertex format at index {idx}: {item!r}")

        if x_raw is None or y_raw is None:
            raise GeometryValidationError(f"Missing x/y coordinate at vertex {idx}.")
        if isinstance(x_raw, bool) or isinstance(y_raw, bool):
            raise GeometryValidationError(f"Invalid boolean coordinate at vertex {idx}.")
        try:
            x = float(x_raw)
            y = float(y_raw)
        except (ValueError, TypeError, OverflowError) as exc:
            raise GeometryValidationError(f"Invalid coordinate at vertex {idx}.") from exc
        if isinstance(t_raw, bool) or not isinstance(t_raw, int):
            raise GeometryValidationError(f"Invalid VertexType at vertex {idx}.")
        vtype = t_raw
        if not (math.isfinite(x) and math.isfinite(y)):
            raise GeometryValidationError(
                f"Non-finite (NaN/Inf) coordinate at vertex {idx}: ({x}, {y})."
            )
        if vtype not in VALID_VERTEX_TYPES:
            raise GeometryValidationError(
                f"Invalid VertexType {vtype} at vertex {idx}; expected one of {sorted(VALID_VERTEX_TYPES)}."
            )
        parsed.append(PatternVertex(x=x, y=y, vertex_type=vtype))

    # Deduplicate redundant closing point if identical to first point
    if len(parsed) >= 4 and _dist((parsed[0].x, parsed[0].y), (parsed[-1].x, parsed[-1].y)) < 1e-4:
        if parsed[0].vertex_type == parsed[-1].vertex_type:
            parsed = parsed[:-1]

    return parsed


def validate_and_normalize_pattern(
    raw_points: list[Any],
    *,
    normalize_winding: bool = True,
) -> ValidatedPatternGeometry:
    """Validate a 2D pattern polygon/spline and optionally normalize CW -> CCW."""
    verts = parse_raw_vertices(raw_points)
    if verts[0].vertex_type != 0:
        raise GeometryValidationError(
            "First vertex (index 0) must be a corner point (VertexType=0)."
        )

    corner_indices = [i for i, v in enumerate(verts) if v.vertex_type == 0]
    if len(corner_indices) < 3:
        raise GeometryValidationError(
            f"Pattern requires at least 3 corner points (VertexType=0); got {len(corner_indices)}."
        )

    n = len(verts)
    xy = [(v.x, v.y) for v in verts]
    for i in range(n):
        d = _dist(xy[i], xy[(i + 1) % n])
        if d < MIN_POINT_SPACING_MM:
            raise GeometryValidationError(
                f"Degenerate adjacent vertices {i} -> {(i + 1) % n} (distance {d:.4f} mm < {MIN_POINT_SPACING_MM} mm)."
            )

    # Non-adjacent polyline segment self-intersection check
    for i in range(n):
        a1, a2 = xy[i], xy[(i + 1) % n]
        for j in range(i + 1, n):
            if j == i or j == (i + 1) % n or (i == 0 and j == n - 1):
                continue
            b1, b2 = xy[j], xy[(j + 1) % n]
            if _segments_properly_intersect(a1, a2, b1, b2):
                raise GeometryValidationError(
                    f"Self-intersecting contour detected between polyline spans {i}->{(i + 1) % n} and {j}->{(j + 1) % n}."
                )

    signed_area = _signed_polygon_area(xy)
    abs_area = abs(signed_area)
    if not math.isfinite(abs_area) or abs_area < MIN_POLYGON_AREA_MM2:
        raise GeometryValidationError(
            f"Degenerate near-zero polygon area ({abs_area:.4f} mm^2 < {MIN_POLYGON_AREA_MM2} mm^2)."
        )

    orig_winding = "CCW" if signed_area > 0 else "CW"
    num_segments = len(corner_indices)

    if orig_winding == "CW" and not normalize_winding:
        raise GeometryValidationError(
            "Clockwise (CW) contour rejected because normalize_winding=False. "
            "Enable normalize_winding=True to convert to CCW and auto-remap edge indices."
        )

    winding_reversed = False
    old_to_new: dict[int, int] = {k: k for k in range(num_segments)}
    norm_verts = list(verts)

    if orig_winding == "CW" and normalize_winding:
        # Keep vertex 0 anchored as corner 0, reverse remaining vertices [V0, V_{n-1}, ..., V_1]
        norm_verts = [verts[0], *reversed(verts[1:])]
        winding_reversed = True
        old_to_new = {k: (num_segments - 1) - k for k in range(num_segments)}
        signed_area = abs_area

    # Build logical boundary segments on the final vertex list
    norm_corners = [i for i, v in enumerate(norm_verts) if v.vertex_type == 0]
    m_total = len(norm_verts)
    xs = [v.x for v in norm_verts]
    ys = [v.y for v in norm_verts]
    bbox = (min(xs), min(ys), max(xs), max(ys))

    segments: list[LogicalBoundarySegment] = []
    for seg_idx, c_start in enumerate(norm_corners):
        c_end = norm_corners[(seg_idx + 1) % len(norm_corners)]
        ctrls: list[tuple[float, float, int]] = []
        cursor = (c_start + 1) % m_total
        while cursor != c_end:
            cv = norm_verts[cursor]
            ctrls.append((cv.x, cv.y, cv.vertex_type))
            cursor = (cursor + 1) % m_total

        p_start = (norm_verts[c_start].x, norm_verts[c_start].y)
        p_end = (norm_verts[c_end].x, norm_verts[c_end].y)
        chain = [p_start, *((c[0], c[1]) for c in ctrls), p_end]
        arc_len = estimate_arc_length(chain)
        mid_pt = (
            chain[len(chain) // 2]
            if len(chain) > 2
            else (0.5 * (p_start[0] + p_end[0]), 0.5 * (p_start[1] + p_end[1]))
        )
        side = _classify_compass_side(mid_pt, p_end[0] - p_start[0], p_end[1] - p_start[1], bbox)

        segments.append(
            LogicalBoundarySegment(
                segment_index=seg_idx,
                start=p_start,
                end=p_end,
                control_points=ctrls,
                is_curved=bool(ctrls),
                approx_arc_length_mm=round(arc_len, 3),
                compass_side=side,
            )
        )

    return ValidatedPatternGeometry(
        original_winding=orig_winding,
        winding_reversed=winding_reversed,
        signed_area_mm2=round(signed_area, 3),
        area_mm2=round(abs_area, 3),
        normalized_vertices=norm_verts,
        segments=segments,
        old_to_new_segment_map=old_to_new,
    )
