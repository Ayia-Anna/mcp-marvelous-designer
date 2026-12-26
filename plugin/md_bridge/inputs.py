"""Pure wire-format invariants shared by the standalone bridge and the MCP server."""

from __future__ import annotations

import math

MAX_VERTICES_PER_PATTERN = 2048
VALID_VERTEX_TYPES = frozenset({0, 2, 3})


def point_tuples(points, minimum=3):
    if not isinstance(points, list) or not minimum <= len(points) <= MAX_VERTICES_PER_PATTERN:
        raise ValueError(
            f"Expected at least {minimum} and at most {MAX_VERTICES_PER_PATTERN} vertices."
        )
    result = []
    for i, point in enumerate(points):
        if isinstance(point, dict):
            x, y, kind = point.get("x"), point.get("y"), point.get("type", 0)
        elif isinstance(point, (tuple, list)) and len(point) in (2, 3):
            x, y = point[:2]
            kind = point[2] if len(point) == 3 else 0
        else:
            raise ValueError(f"Invalid vertex format at index {i}.")
        if type(kind) is not int or kind not in VALID_VERTEX_TYPES:
            raise ValueError(f"Invalid VertexType at vertex {i}.")
        if isinstance(x, bool) or isinstance(y, bool):
            raise ValueError(f"Invalid boolean coordinate at vertex {i}.")
        try:
            x, y = float(x), float(y)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid coordinate at vertex {i}.") from exc
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"Non-finite coordinate at vertex {i}.")
        result.append((x, y, kind))
    if minimum >= 3 and len(result) > minimum:
        first, last = result[0], result[-1]
        if first[2] == last[2] and math.dist(first[:2], last[:2]) < 1e-4:
            result.pop()
    return result


def point_name(point):
    if isinstance(point, dict):
        for key in ("ArrangementName", "name", "Name"):
            value = point.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    if isinstance(point, str) and point.strip():
        return point.strip()
    return None


def validate_binding(spec):
    if not isinstance(spec, dict):
        raise ValueError("Expected an arrangement object.")
    name, index = spec.get("arrangement_name"), spec.get("arrangement_index")
    if (name is None) == (index is None):
        raise ValueError("Supply one arrangement_name or arrangement_index.")
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValueError("Expected a nonempty arrangement_name.")
    if index is not None and (type(index) is not int or not 0 <= index < 2**31):
        raise ValueError("Expected a nonnegative arrangement_index.")
    if spec.get("position_offset") is not None:
        pos = spec["position_offset"]
        if (
            not isinstance(pos, (list, tuple))
            or len(pos) != 3
            or any(
                type(x) not in (int, float) or not -(2**31) <= x < 2**31 or int(x) != x for x in pos
            )
        ):
            raise ValueError("position_offset requires three finite 32-bit integer values.")
    orientation = spec.get("orientation")
    if orientation is not None and (
        type(orientation) is not int or not -(2**31) <= orientation < 2**31
    ):
        raise ValueError("Expected a 32-bit integer orientation.")


def binding_notice():
    return dict(
        placement_3d_verified=False,
        placement_status="binding_only",
        may_require_reset=True,
        placement_guidance="Binding readback does not verify 3D movement. Check views and surface crossings. Only consider global reset before any group has settled.",
    )
