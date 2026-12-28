"""Inspect and plan fixed-width edits to physical properties on a saved fabric pattern."""

import math
import struct
from itertools import pairwise
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .fold_copy import _MAX_LINES, _elastic_fields, _internal_shape, _Record, _sine

_MATERIAL_TOL_MM = 0.05


class LineProperty(BaseModel):
    """One straight contour segment or open single-segment internal shape, zero-based."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    scope: Literal["internal", "edge"]
    index: int = Field(ge=0, lt=_MAX_LINES)
    angle: int | None = Field(
        default=None,
        ge=0,
        le=360,
        description="Degrees on one open straight internal segment. For a whole polyline use md_prepare_fold_copy.",
    )
    elastic_enabled: bool | None = None
    ratio: float | None = Field(default=None, ge=0.01, le=1, description="Fraction of cut length")
    strength: float | None = Field(
        default=None, ge=1, le=100_000_000, description="Native K, independent of UI strength"
    )

    @model_validator(mode="after")
    def check_target(self):
        if self.scope == "edge" and self.angle is not None:
            raise ValueError("Fold angle applies to internal shapes only.")
        if all(v is None for v in (self.angle, self.elastic_enabled, self.ratio, self.strength)):
            raise ValueError("Select a fold or elastic property.")
        return self


class PatternProperties(BaseModel):
    """Optional changes to additional thickness and selected lines on one pattern."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    collision_mm: float | None = Field(default=None, ge=0, le=20)
    rendering_mm: float | None = Field(default=None, ge=0, le=20)
    lines: list[LineProperty] = Field(default_factory=list, max_length=_MAX_LINES)

    @model_validator(mode="after")
    def check_duplicates(self):
        if len({(line.scope, line.index) for line in self.lines}) != len(self.lines):
            raise ValueError("Combine edits to the same line into one entry.")
        return self


def _flag(field):
    raw = field.raw(1, 1)
    if raw not in (b"\0", b"\1"):
        raise ValueError("Invalid native flag.")
    return raw == b"\1"


def _uint(field):
    return struct.unpack("<I", field.raw(5, 4))[0]


def _read(key, field):
    if key == "elastic_enabled":
        return _flag(field)
    raw = field.raw(6, 4)
    value = struct.unpack("<f", raw)[0]
    if not math.isfinite(value):
        raise ValueError(f"Non-finite native {key}.")
    if key == "angle":
        if not -1 <= value <= 1:
            raise ValueError("Invalid native fold sine.")
        return round(180 + 2 * math.degrees(math.asin(value)), 4)
    # Preserve exact float32 readback, including ratios at the lower limit.
    if struct.pack("<f", round(value, 6)) == raw:
        value = round(value, 6)
    if (
        value < 0
        or (key == "strength" and not value)
        or (key == "ratio" and not 0.01 <= value <= 2)
    ):
        raise ValueError(f"Invalid native {key}.")
    return value


def _transform(shape, xy):
    matrix = shape["mapTransformer2D"].mapping()["m3Matrix"].raw(13, 36)
    a, b, _, c, d, _, tx, ty, _ = struct.unpack("<9f", matrix)
    x, y = xy
    return a * x + c * y + tx, b * x + d * y + ty


def _path(mesh, line, shape, contour, points):
    """Check the saved reference chain, including its endpoints in the material frame."""
    rows = line["listMeshPoint"].records(65536)
    if len(rows) < 2:
        raise ValueError("Line has no usable mesh path. Remesh and resave.")
    ids = []
    count = _uint(mesh["uiVertexCount2D"])
    for row in rows:
        item = row.mapping()
        idx = _uint(item["uiMeshPointIndex"])
        if not _flag(item["bMeshEdgeList"]) or idx >= count:
            raise ValueError("Invalid line mesh reference.")
        ids.append(idx)
    if len(set(ids)) != len(ids):
        raise ValueError("Repeated vertex in line mesh.")
    rest = mesh["baRest"]
    if rest.kind != 15 or rest.size != 8 * count:
        raise ValueError("Invalid material vertex buffer.")
    ends = []
    for key, vertex in (("uiStartPointIndex", ids[0]), ("uiEndPointIndex", ids[-1])):
        index = _uint(line[key])
        if index >= len(points):
            raise ValueError("Missing line endpoint.")
        xy = struct.unpack("<ff", points[index].mapping()["v2Position"].raw(10, 8))
        if shape is not contour:
            xy = _transform(shape, xy)
        xy = _transform(contour, xy)
        uv = struct.unpack_from("<ff", rest.data, rest.start + 8 * vertex)
        if not math.dist(uv, xy) <= _MATERIAL_TOL_MM:
            raise ValueError("Line endpoint and saved mesh disagree. Remesh and resave.")
        ends.append(xy)
    if ends[0] == ends[1]:
        raise ValueError("Coincident endpoints.")
    # The same two endpoints can also bound a different, stale path in the mesh.
    (x, y), (u, v) = ends
    length = math.dist(*ends)
    dx, dy = (u - x) / length, (v - y) / length
    previous = -math.inf
    for idx in ids:
        a, b = struct.unpack_from("<ff", rest.data, rest.start + 8 * idx)
        distance = (a - x) * dx + (b - y) * dy
        offset = abs((a - x) * dy - (b - y) * dx)
        if not (distance > previous and offset <= _MATERIAL_TOL_MM):
            raise ValueError("Saved mesh path diverges from the straight line.")
        previous = distance
    return ids, ends


def _line(contour, points, edges, inner, scope, index):
    if scope == "internal":
        shape = _internal_shape(inner, index)
        segments = shape["listLine"].records(_MAX_LINES)
        if len(segments) > 1:
            # The fold tool writes one angle per shape. Never suggest it to bypass protection.
            if _flag(contour["bHalfSymmetric"]) or any(
                key in shape and _flag(shape[key]) for key in ("bClosed", "bPartialPropertyExist")
            ):
                raise ValueError(
                    "Closed, partially assigned or symmetric polylines are unsupported."
                )
            for segment in segments:
                part = segment.mapping()
                if not {"bEditable", "bLockState", "bMirroredLine"} <= part.keys():
                    raise ValueError("Cannot verify polyline edit permissions.")
                if (
                    not _flag(part["bEditable"])
                    or _flag(part["bLockState"])
                    or _flag(part["bMirroredLine"])
                ):
                    raise ValueError("Read-only, locked or mirrored polylines are unsupported.")
            raise ValueError(
                "md_prepare_native_copy requires one open straight internal segment. "
                "For one angle on the entire polyline, use md_prepare_fold_copy with "
                "expected_line_count, index, expected_angle and angle. "
                "Polyline elastic edits are unsupported."
            )
        _elastic_fields(shape)
        line = segments[0].mapping()
        points = shape["listPoint"].records(2)
    else:
        if index >= len(edges):
            raise ValueError("Unknown contour edge.")
        shape = contour
        line = edges[index].mapping()
        if (
            line["iLineType"].raw(4, 4) != bytes(4)
            or not _flag(line["bEditable"])
            or _flag(line["bLockState"])
            or _flag(shape["bPartialPropertyExist"])
        ):
            raise ValueError("Expected an editable straight edge without partial properties.")
    if _flag(contour["bHalfSymmetric"]) or _flag(line["bMirroredLine"]):
        raise ValueError("Mirrored lines require a separate symmetry check.")
    fields = dict(
        elastic_enabled=line["bRubberBand"],
        ratio=line["fRubberBandRatio"],
        strength=line["fRubberBandK"],
    )
    if scope == "internal":
        fields["angle"] = shape["fInnerRestSineAngle"]
    return line, shape, points, fields


def _edge(a, b):
    return (a, b) if a < b else (b, a)


def _check_paths(mesh, paths):
    # Keep only requested edges in memory, and scan the triangle buffer once per panel.
    pending = {edge for _, edges in paths for edge in edges}
    if not pending:
        return
    tri = mesh["baTri"]
    if tri.kind != 15 or tri.size != 12 * _uint(mesh["uiTriangleCount"]):
        raise ValueError("Invalid triangle buffer.")
    count = _uint(mesh["uiVertexCount2D"])
    view = memoryview(tri.data)[tri.start : tri.start + tri.size]
    for a, b, c in struct.iter_unpack("<III", view):
        if max(a, b, c) >= count or a == b or b == c or a == c:
            raise ValueError("Invalid triangle indices.")
        pending.discard(_edge(a, b))
        pending.discard(_edge(b, c))
        pending.discard(_edge(c, a))
    for info, edges in paths:
        if not pending.isdisjoint(edges):
            info.update(
                mesh_mapped=False, editable=False, reason="Line does not follow mesh edges."
            )


def _properties(pattern, selection):
    thickness = dict(
        collision_mm=pattern["mapPatternDynamics"].mapping()["fAdditionalCollisionThickness"],
        rendering_mm=pattern["fAdditionalRenderingThickness"],
    )
    contour = pattern["mapShape2D"].mapping()
    mesh = pattern["mapFabricShape2D"].mapping()["mapMesh2D"].mapping()
    inner = pattern["listInnerShape"].records(_MAX_LINES)
    edges = contour["listLine"].records(_MAX_LINES)
    points = contour["listPoint"].records(_MAX_LINES)
    if selection is None:
        selection = [("internal", i) for i in range(len(inner))] + [
            ("edge", i) for i in range(len(edges))
        ]
    lines, slots, paths = [], [], []
    for scope, index in selection:
        info = dict(scope=scope, index=index, mesh_mapped=False, editable=False)
        lines.append(info)
        try:
            line, shape, pts, fields = _line(contour, points, edges, inner, scope, index)
            info.update({k: _read(k, v) for k, v in fields.items()})
            ids, ends = _path(mesh, line, shape, contour, pts)
            info.update(mesh_points=len(ids), endpoints_mm=ends, mesh_mapped=True, editable=True)
            paths.append((info, [_edge(a, b) for a, b in pairwise(ids)]))
            slots.append(fields)
        except ValueError as exc:
            info["reason"] = str(exc)
            slots.append({})
    _check_paths(mesh, paths)
    summary = {k: _read(k, v) for k, v in thickness.items()}
    summary.update(internal_count=len(inner), edge_count=len(edges), lines=lines)
    return summary, thickness, slots


def inspect_properties(pattern: dict[str, _Record]) -> dict:
    """Read native settings and identify unsupported or disconnected mesh paths."""
    try:
        return _properties(pattern, None)[0]
    except (KeyError, struct.error) as exc:
        raise ValueError("Incomplete native pattern properties.") from exc


def property_changes(
    pattern: dict[str, _Record], edits: PatternProperties
) -> tuple[list[tuple[int, bytes]], dict]:
    """Build an in-memory patch list. The caller verifies the project preview before publication."""
    selection = [(line.scope, line.index) for line in edits.lines]
    try:
        before, thickness, slots = _properties(pattern, selection)
    except (KeyError, struct.error) as exc:
        raise ValueError("Incomplete native pattern properties.") from exc
    patches = []

    def patch(info, fields, edit):
        after = info.copy()
        for key, slot in fields.items():
            value = getattr(edit, key)
            if value is None:
                continue
            if key == "elastic_enabled":
                data = bytes([value])
            else:
                data = struct.pack("<f", _sine(value) if key == "angle" else value)
            if data != slot.raw(slot.kind, len(data)):
                patches.append((slot.start, data))
                after[key] = _read(key, _Record(data, 0, len(data), slot.kind))
        return after

    after = patch(before, thickness, edits)
    after["lines"] = []
    for info, fields, line in zip(before["lines"], slots, edits.lines, strict=True):
        if not info["editable"]:
            raise ValueError(f"{line.scope} {line.index}: {info['reason']}")
        after["lines"].append(patch(info, fields, line))
    return patches, dict(before=before, after=after)
