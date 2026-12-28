"""Map existing material vertices to measured sections, planes, or an adjacent panel."""

from bisect import bisect_right
from collections import defaultdict
from math import cos, dist, exp, floor, hypot, radians, sin, sqrt
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

from ..vision.crossings import cross, dot, sub
from .dart_fit import _trunk
from .spatial import blend, bounds, unit

Coord = Annotated[float, Field(strict=True, ge=-100000, le=100000, allow_inf_nan=False)]
Radius = Annotated[float, Field(strict=True, ge=1, le=10000, allow_inf_nan=False)]
Vec = tuple[Coord, Coord, Coord]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Section(_Model):
    """t is the fraction from the lower fold (or cut edge) to the top of the material box."""

    t: float = Field(ge=0, le=1, strict=True)
    center_mm: Vec
    radii_mm: tuple[Radius, Radius]
    sweep_deg: float = Field(default=172, gt=0, lt=360, strict=True)
    up: Vec | None = None
    front: Vec | None = None


class WrapPanel(_Model):
    """Sweep uses the full 2D bounding width. Narrow cut rows occupy part of that arc."""

    kind: Literal["wrap"]
    stations: list[Section] = Field(min_length=2, max_length=32)
    up: Vec = (0, 1, 0)
    front: Vec = (0, 0, 1)
    reverse_u: StrictBool = Field(
        default=False,
        description="Reverse material width around the same support for a mirrored inward-facing panel.",
    )
    turn_mm: float = Field(default=0, ge=0, le=200, strict=True)
    # Absolute angle of the folded return from straight, sign selects face.
    turn_deg: float = Field(default=-150, ge=-175, le=175, strict=True)

    @model_validator(mode="after")
    def ordered(self):
        if self.stations[0].t != 0 or self.stations[-1].t != 1:
            raise ValueError("Wrap stations must start at t=0 and end at t=1.")
        for a, b in zip(self.stations, self.stations[1:], strict=False):
            if b.t - a.t < 1e-5 or dist(a.center_mm, b.center_mm) < 0.01:
                raise ValueError("Use increasing fractions and distinct centers.")
        return self


class PlanePanel(_Model):
    """Place the center of the material bounds at center_mm without rescaling."""

    kind: Literal["plane"]
    center_mm: Vec
    up: Vec = (0, 1, 0)
    front: Vec = (0, 0, 1)


class FollowPanel(_Model):
    """Map the material center into host cut coordinates measured from its bottom center."""

    kind: Literal["follow"]
    host: str = Field(min_length=1, max_length=256)
    center_uv_mm: tuple[Coord, Coord]
    offset_mm: float = Field(ge=-200, le=200, strict=True)
    rotation_deg: float = Field(default=0, ge=-360, le=360, strict=True)
    scale: tuple[Coord, Coord] = Field(default=(1, 1))

    @model_validator(mode="after")
    def check_fit(self):
        if not self.host.strip():
            raise ValueError("Supply the exact host name.")
        if not 0.1 <= abs(self.offset_mm) or any(not 0.1 <= s <= 10 for s in self.scale):
            raise ValueError("Use nonzero stand-off (at least 0.1 mm) and scale 0.1..10.")
        return self


class LocalOffset(_Model):
    """Displace an existing drape smoothly around a material-space center."""

    kind: Literal["local_offset"]
    center_uv_mm: tuple[Coord, Coord]
    radii_mm: tuple[Radius, Radius]
    delta_mm: Vec

    def apply(self, uv, xyz):
        (left, right), (bottom, _) = bounds(uv)
        u, v = self.center_uv_mm
        u += (left + right) / 2
        v += bottom
        ru, rv = self.radii_mm
        if not 0 < hypot(*self.delta_mm) <= min(ru, rv):
            raise ValueError("Use a nonzero displacement up to the smaller falloff radius.")
        distances = [((a - u) / ru) ** 2 + ((b - v) / rv) ** 2 for a, b in uv]
        if min(distances) > 1:
            raise ValueError("No material vertex within the local offset ellipse.")
        moved = []
        for point, q in zip(xyz, distances, strict=True):
            w = exp(-q)
            moved.append(tuple(p + w * d for p, d in zip(point, self.delta_mm, strict=True)))
        return moved


Placement = Annotated[
    WrapPanel | PlanePanel | FollowPanel | LocalOffset, Field(discriminator="kind")
]


def _frame(up, front):
    up = unit(up)
    right = unit(cross(up, unit(front)))
    return right, up, cross(right, up)


def _point(o, a, x, b, y):
    return tuple(o[k] + a[k] * x + b[k] * y for k in range(3))


def _section_frame(section, spec):
    x, y, z = _frame(section.up or spec.up, section.front or spec.front)
    return section.center_mm, x, y, z, *section.radii_mm, radians(section.sweep_deg)


def map_panel(uv, spec: WrapPanel | PlanePanel):
    (left, right), (bottom, top) = bounds(uv)
    width, height = right - left, top - bottom
    if min(width, height) < 0.01:
        raise ValueError("A material panel needs width and height.")
    cx = (left + right) * 0.5
    if isinstance(spec, PlanePanel):
        x, y, _ = _frame(spec.up, spec.front)
        return [_point(spec.center_mm, x, u - cx, y, v - (bottom + top) / 2) for u, v in uv]
    if spec.turn_mm * 2 >= height:
        raise ValueError("The folded return must fit above the lower fold.")
    stations = [_section_frame(s, spec) for s in spec.stations]
    levels = [s.t for s in spec.stations]
    for a, b in zip(stations, stations[1:], strict=False):
        if dot(a[1], b[1]) <= 0 or dot(a[3], b[3]) <= 0:
            raise ValueError("Break large frame turns into smaller stations.")
        if dot(sub(b[0], a[0]), blend(a[2], b[2], 0.5)) <= 0:
            raise ValueError("Advance along up from the lower edge to the top.")
    angle = radians(spec.turn_deg)

    def arc(frame, u, h):
        o, x, _, z, rx, rz, sweep = frame
        return _point(o, x, (rx + h) * sin(u * sweep), z, (rz + h) * cos(u * sweep))

    result = []
    for u, v in uv:
        u = (cx - u if spec.reverse_u else u - cx) / width
        v -= bottom + spec.turn_mm
        h = 0
        if v < 0:
            h = -v * sin(angle)
            v *= cos(angle)
        if v < 0:
            # Do not extrapolate a changing frame or radius past the first station.
            base = stations[0]
            if min(base[4], base[5]) + h <= 0:
                raise ValueError("Return exceeds a local radius.")
            start = arc(base, u, h)
            result.append(tuple(q + v * w for q, w in zip(start, base[2], strict=True)))
            continue
        t = v / (height - spec.turn_mm)
        i = min(len(levels) - 2, max(0, bisect_right(levels, t) - 1))
        a, b = stations[i : i + 2]
        if min(a[4], a[5], b[4], b[5]) + h <= 0:
            raise ValueError("Return exceeds a local radius.")
        result.append(
            blend(arc(a, u, h), arc(b, u, h), (t - levels[i]) / (levels[i + 1] - levels[i]))
        )
    return result


def _det(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])


class MaterialSurface:
    """Piecewise-linear attachment to the actual host after clearance correction."""

    def __init__(self, uv, xyz, triangles):
        if not triangles or len(uv) != len(xyz):
            raise ValueError("A material surface requires matched vertices and faces.")
        (left, r), (b, t) = bounds(uv)
        self.origin = ((left + r) / 2, b)
        self.uv = uv
        self.xyz = xyz
        self.cell = max(1.0, sqrt((r - left) * (t - b) / len(triangles)) * 2)
        self.grid = defaultdict(list)
        budget = 1_500_000
        for tri in triangles:
            a, c, d = (uv[i] for i in tri)
            area = _det(a, c, d)
            if abs(area) < 1e-8:
                raise ValueError("Degenerate material face on host.")
            (x0, x1), (y0, y1) = bounds((a, c, d))
            low, high = self._key((x0, y0)), self._key((x1, y1))
            budget -= (high[0] - low[0] + 1) * (high[1] - low[1] + 1)
            if budget < 0:
                raise ValueError("Host surface index exceeds budget.")
            for x in range(low[0], high[0] + 1):
                for y in range(low[1], high[1] + 1):
                    self.grid[x, y].append((tri, area))

    def _key(self, p):
        return floor(p[0] / self.cell), floor(p[1] / self.cell)

    def follow(self, uv, spec: FollowPanel):
        (left, r), (b, t) = bounds(uv)
        angle = radians(spec.rotation_deg)
        c, s = cos(angle), sin(angle)
        x0, y0 = (a + b for a, b in zip(self.origin, spec.center_uv_mm, strict=True))
        result = []
        budget = 4_000_000
        for u, v in uv:
            u = (u - (left + r) / 2) * spec.scale[0]
            v = (v - (b + t) / 2) * spec.scale[1]
            p = x0 + c * u - s * v, y0 + s * u + c * v
            for tri, area in self.grid.get(self._key(p), ()):
                budget -= 1
                if budget < 0:
                    raise ValueError("Attachment lookup exceeds budget.")
                a, second, d = (self.uv[i] for i in tri)
                wb = _det(a, p, d) / area
                wd = _det(a, second, p) / area
                if min(wb, wd, 1 - wb - wd) < -1e-5:
                    continue
                A, B, D = (self.xyz[i] for i in tri)
                U, V = sub(B, A), sub(D, A)
                n = unit(cross(U, V))
                offset = spec.offset_mm if area > 0 else -spec.offset_mm
                base = _point(A, U, wb, V, wd)
                result.append(tuple(q + offset * k for q, k in zip(base, n, strict=True)))
                break
            else:
                raise ValueError(
                    f"Attachment leaves {spec.host!r} at material point {p}. Check center_uv_mm and scale."
                )
        return result


def measure_sections(points, levels, band, front_xz, padding, core):
    """Project onto an upright support. Return editable station seeds in world coordinates."""
    if not 2 <= len(levels) <= 32 or any(b <= a for a, b in zip(levels, levels[1:], strict=False)):
        raise ValueError("Provide 2..32 increasing heights in mm.")
    x, _, z = _frame((0, 1, 0), (front_xz[0], 0, front_xz[1]))
    if len(points) * len(levels) > 16_000_000:
        raise ValueError("Reduce section count or support resolution.")
    rows = []
    stations = []
    for y in levels:
        section = [(dot(p, x), p[1], dot(p, z)) for p in points if abs(p[1] - y) <= band / 2]
        if len(section) < 8:
            raise ValueError(
                f"Insufficient vertices near {y} mm. Widen band_mm or supply stations."
            )
        selected = _trunk(section) if core else section
        (left, r), _, (b, f) = bounds(selected)
        a, d = (r - left) / 2, (f - b) / 2
        if min(a, d) < 1:
            raise ValueError("Section is too narrow to fit.")
        cx, cz = (r + left) / 2, (b + f) / 2
        scale = max(1.0, max(hypot((u - cx) / a, (v - cz) / d) for u, _, v in selected))
        center = _point((0, y, 0), x, cx, z, cz)
        radii = (a * scale + padding, d * scale + padding)
        stations.append(
            Section(t=(y - levels[0]) / (levels[-1] - levels[0]), center_mm=center, radii_mm=radii)
        )
        rows.append(
            dict(
                y_mm=y,
                selected=len(selected),
                excluded=len(section) - len(selected),
                half_extents_mm=(a, d),
                enclosure_factor=scale,
            )
        )
    return dict(
        front=WrapPanel(kind="wrap", stations=stations, front=z).model_dump(exclude_none=True),
        back=WrapPanel(kind="wrap", stations=stations, front=tuple(-a for a in z)).model_dump(
            exclude_none=True
        ),
        sections=rows,
        warning="Upright envelope seeds only. Inspect excluded limbs and outliers, adjust sweep and use a separate axis for tilted supports. Not a clearance proof.",
    )
