"""Millimetre-scale initial cloth geometry. MD world axes: Y up, Z forward."""

from math import ceil, cos, dist, hypot, isfinite, pi, sin
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Point = tuple[float, float, float]


class Station(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    center: Point
    across: Point
    width_mm: float = Field(gt=1, le=5000)


class PleatProfile(BaseModel):
    """Cross-section dimensions before remeshing. Radii describe the troughs."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    kind: Literal["knife", "knife_reverse", "accordion", "plain"] = "knife"
    count: int = Field(ge=1, le=96, strict=True)
    relief_mm: float = Field(ge=0, le=300)
    return_fraction: float = Field(default=0.17, ge=0, le=0.45)
    top_scale: float = Field(default=0.3, ge=0.05, le=1)
    release_fraction: float = Field(default=0.35, gt=0, le=1)
    flare_mm: float = Field(default=0, ge=0, le=2000)
    depth_ratio: float = Field(default=1, ge=0.3, le=2)
    top_cut_mm: float | None = Field(default=None, gt=5, le=20000)
    bottom_cut_mm: float | None = Field(default=None, gt=5, le=20000)
    cut: Literal["trapezoid", "sector"] = "trapezoid"
    seam_at_ridge: bool = False


Radius = Annotated[float, Field(gt=3, le=3000)]
Fall = Annotated[float, Field(ge=20, le=8000)]
Sweep = Annotated[float, Field(ge=5, lt=360)]


class Wrap(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    form: Literal["arc", "pleated_arc", "open_loop", "threaded_loop", "shoulder_wrap", "custom"]
    pleats: PleatProfile | None = None
    center_mm: Point | None = None
    section_y_mm: float | None = None
    section_half_height_mm: float = Field(default=8, ge=1, le=300)
    section_mode: Literal["auto", "all"] = "auto"
    radius_mm: Radius | None = None
    width_mm: float | None = Field(default=None, ge=5, le=3000)
    fall_mm: Fall | None = None
    clearance_mm: float = Field(default=12, ge=0, le=500)
    spacing_mm: float = Field(default=8, ge=2, le=70)
    sweep_deg: Sweep = 335
    azimuth_deg: float = Field(default=180, ge=-360, le=360)
    cut_length_mm: float | None = Field(default=None, gt=1, le=20000)
    stations: list[Station] | None = Field(default=None, min_length=2, max_length=256)
    grip: bool = Field(default=False, strict=True)


class ArcSector(Wrap):
    """One explicit panel. Retain compatibility with fully serialized Wrap inputs."""

    form: Literal["pleated_arc"]
    pleats: PleatProfile
    center_mm: Point
    radius_mm: Radius
    fall_mm: Fall
    sweep_deg: Sweep

    @classmethod
    def __get_pydantic_json_schema__(cls, core_schema, handler):
        # Keep the runtime validation of legacy keys. The offline planner has
        # no custom path, target mesh or anchor to sample.
        schema = handler(core_schema)
        fields = schema["properties"]
        for key in (
            "stations",
            "grip",
            "section_y_mm",
            "section_half_height_mm",
            "section_mode",
            "cut_length_mm",
            "width_mm",
        ):
            fields.pop(key, None)
        return schema


def vertices(path):
    if not 0 < path.stat().st_size <= 200_000_000:
        raise ValueError("Unexpected OBJ size.")
    pts = []
    with path.open(encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            line = line.lstrip()
            if len(line) > 1 and line[0] == "v" and line[1].isspace():
                p = tuple(map(float, line.split()[1:4]))
                if len(p) != 3 or not all(isfinite(c) for c in p) or len(pts) >= 1_500_000:
                    raise ValueError("Invalid or excessive surface data.")
                pts.append(p)
    if not pts:
        raise ValueError("No readable vertices.")
    return pts


def bounds(v):
    it = iter(v)
    low = list(next(it))
    high = low.copy()
    for p in it:
        for i, value in enumerate(p):
            if value < low[i]:
                low[i] = value
            if value > high[i]:
                high[i] = value
    return list(zip(low, high, strict=True))


def _section_stats(band):
    (a, b), _, (c, d) = bounds(band)
    cx, cz = (a + b) / 2, (c + d) / 2
    radius = max(hypot(x - cx, z - cz) for x, _, z in band)
    return cx, cz, radius, b - a, d - c


def _section_core(band):
    """Trim smaller separated side lobes without selecting by sample density."""
    ordered = sorted(band, key=lambda p: p[0])
    for _ in range(2):
        # Test each side independently. A thin slice can pass through one wrist only.
        _, _, _, width, depth = _section_stats(ordered)
        gap = max(0.025 * width, 0.1 * depth)
        breaks = [
            (abs(ordered[i][0] - ordered[i - 1][0]), i)
            for i in range(4, len(ordered) - 7)
            if abs(ordered[i][0] - ordered[i - 1][0]) > gap
        ]
        for _, i in sorted(breaks, reverse=True):
            _, _, _, sw, sd = _section_stats(ordered[:i])
            if not (0.4 * sd <= sw <= 0.75 * depth and sd <= 0.75 * depth):
                continue
            _, _, _, cw, cd = _section_stats(ordered[i:])
            if sw < 0.75 * cw and cd >= 0.8 * depth:
                ordered = ordered[i:]
                break
        ordered.reverse()
    return ordered


def neck(v):
    # Estimate a local constriction between a broad shoulder and a rising head.
    # Use overall height only for sampling scale, not to place a fixed collar.
    if not v:
        raise ValueError("Supply a surface or explicit profile.")
    lo, hi = bounds(v)[1]
    h = hi - lo
    if not 180 < h < 10000:
        raise ValueError("Supply an explicit profile in mm.")
    bins = [[] for _ in range(200)]
    for p in v:
        j = int((p[1] - lo) / h * len(bins))
        if j >= len(bins) // 3:
            bins[min(j, len(bins) - 1)].append(p)
    sections = []
    for band in bins:
        if len(band) >= 8:
            sections.append((sum(p[1] for p in band) / len(band), *_section_stats(band)))
    choices = []
    for y, cx, cz, r, w, d in sections:
        if not max(3, h * 0.006) < r < h * 0.11 or min(w, d) < 0.85 * r:
            continue
        below = above = 0.0
        for sy, sx, sz, _, sw, sd in sections:
            dy = (sy - y) / r
            if abs(sx - cx) > max(1.5 * r, sw * 0.2) or abs(sz - cz) > 2 * r:
                continue
            if -4.5 <= dy < -0.3 and sd >= r:
                below = max(below, sw / w)
            elif 0.3 < dy <= 5:
                above = max(above, min(sw / w, sd / d))
        # Sparse meshes may contain a shoulder and a single closed neck ring.
        if below < 1.45 or (above < 1.15 and len(sections) > 3):
            continue
        score = min(below, 4) + min(above, 2) + min(w, d) / max(w, d)
        choices.append((score, r, (cx, y, cz)))
    if not choices:
        raise ValueError("No credible neck section. Supply center_mm and radius_mm.")
    best, r, center = max(choices, key=lambda c: (c[0], -c[1]))
    if any(
        score > best * 0.94 and abs(c[1] - center[1]) > 3 * max(r, other_r)
        for score, other_r, c in choices
    ):
        raise ValueError("Ambiguous neck sections. Supply center_mm and radius_mm.")
    return center, r


def unit(v):
    length = hypot(*v)
    if length < 1e-7:
        raise ValueError("Repeated station or opposing width directions.")
    return tuple(c / length for c in v)


def blend(a, b, t):
    return tuple(x * (1 - t) + y * t for x, y in zip(a, b, strict=True))


def sweep(stations, spacing):
    """Sample paired rails. UV lengths use centreline arc length, preserving independent widths."""
    across = max(2, ceil(max(w for _, _, w in stations) / spacing))
    steps = [
        max(1, ceil(dist(a[0], b[0]) / spacing))
        for a, b in zip(stations, stations[1:], strict=False)
    ]
    if (sum(steps) + 1) * (across + 1) > 60000 or across > 511 or sum(steps) > 4095:
        raise ValueError("Increase spacing or reduce the path dimensions.")
    rows = []
    length = 0.0
    extreme = [1.0, 1.0]
    for i, (a, b) in enumerate(zip(stations, stations[1:], strict=False)):
        delta = dist(a[0], b[0])
        if delta < 0.1:
            raise ValueError("Successive stations coincide.")
        along = unit(tuple(q - p for p, q in zip(a[0], b[0], strict=True)))
        left, right = unit(a[1]), unit(b[1])
        if dist(left, right) > 1.999:
            raise ValueError("Add an intermediate station before reversing the width direction.")
        for axis in (left, right, unit(blend(left, right, 0.5))):
            if abs(sum(v * w for v, w in zip(axis, along, strict=True))) > 0.9999:
                raise ValueError("Width direction must be transverse to the path.")
        for j in range(1 if i else 0, steps[i] + 1):
            t = j / steps[i]
            center = blend(a[0], b[0], t)
            direction = unit(blend(left, right, t))
            width = a[2] * (1 - t) + b[2] * t
            row = []
            for k in range(across + 1):
                u = (k / across - 0.5) * width
                row.append(
                    [
                        *(x + u * d for x, d in zip(center, direction, strict=True)),
                        u,
                        length + t * delta,
                    ]
                )
            if rows:
                for k in (0, -1):
                    stretch = dist(row[k][:3], rows[-1][k][:3]) / dist(row[k][3:], rows[-1][k][3:])
                    extreme = [min(extreme[0], stretch), max(extreme[1], stretch)]
            rows.append(row)
        length += delta
    return rows, dict(
        length_mm=round(length, 2),
        rail_length_ratio_range=[round(q, 3) for q in extreme],
        bounds_mm=bounds([p[:3] for row in rows for p in (row[0], row[-1])]),
        vertices=len(rows) * (across + 1),
    )


def profile(spec, v, diagnostics=None):
    if spec.section_y_mm is not None:
        if spec.center_mm is not None or spec.radius_mm is not None:
            raise ValueError("Choose either a measured section or an explicit profile.")
        band = []
        bottom, top = float("inf"), -float("inf")
        for p in v:
            y = p[1]
            if y < bottom:
                bottom = y
            if y > top:
                top = y
            if abs(y - spec.section_y_mm) <= spec.section_half_height_mm:
                band.append(p)
        if len(band) < 8:
            raise ValueError("Insufficient samples at section height.")
        core = band
        if spec.section_mode == "auto":
            # Keep armrests and other lateral supports on broad, low objects.
            # A pre-sliced ring alone gives no information about object height.
            (a, b), _, (c, d) = bounds(band)
            if top - bottom <= 2 * spec.section_half_height_mm or top - bottom > max(b - a, d - c):
                core = _section_core(band)
        if diagnostics is not None:
            diagnostics.update(
                section_mode=spec.section_mode,
                section_excluded_vertices=len(band) - len(core),
                section_input_vertices=len(band),
            )
        cx, cz, radius, _, _ = _section_stats(core)
        if not 3 < radius < 3000:
            raise ValueError("Section radius out of range.")
        return (cx, spec.section_y_mm, cz), radius
    if (spec.center_mm is None) != (spec.radius_mm is None):
        raise ValueError("Provide both center_mm and radius_mm, or neither.")
    if spec.center_mm is not None:
        return spec.center_mm, spec.radius_mm
    if spec.form in ("arc", "pleated_arc", "custom"):
        raise ValueError("An arc requires center_mm and radius_mm.")
    return neck(v)


def draft_sheet(spec, v=()):
    if spec.section_mode != "auto" and spec.section_y_mm is None:
        raise ValueError("section_mode requires section_y_mm.")
    if spec.grip and spec.form != "custom":
        raise ValueError("Only a custom two-station helper can be a grip.")
    if (spec.form == "pleated_arc") != (spec.pleats is not None):
        raise ValueError("Supply pleats only for a pleated_arc.")
    if (
        spec.form not in ("arc", "pleated_arc")
        and {"sweep_deg", "azimuth_deg", "cut_length_mm"} & spec.model_fields_set
    ):
        raise ValueError("sweep_deg, azimuth_deg and cut_length_mm apply only to an arc.")
    if spec.form == "custom":
        if any(
            x is not None
            for x in (
                spec.center_mm,
                spec.radius_mm,
                spec.section_y_mm,
                spec.width_mm,
                spec.fall_mm,
            )
        ):
            raise ValueError("Custom paths define their own positions and widths.")
        if not spec.stations:
            raise ValueError("Supply custom stations.")
        rows, report = sweep(
            [(s.center, s.across, s.width_mm) for s in spec.stations], spec.spacing_mm
        )
        if spec.grip:
            if len(spec.stations) != 2:
                raise ValueError("A grip requires two stations.")
            tail, contact = spec.stations
            width = contact.width_mm
            side = dist(rows[0][0][3:], rows[-1][0][3:])
            if min(abs(tail.width_mm - width), abs(side - width)) < max(1.0, 0.08 * width):
                raise ValueError("The grip contact must be distinguishable from the other edges.")
            report.update(grip_contact_mm=width, grip_lengths_mm=[tail.width_mm, side, width, side])
        return rows, report
    if spec.stations:
        raise ValueError("Stations are for custom paths.")
    diagnostics = {}
    center, r = profile(spec, v, diagnostics)
    source = (
        "provided"
        if spec.center_mm
        else ("sampled_section" if spec.section_y_mm is not None else "upright_neck_estimate")
    )
    if spec.form == "shoulder_wrap":
        rows, report = shoulder_sheet(spec, center, r, v)
        return rows, report | dict(profile_source=source, **diagnostics)
    if spec.form == "pleated_arc":
        rows, report = pleated_arc(spec, center, r)
        return rows, report | dict(profile_source=source, **diagnostics)
    x, y, z = center
    R = r + spec.clearance_mm
    w = spec.width_mm or 0.83 * r
    fall = spec.fall_mm or 8 * r

    def at(dx, dy, dz, axis, width=w):
        return ((x + dx, y + dy, z + dz), axis, width)

    def ring(start, end, radius, height, width, n=36):
        return [
            at(radius * sin(t), height, radius * cos(t), (0, -1, 0), width)
            for t in [start + (end - start) * i / n for i in range(n + 1)]
        ]

    if spec.form == "arc":
        if spec.fall_mm is not None:
            raise ValueError("An arc has width and sweep only.")
        angle = pi * spec.sweep_deg / 180
        start = pi * spec.azimuth_deg / 180 - angle / 2
        n = max(8, ceil((spec.cut_length_mm or R * angle) / spec.spacing_mm))
        if spec.cut_length_mm is not None:
            # UV follows chords, not the ideal circle. Keep the entire chord off the support.
            radius = spec.cut_length_mm / (2 * n * sin(angle / (2 * n)))
            if radius * cos(angle / (2 * n)) < R - 1e-6 or radius > 3500:
                raise ValueError(
                    "Cut length incompatible with clearance. Check sweep angle and support."
                )
            R = radius
        path = ring(start, start + angle, R, 0, w, n)
    elif spec.form == "open_loop":
        if fall <= 3 * r or w > 2 * r:
            raise ValueError("Use a longer fall or narrower band for the open loop.")
        radius = max(R, r * 1.35 + w * 0.45)
        # Clear the shoulder ridge with the lower edge, not the centreline.
        h = -0.39 * r + w / 2
        depth = max(3.05 * r, radius + 1.2 * r)

        def end(side, drop):
            return [
                at(side * 0.84 * radius, -drop, depth, (side, 0, 0)),
                at(side * 0.93 * radius, -2.35 * r, depth, (side, 0, 0)),
                at(side * radius, -1.25 * r, depth * 0.84, (side, -0.26, 0)),
                at(side * radius, h - 0.22 * r, depth * 0.57, (side * 0.69, -0.74, 0)),
            ]

        path = end(1, fall) + ring(1.05, 2 * pi - 1.05, radius, h, w) + end(-1, fall * 0.82)[::-1]
    elif spec.form == "threaded_loop":
        w = spec.width_mm or 0.46 * r
        if not 0.16 * r <= w <= 0.55 * r or fall < 5 * r:
            raise ValueError("Use a thin band 0.16..0.55 radii wide and a longer fall.")
        radius = max(R, 1.51 * r)
        h = -1.52 * r
        depth = max(2.39 * r, radius + 1.05 * r)
        scale = max(0.63 * r, 1.68 * w)

        # Narrow end, U support, a first crossing, rear wrap, face loop,
        # up through the support loop, then down through the open face loop.
        def knot(a, b, c, axis=(0, -1, 0)):
            return at(a * scale, h + b * scale, depth + c * scale, axis, w)

        path = [
            at(0.16 * r, h - 0.72 * fall, depth + 0.61 * r, (1, 0, 0), w),
            at(0, h - 2.2 * r, depth + 0.61 * r, (1, 0, 0), w),
            knot(0, -1, 0, (1, 0, 0)),
            knot(-0.06, 0.61, 0, (1, 0, 0)),
            knot(0.88, 1.46, -0.16, (0.52, -0.85, 0)),
            at(0.96 * radius, -0.78 * r, 1.18 * r, (0.42, -1, 0), w),
        ]
        path += ring(1.12, 2 * pi - 1.12, radius, -0.21 * r, w)
        path += [
            at(-0.98 * radius, -0.82 * r, 1.12 * r, (-0.55, -1, 0), w),
            knot(-1.1, 0.92, 0.03),
            knot(-0.46, 0.40, 0.35),
            knot(0.39, 0.26, 0.35),
            knot(0.70, 0.23, 0.12),
            knot(0.61, 0.17, -0.22),
            knot(0.21, 0.1, -0.34),
            knot(-0.38, 0.01, -0.34),
            knot(-0.78, -0.28, -0.10),
            knot(-0.79, -0.34, 0.64),
            knot(-0.48, -0.20, 1.11),
            knot(0.38, -0.20, 1.11),
            knot(0.83, -0.20, 0.8),
            knot(0.98, -0.21, 0.19),
            knot(0.85, -0.22, -0.5, (-0.4, -1, 0)),
            knot(0.38, -0.1, -0.81, (-1, -0.45, 0.18)),
            knot(0, 0.52, -0.91, (-1, 0, 0)),
            knot(-0.20, 1.14, -0.56, (-1, 0, 0)),
            knot(-0.20, 1.18, 0.36, (-1, 0, 0)),
            knot(0, 0.84, 0.72, (-1, 0, 0)),
            knot(0, -1.1, 0.72, (-1, 0, 0)),
            at(0, h - 2.2 * r, depth + 0.61 * r + 0.72 * scale, (-1, 0, 0), w),
            at(0, h - fall, depth + 0.61 * r + 0.72 * scale, (-1, 0, 0), w),
        ]
    else:
        raise ValueError("Unsupported path.")
    rows, report = sweep(path, spec.spacing_mm)
    if spec.form == "arc":
        report.update(placement_radius_mm=R, azimuth_deg=spec.azimuth_deg)
    report.update(center_mm=center, radius_mm=r, profile_source=source, **diagnostics)
    return rows, report


def pleated_arc(spec, center, radius):
    """Wrap a graded sawtooth or accordion profile around an open elliptical arc."""
    p = spec.pleats
    if not spec.fall_mm or spec.width_mm is not None or spec.cut_length_mm is not None:
        raise ValueError(
            "Use fall_mm and optional pleats.top_cut_mm / bottom_cut_mm for this form."
        )
    if p.kind in ("accordion", "plain") and "return_fraction" in p.model_fields_set:
        raise ValueError("Only knife folds have a reverse run.")
    if p.kind == "plain":
        if p.count != 1 or p.relief_mm or p.seam_at_ridge:
            raise ValueError("Plain support requires one repeat, no relief and no ridge.")
    elif not p.relief_mm:
        raise ValueError("Supply positive fold relief.")
    x, y, z = center
    r = radius + spec.clearance_mm
    span = spec.sweep_deg * pi / 180
    pitch = span / p.count
    fall = spec.fall_mm
    if pitch * r * min(1, p.depth_ratio) < 6:
        raise ValueError("Use an arc pitch of at least 6 mm.")
    if p.kind != "plain" and pitch > pi / 2:
        raise ValueError("Use at most 90 degrees per fold repeat.")
    if p.kind == "plain":
        section = [(0, 0), (1, 0)]
    elif p.kind == "accordion":
        section = [(0, 0), (0.5, 1), (1, 0)]
        if p.seam_at_ridge:
            section = [(0, 1), (0.5, 0), (1, 1)]
    elif p.seam_at_ridge:
        valley = -p.return_fraction if p.kind == "knife" else 1 + p.return_fraction
        section = [(0, 1), (valley, 0), (1, 1)]
    else:
        a = (1 + p.return_fraction) / 2
        section = [(0, 0.5), (a, 1), (1 - a, 0), (1, 0.5)]
        if p.kind == "knife_reverse":
            section = [(u, 1 - v) for u, v in section]

    # Preserve one row at every ridge and trough. Between rows sample faces
    # in material order, even when the projected angle runs backwards.
    def point(i, u, v, t, material):
        weight = p.top_scale + (1 - p.top_scale) * min(1, t / p.release_fraction)
        q = (i + material + weight * (u - material)) / p.count
        angle = spec.azimuth_deg * pi / 180 + (q - 0.5) * span
        R = r + p.flare_mm * t
        relief = v * weight * p.relief_mm
        return [
            x + (R + relief) * sin(angle),
            y - t * fall,
            z + (R * p.depth_ratio + relief) * cos(angle),
        ]

    steps = max(2, ceil(fall / spec.spacing_mm))
    if steps > 511:
        raise ValueError("Increase spacing for this sheet.")
    rows = []
    lengths = [0.0]
    for i in range(p.count):
        for segment, ((u, v), (uu, vv)) in enumerate(zip(section, section[1:], strict=False)):
            run = abs(uu - u) * pitch * ((r + p.flare_mm) * max(1, p.depth_ratio) + p.relief_mm)
            n = max(1, ceil(hypot(run, (vv - v) * p.relief_mm) / spec.spacing_mm))
            if p.kind == "plain":
                # A plain arc is a continuous rail, not a single fold repeat.
                n = max(n, ceil(spec.sweep_deg / 12))
            total = len(rows) + n + (not rows)
            if total * (steps + 1) > 60000 or total > 4096:
                raise ValueError("Increase spacing for this sheet.")
            for j in range(1 if rows else 0, n + 1):
                xx = u + (uu - u) * j / n
                zz = v + (vv - v) * j / n
                material = (segment + j / n) / (len(section) - 1)
                row = [point(i, xx, zz, k / steps, material) for k in range(steps + 1)]
                if rows:
                    lengths.append(lengths[-1] + dist(row[-1], rows[-1][-1]))
                rows.append(row)

    starts = [0.0]
    for a, b in zip(rows, rows[1:], strict=False):
        starts.append(starts[-1] + dist(a[0], b[0]))
    top_length = starts[-1]
    top = p.top_cut_mm or top_length
    bottom = p.bottom_cut_mm or lengths[-1]
    if max(top, bottom) > 20000:
        raise ValueError("Split the panel into shorter arcs.")
    # A sector keeps both sides the same length as the centre grainline.
    # A straight-edged trapezoid instead prioritises stable edge indexing.
    angle = (bottom - top) / fall if p.cut == "sector" else 0
    if abs(angle) >= 2 * pi:
        raise ValueError("Split the panel before the developed sector overlaps itself.")
    lo, hi = float("inf"), 0
    for i, row in enumerate(rows):
        for j, pt in enumerate(row):
            t = j / steps
            left = (starts[i] / top_length - 0.5) * top
            right = (lengths[i] / lengths[-1] - 0.5) * bottom
            along = left + (right - left) * t
            if abs(angle) < 1e-6:
                pt.extend([fall * t, along])
            else:
                inner = top / angle
                radial = inner + fall * t
                theta = along / radial
                pt.extend([radial * cos(theta) - inner, radial * sin(theta)])
            if i:
                prev = rows[i - 1][j]
                ratio = dist(pt[:3], prev[:3]) / dist(pt[3:], prev[3:])
                lo, hi = min(lo, ratio), max(hi, ratio)
    return rows, dict(
        center_mm=center,
        radius_mm=radius,
        vertices=len(rows) * (steps + 1),
        bounds_mm=bounds(pt[:3] for row in rows for pt in row),
        profile=p.kind,
        cut=p.cut,
        side_length_mm=fall if angle else hypot(fall, (bottom - top) / 2),
        count=p.count,
        top_cut_mm=top,
        bottom_cut_mm=bottom,
        placed_top_mm=top_length,
        placed_bottom_mm=lengths[-1],
        crosswise_length_ratio_range=[lo, hi],
        native_fold_angles_applied=False,
    )


def flank_extra(points, center, radius, left, offset, support_radius, fall, clearance):
    """Estimate the lower flank envelope while separating out disconnected forearms."""
    cx, cy, cz = center
    sections = {}
    for x, y, z in points:
        h = cy - y
        if 6 * radius < h < fall + radius * 0.25:
            sections.setdefault(int(h / (0.6 * radius)), []).append((x - cx, z - cz))
    extra = 0.0
    for samples in sections.values():
        if len(samples) < 8:
            continue
        samples.sort(key=lambda p: abs(p[0]))
        previous = 0.0
        for dx, dz in samples:
            if abs(dx) - previous > 0.62 * radius:
                break
            previous = abs(dx)
            if dx <= 0:
                reach = hypot(min(0, dx - left), dz - offset)
                extra = max(extra, reach + clearance - support_radius)
    if extra > radius:
        raise ValueError(
            "Flank envelope exceeds the supported width. Check posture or use custom stations."
        )
    return extra


def shoulder_sheet(spec, center, r, points):
    """Continuous panel around one flank. Develop two shoulder returns over different radii."""
    x, y, z = center
    pitch = spec.spacing_mm
    depth = spec.fall_mm or r * 16
    over = spec.width_mm or r * 1.65
    gap = spec.clearance_mm
    if not 0.65 * r < over < 2.25 * r or depth < 10 * r:
        raise ValueError("Use a shoulder width 0.65..2.25 radii and at least ten radii of fall.")
    # Flat front, half cylinder below the opposite arm, flat back. Off-centre neck.
    a = 2.72 * r + gap
    b = 2.32 * r + gap
    c = (a + b) / 2
    lead = 1.04 * r + gap
    right = lead + over
    left = -0.81 * r
    extra = flank_extra(points, center, r, left, (a - b) * 0.5, c, depth, gap)
    span = right - left
    total = span * 2 + pi * c
    side_y = -4.95 * r
    up = -1.72 * r
    bottom = -depth
    cols = ceil(total / pitch)
    n = ceil((depth + pi * a + 3 * r) / pitch)
    if (cols + 1) * (n + 1) > 60000 or n > 511 or cols > 4095:
        raise ValueError("Increase spacing for this sheet.")
    rows = []
    for i in range(cols + 1):
        u = total * i / cols
        front = u < total / 2
        t = min(u, total - u)
        radius = a if front else b
        if t < span:
            dx = right - t
            dz = radius if front else -radius
        else:
            angle = (t - span) / c
            dx = left - c * sin(angle)
            dz = (a - b) * 0.5 + (1 if front else -1) * c * cos(angle)
        # Use true material distances across the shoulder. Keep the lower edge free.
        q = min(1, max(0, (dx + 2 * r) / (lead + 2 * r)))
        high = side_y + q * (up - side_y)
        extension = 0.19 * pi * radius
        high += min(1, max(0, (dx - lead) / (0.52 * r))) * extension
        row = []
        for j in range(n + 1):
            v = high + (bottom - high) * j / n
            zz = dz
            yy = v
            if v > up:
                theta = min(pi, (v - up) / radius)
                zz = dz * cos(theta)
                yy = up + radius * sin(theta) - max(0, v - up - radius * pi)
            # Blend the measured hip clearance out before reaching the arms.
            fraction = min(1.0, max(0.0, (-v / r - 6) / 4))
            shift = extra * fraction * fraction * (3 - 2 * fraction)
            dx_out = dx + shift * min(0, dx - left) / c
            zz += shift * (dz - (a - b) * 0.5) / c
            row.append([x + dx_out, y + yy, z + zz, v, u])
        rows.append(row[::-1])
    return rows, dict(
        length_mm=round(total, 2),
        vertices=len(rows) * (n + 1),
        shoulder_width_mm=over,
        lower_clearance_added_mm=round(extra, 3),
        shoulder_return_mm=round(over - 0.52 * r, 2),
        bounds_mm=bounds([p[:3] for row in rows for p in row]),
        center_mm=center,
        radius_mm=r,
    )


def arc_trace_edges(profile):
    """Candidate boundary order after tracing. Never assume MD kept all four edges."""
    if profile.kind == "plain" and profile.cut == "sector":
        return dict(top=0, start=1, bottom=2, end=3)
    return dict(start=0, bottom=1, end=2, top=3)


def trace_grid(spec, rows, report):
    if spec.form != "pleated_arc":
        return rows
    edges = report["trace_edges"] = arc_trace_edges(spec.pleats)
    if edges["top"] == 0:
        # Trace the inner curve first. Starting at a radial side can leave a
        # one-cell fragment on the inner arc. Preserve XYZ, UV and winding.
        if len(rows) > 512:
            raise ValueError("Increase spacing to keep the traced sector within 512 columns.")
        return [list(col) for col in zip(*reversed(rows), strict=True)]
    return rows


def segmented_arc(panel: Wrap, count: int, support: Wrap | None = None, prefix="Arc"):
    """Repeat one explicit open section every 360/count degrees without mirroring."""
    if type(count) is not int or not 2 <= count <= 48:
        raise ValueError("Use 2..48 sectors.")
    if (
        not prefix.strip()
        or prefix != prefix.strip()
        or not prefix.isprintable()
        or len(prefix) > 76
    ):
        raise ValueError("Use a short pattern prefix.")
    step = 360 / count
    placements = []
    stages = []
    arc_names = []
    for role, template in (("Support", support), ("Face", panel)):
        if template is None:
            continue
        if (
            template.form != "pleated_arc"
            or template.center_mm is None
            or template.sweep_deg >= step
        ):
            raise ValueError(
                "Supply one pleated_arc sector with explicit centre and sweep smaller than 360/count."
            )
        if support and (
            panel.center_mm is None
            or support.center_mm[::2] != panel.center_mm[::2]
            or support.azimuth_deg != panel.azimuth_deg
        ):
            raise ValueError("Align support and panels to the same XZ centre and starting azimuth.")
        # A subsequent placement preview evaluates each rotated mesh.
        # Avoid materialising up to 96 full grids in a planning request.
        rows, report = draft_sheet(template)
        trace_grid(template, rows, report)
        edges = report["trace_edges"]
        names = []
        for i in range(count):
            name = f"{prefix}_{role}_{i + 1}"
            spec = template.model_dump(exclude_unset=True)
            spec["azimuth_deg"] = (template.azimuth_deg + i * step + 180) % 360 - 180
            placements.append(dict(name=name, spec=spec))
            names.append(name)
        seams = [
            dict(
                pattern_a=name,
                edge_a=edges["end"],
                pattern_b=names[(i + 1) % count],
                edge_b=edges["start"],
                pairing="start_to_end",
            )
            for i, name in enumerate(names)
        ]
        if arc_names:
            seams.extend(
                dict(
                    pattern_a=a,
                    edge_a=stages[0]["trace_edges"]["bottom"],
                    pattern_b=b,
                    edge_b=edges["top"],
                    pairing="start_to_end",
                    allow_gather_pleat=True,
                )
                for a, b in zip(arc_names, names, strict=True)
            )
        stages.append(dict(names=names, seam_candidates=seams, trace_edges=edges))
        arc_names = names
    return dict(
        placements=placements,
        stages=stages,
        review=[
            "Preview each placement and inspect actual remeshed edges. These indices assume four edges in traced UV order. Recheck lengths and directions before sewing.",
            "Settle and temporarily freeze any support before adding faces. Recheck crossings, release, simulate and compare the envelope. No fold angles or properties are applied.",
        ],
    )
