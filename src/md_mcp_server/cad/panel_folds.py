"""Read-only measurement of material traces on a saved triangular cloth panel."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from math import atan2, degrees, dist, hypot
from typing import NamedTuple

from pydantic import BaseModel, ConfigDict, Field

from ..vision.crossings import cross, dot, sub
from .fold_copy import _NATIVE_ERRORS, _parts, _read_project
from .native_copy import _index, _lookup, _Mesh, _state
from .panel_surface import Coord
from .spatial import blend, bounds

_EPS = 1e-7  # In millimetres, only to absorb roundoff at shared edges.
_SEAM_EPS = 1e-3  # Numerical coincidence of the two starts, not a sewing allowance.


class SeamProbe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pattern_name: str = Field(min_length=1, max_length=256)
    seam_uv_mm: tuple[Coord, Coord]
    end_uv_mm: tuple[Coord, Coord]


class _Hit(NamedTuple):
    s: float  # Signed distance along the requested segment
    node: int | tuple[int, int]  # Topological vertex or edge, never a rounded position
    point: tuple[float, float, float]


def _split_vertex(links):
    """Two material islands touching at just one vertex cannot carry a single trace."""
    graph = defaultdict(list)
    for a, b in links:
        graph[a].append(b)
        graph[b].append(a)
    todo = [links[0][0]]
    while todo:
        current = todo.pop()
        todo.extend(graph.pop(current, ()))
    return bool(graph)


def _contacts(projected, face, offset):
    """A touch at a vertex belongs to both incident edges but gives only one point."""
    hits, edges = {}, []
    along = None
    i, j, k = face
    for p, q in ((i, j), (j, k), (k, i)):
        # Canonical order gives the same interpolation on both sides of a shared edge.
        edge = (min(p, q), max(p, q))
        a, b = edge
        x0, y0 = projected[a]
        x1, y1 = projected[b]
        d0, d1 = y0 - offset, y1 - offset
        on0, on1 = abs(d0) <= _EPS, abs(d1) <= _EPS
        if on0 and on1:
            node = along = edge
            hits[a], hits[b] = x0, x1
        elif on0 or on1:
            node = a if on0 else b
            hits[node] = projected[node][0]
        elif (d0 < 0) != (d1 < 0):
            node = edge
            hits[node] = x0 + (x1 - x0) * (d0 / (d0 - d1))
        else:
            continue
        edges.append((edge, node, p < q))
    return hits, edges, along


def _trace(mesh, projected, faces, offset, length):
    """Intersect triangles exactly, keeping shared-edge bends separate from path turns."""
    spans = []
    normals = {}
    bends = defaultdict(list)
    links = defaultdict(list)
    for face in faces:
        hits, edges, along = _contacts(projected, face, offset)
        if not hits or max(hits.values()) < -_EPS or min(hits.values()) > length + _EPS:
            continue
        i, j, k = face
        x, y = projected[i]
        u, v = projected[j]
        r, t = projected[k]
        area = (u - x) * (t - y) - (v - y) * (r - x)
        a, b, c = mesh.xyz[i], mesh.xyz[j], mesh.xyz[k]
        n = cross(sub(b, a), sub(c, a))
        if abs(area) < 1e-10 or hypot(*n) < 1e-10:
            raise ValueError("Degenerate face in the sampled region.")
        if area < 0:
            n = tuple(-q for q in n)
        # Keep all incident hinges at a vertex, but count a shared collinear span once.
        for node in hits:
            if isinstance(node, int):
                links[node].append([v for v in face if v != node])
        duplicate = along in normals
        for edge, node, forward in edges:
            side = forward == (area > 0)
            if edge in normals:
                previous = normals[edge]
                if previous is None or previous[0] == side:
                    raise ValueError("Overlapping or nonmanifold material faces on trace.")
                m = previous[1]
                bends[node].append(degrees(atan2(hypot(*cross(m, n)), dot(m, n))))
                normals[edge] = None
            else:
                normals[edge] = (side, n)
        if duplicate or len(hits) < 2:
            continue
        if len(hits) != 2:
            raise ValueError("Ambiguous triangle contact. Move the trace slightly.")
        ends = []
        for node, s in sorted(hits.items(), key=lambda item: item[1]):
            if isinstance(node, int):
                point = mesh.xyz[node]
            else:
                p, q = node
                y0, y1 = projected[p][1], projected[q][1]
                point = blend(mesh.xyz[p], mesh.xyz[q], (offset - y0) / (y1 - y0))
            ends.append(_Hit(s, node, point))
        left, right = ends
        if min(length, right.s) - max(0, left.s) > _EPS:
            spans.append((left, right, along))

    runs = []
    prev = None
    for span in sorted(spans, key=lambda pair: pair[0].s):
        left, right, _ = span
        if prev and left.s < prev.s - _EPS:
            raise ValueError("Overlapping material triangles on trace. Isolate one sheet.")
        if (
            not prev
            or left.node != prev.node
            or left.s > prev.s + _EPS
            or (isinstance(left.node, int) and _split_vertex(links[left.node]))
        ):
            runs.append([])
        runs[-1].append(span)
        prev = right
    return runs, bends


def _chord_gap(p, a, b):
    direction = sub(b, a)
    square = dot(direction, direction)
    if not square:
        return dist(a, p)
    fraction = dot(sub(p, a), direction) / square
    return dist(p, blend(a, b, max(0, min(1, fraction))))


def _measure_run(run, bends, uv, length, end_span, quarters):
    lo, hi = max(0, run[0][0].s), min(length, run[-1][1].s)
    available = hi - lo
    if end_span is not None:
        lo = max(lo, hi - end_span)
    points = []
    hinges = []
    stations = []
    for a, b, along in run:
        if b.s <= lo or a.s >= hi:
            continue
        start, end = max(lo, a.s), min(hi, b.s)
        x = blend(a.point, b.point, (start - a.s) / (b.s - a.s))
        y = blend(a.point, b.point, (end - a.s) / (b.s - a.s))
        if not points:
            points.append(x)
        points.append(y)
        if quarters:
            # Interpolate in material distance, independent of edge tessellation or stretch.
            while len(stations) < 3:
                t = lo + (hi - lo) * (len(stations) + 1) / 4
                if t > end:
                    break
                stations.append(blend(a.point, b.point, (t - a.s) / (b.s - a.s)))
        # Count each touched hinge once, excluding point contacts at the two ends.
        if start > lo + _EPS:
            hinges.extend((angle, start, x) for angle in bends.get(a.node, ()))
        if along is not None:
            hinges.extend(
                (angle, (start + end) / 2, blend(x, y, 0.5)) for angle in bends.get(along, ())
            )
    path = sum(dist(p, q) for p, q in zip(points[:-1], points[1:], strict=True))
    chord = dist(points[0], points[-1])
    peak = max(hinges, default=None)
    result = dict(
        start_uv_mm=uv(lo),
        end_uv_mm=uv(hi),
        start_world_mm=points[0],
        end_world_mm=points[-1],
        available_mm=available,
        truncated=end_span is not None and available < end_span - _EPS,
        material_length_mm=hi - lo,
        path_3d_mm=path,
        chord_3d_mm=chord,
        chord_to_path=min(1.0, chord / path) if path else None,
        path_to_material=path / (hi - lo),
        max_chord_gap_mm=max(_chord_gap(p, points[0], points[-1]) for p in points),
        interior_hinges=len(hinges),
        max_bend_deg=peak[0] if peak else None,
        bend_uv_mm=uv(peak[1]) if peak else None,
        bend_world_mm=peak[2] if peak else None,
    )
    if quarters:
        result["stations_world_mm"] = [points[0], *stations, points[-1]]
    return result


def _summary(samples, end_span):
    """Compare equal windows. Never leap over a missing or clipped neighboring probe."""
    rows = []
    ordered = sorted(samples, key=lambda s: s["offset_mm"])
    for sample in ordered:
        row = []
        for index, run in enumerate(sample["runs"]):
            if run["truncated"] or (end_span is None and not sample["continuous"]):
                continue
            row.append(
                dict(
                    offset_mm=sample["offset_mm"],
                    run_index=index,
                    chord_to_path=run["chord_to_path"],
                    max_bend_deg=run["max_bend_deg"],
                )
            )
        rows.append(row)

    def extreme(metric, choose):
        candidates = (
            (item[metric], i, item)
            for i, row in enumerate(rows)
            for item in row
            if item[metric] is not None
        )
        winner = choose(candidates, key=lambda c: c[0], default=None)
        if not winner:
            return None, None
        value, i, item = winner
        neighbors = [other for j in (i - 1, i + 1) if 0 <= j < len(rows) for other in rows[j]]
        run = ordered[i]["runs"][item["run_index"]]
        return value, dict(
            **item,
            material_length_mm=run["material_length_mm"],
            path_3d_mm=run["path_3d_mm"],
            chord_3d_mm=run["chord_3d_mm"],
            start_uv_mm=run["start_uv_mm"],
            end_uv_mm=run["end_uv_mm"],
            bend_uv_mm=run["bend_uv_mm"],
            bend_world_mm=run["bend_world_mm"],
            neighbors=neighbors,
        )

    ratio, tightest = extreme("chord_to_path", min)
    angle, sharpest = extreme("max_bend_deg", max)
    return dict(
        complete_runs=sum(len(row) for row in rows),
        complete_offsets=sum(bool(row) for row in rows),
        min_chord_to_path=ratio,
        max_bend_deg=angle,
        tightest=tightest,
        sharpest=sharpest,
    )


def _coord(value):
    return type(value) in (int, float) and -100000 <= value <= 100000


def sample_panel_folds(
    mesh, start_uv_mm, end_uv_mm, offsets_mm=None, end_span_mm=None, *, quarters=False
):
    """Offset to the left in material space. Clip independently at every material boundary."""
    offsets = [0] if offsets_mm is None else offsets_mm
    for point in (start_uv_mm, end_uv_mm):
        if len(point) != 2 or not all(map(_coord, point)):
            raise ValueError("Provide two finite material coordinates per endpoint.")
    if (
        not 1 <= len(offsets) <= 64
        or not all(map(_coord, offsets))
        or len(set(offsets)) != len(offsets)
    ):
        raise ValueError("Provide 1..64 distinct finite offsets in mm.")
    if end_span_mm is not None and (not _coord(end_span_mm) or end_span_mm <= _EPS):
        raise ValueError("Supply a positive end_span_mm.")
    length = dist(start_uv_mm, end_uv_mm)
    if length <= _EPS:
        raise ValueError("The probe must have distinct endpoints.")
    (left, right), (bottom, _) = bounds(mesh.uv)
    origin = ((left + right) / 2, bottom)
    u, v = start_uv_mm
    x, y = origin[0] + u, origin[1] + v
    c, s = (end_uv_mm[0] - u) / length, (end_uv_mm[1] - v) / length
    projected = [((a - x) * c + (b - y) * s, (b - y) * c - (a - x) * s) for a, b in mesh.uv]
    ordered = sorted(offsets)
    candidates = {offset: [] for offset in offsets}
    budget = 200000
    for face in mesh.faces:
        (s0, t0), (s1, t1), (s2, t2) = (projected[i] for i in face)
        if min(s0, s1, s2) > length + _EPS or max(s0, s1, s2) < -_EPS:
            continue
        low = bisect_left(ordered, min(t0, t1, t2) - _EPS)
        high = bisect_right(ordered, max(t0, t1, t2) + _EPS)
        budget -= high - low
        if budget < 0:
            raise ValueError("Reduce the number or length of traces on this dense mesh.")
        for offset in ordered[low:high]:
            candidates[offset].append(face)

    samples = []
    remaining = 128
    for offset, faces in candidates.items():
        if len(faces) > 50000:
            raise ValueError("Shorten the probe on this dense mesh.")

        def uv(t, offset=offset):
            return u + c * t - s * offset, v + s * t + c * offset

        groups, bends = _trace(mesh, projected, faces, offset, length)
        remaining -= len(groups)
        if remaining < 0:
            raise ValueError("Too many discontinuities. Shorten the trace or reduce offsets.")
        runs = [_measure_run(group, bends, uv, length, end_span_mm, quarters) for group in groups]
        covered = sum(run["available_mm"] for run in runs)
        samples.append(
            dict(
                offset_mm=offset,
                coverage=min(1.0, covered / length),
                continuous=len(runs) == 1 and covered >= length - _EPS,
                runs=runs,
            )
        )
    return dict(
        origin_material_mm=origin,
        requested_length_mm=length,
        end_span_mm=end_span_mm,
        summary=_summary(samples, end_span_mm),
        samples=samples,
        note=(
            "Coverage and continuity precede end trimming. Each run is measured separately. "
            "Summary includes full end spans or uninterrupted full probes when no span is set. "
            "Neighbors are complete runs at immediately adjacent requested offsets, not matched "
            "across gaps. A low chord-to-path ratio alone does not indicate a defect. "
            "Bend is the unsigned angle between adjacent face normals at an interior contact, "
            "including edges incident at a vertex or followed along the trace. Flat is 0. "
            "Compare like material spans and mesh densities. Short chords or sharp hinges can "
            "also be intentional. Check neighboring traces, designed folds and released views."
        ),
    )


def _project_index(policy, source_path):
    path = policy.project_path("project.open", source_path)
    try:
        _, pac = _parts(_read_project(path))
        return _index(pac)
    except _NATIVE_ERRORS as exc:
        raise ValueError("Unsupported or damaged native project.") from exc


def _read_panel(entries, pattern_name):
    try:
        panel = _lookup(entries, pattern_name)
        return _Mesh.read(panel), _state(panel)
    except _NATIVE_ERRORS as exc:
        raise ValueError("Unsupported or damaged native project.") from exc


def measure_panel_folds(
    policy, source_path, pattern_name, start_uv_mm, end_uv_mm, offsets_mm=None, end_span_mm=None
):
    mesh, state = _read_panel(_project_index(policy, source_path), pattern_name)
    report = sample_panel_folds(mesh, start_uv_mm, end_uv_mm, offsets_mm, end_span_mm)
    return dict(pattern_name=pattern_name, **state, **mesh.report(), **report)


def _seam_side(mesh, probe):
    panel = sample_panel_folds(mesh, probe.seam_uv_mm, probe.end_uv_mm, quarters=True)
    sample = panel["samples"][0]
    run = sample["runs"][0] if sample["runs"] else None
    # Never move a proposed seam point onto the next island of material.
    if run and dist(run["start_uv_mm"], probe.seam_uv_mm) > _EPS:
        run = None
    return dict(
        **probe.model_dump(),
        continuous=sample["continuous"],
        run_count=len(sample["runs"]),
        coverage=sample["coverage"],
        run=run,
        projection=None,
    )


def _projection(run, opposite):
    points = run["stations_world_mm"]
    length = hypot(*opposite)
    reference = tuple(-q / length for q in opposite)
    values = []
    for p, q in zip(points[:-1], points[1:], strict=True):
        step = sub(q, p)
        norm = hypot(*step)
        value = dot(step, reference) / norm if norm > _EPS else None
        values.append(max(-1.0, min(1.0, value)) if value is not None else None)
    return dict(step_material_mm=run["material_length_mm"] / 4, values=values)


def _seam_reading(a, b, confirmed_pair):
    runs = a["run"], b["run"]
    gap = dist(*(run["start_world_mm"] for run in runs)) if all(runs) else None
    result = dict(
        side_a=a,
        side_b=b,
        confirmed_pair=confirmed_pair,
        seam_gap_mm=gap,
        coincidence_tolerance_mm=_SEAM_EPS,
        opening_deg=None,
        chord_3d_mm=None,
        path_3d_mm=None,
        chord_to_path=None,
        note=(
            "Correspondence is supplied by the caller. Coincidence does not prove sewing. "
            "Each side shows only the run starting at the seam. Shorten or redirect an "
            "interrupted probe instead of spanning cutouts or dart legs. "
            "Compare transverse probes of similar depth. Opening is the unsigned angle between "
            "inward chords (opposed is 180 degrees). The combined chord aligns their origins. "
            "Each projection follows four equal material steps from the seam. Values are unit "
            "step directions dotted with the opposite panel's full tip-to-seam direction. "
            "Negative means moving back along that reference. Null means a collapsed step. "
            "Check adjacent pairs, several depths, intended rolls and released views. These "
            "readings cannot determine the fold side or establish a defect."
        ),
    )
    if gap is None:
        return dict(result, status="missing_seam_start")
    if not confirmed_pair:
        return dict(result, status="unconfirmed_pair")
    if gap > _SEAM_EPS:
        return dict(result, status="separated_starts")
    if not a["continuous"] or not b["continuous"]:
        return dict(result, status="incomplete_probe")
    u, v = (sub(run["end_world_mm"], run["start_world_mm"]) for run in runs)
    if min(hypot(*u), hypot(*v)) <= _SEAM_EPS:
        return dict(result, status="undefined_direction")
    path = sum(run["path_3d_mm"] for run in runs)
    chord = dist(u, v)
    result.update(
        status="measured",
        side_a=dict(a, projection=_projection(a["run"], v)),
        side_b=dict(b, projection=_projection(b["run"], u)),
        opening_deg=degrees(atan2(hypot(*cross(u, v)), dot(u, v))),
        chord_3d_mm=chord,
        path_3d_mm=path,
        chord_to_path=min(1.0, chord / path),
    )
    return result


def measure_seam_folds(policy, source_path, side_a, side_b, confirmed_pair=False):
    """Compare two explicit rays on different panels from one saved snapshot."""
    a, b = SeamProbe.model_validate(side_a), SeamProbe.model_validate(side_b)
    if a.pattern_name == b.pattern_name or type(confirmed_pair) is not bool:
        raise ValueError("Supply distinct panel names and a boolean confirmed_pair.")
    entries = _project_index(policy, source_path)

    def side(probe):
        mesh, state = _read_panel(entries, probe.pattern_name)
        return _seam_side(mesh, probe) | state

    return _seam_reading(side(a), side(b), confirmed_pair)
