"""Local, marker-free vertex clearance against an outward-wound OBJ in mm."""

from math import dist, hypot, sqrt
from pathlib import Path

from ..vision.crossings import cross, dot, sub, thin_mesh

_TOLERANCE_MM = 0.001
_MAX_VISITS = 32_000_000


def _scale(v, t):
    return v[0] * t, v[1] * t, v[2] * t


def _add(a, b):
    return a[0] + b[0], a[1] + b[1], a[2] + b[2]


def _offset(point, a, b, c, ab, ac, normal):
    """Vector from the closest point of a *finite* triangle to the query."""
    ap = sub(point, a)
    d1, d2 = dot(ab, ap), dot(ac, ap)
    if d1 <= 0 and d2 <= 0:
        return ap
    bp = sub(point, b)
    d3, d4 = dot(ab, bp), dot(ac, bp)
    if d3 >= 0 and d4 <= d3:
        return bp
    if d1 >= 0 >= d3 and d1 > d3 and d1 * d4 <= d3 * d2:
        return sub(ap, _scale(ab, d1 / (d1 - d3)))
    cp = sub(point, c)
    d5, d6 = dot(ab, cp), dot(ac, cp)
    if d6 >= 0 and d5 <= d6:
        return cp
    if d2 >= 0 >= d6 and d2 > d6 and d5 * d2 <= d1 * d6:
        return sub(ap, _scale(ac, d2 / (d2 - d6)))
    u, v = d4 - d3, d5 - d6
    if u >= 0 and v >= 0 and u + v > 0 and d3 * d6 <= d5 * d4:
        return sub(bp, _scale(sub(c, b), u / (u + v)))
    return _scale(normal, dot(normal, ap))


def _box_distance2(point, box):
    x, y, z = point
    a, b, c, d, e, f = box
    dx = a - x if x < a else x - d if x > d else 0
    dy = b - y if y < b else y - e if y > e else 0
    dz = c - z if z < c else z - f if z > f else 0
    return dx * dx + dy * dy + dz * dz


def _tree(faces):
    """Balanced AABB tree. Retain full boxes even for very long triangles."""
    box = list(faces[0][0])
    for bounds, _ in faces:
        for k in range(3):
            if bounds[k] < box[k]:
                box[k] = bounds[k]
            if bounds[k + 3] > box[k + 3]:
                box[k + 3] = bounds[k + 3]
    if len(faces) <= 6:
        return box, faces, None, None
    axis = max(range(3), key=lambda k: box[k + 3] - box[k])
    faces.sort(key=lambda f: f[0][axis] + f[0][axis + 3])
    mid = len(faces) // 2
    return box, None, _tree(faces[:mid]), _tree(faces[mid:])


def _nearest(root, point):
    best = float("inf")
    stack = [(0.0, root)]
    visits = 0
    while stack:
        lower, (_, leaf, left, right) = stack.pop()
        if lower >= best:
            continue
        visits += 1
        if leaf:
            visits += len(leaf)
            for box, face in leaf:
                if _box_distance2(point, box) >= best:
                    continue
                offset = _offset(point, *face)
                d2 = dot(offset, offset)
                if d2 < best:
                    best, delta, normal = d2, offset, face[-1]
            continue
        a, b = _box_distance2(point, left[0]), _box_distance2(point, right[0])
        if a > b:
            a, b, left, right = b, a, right, left
        if b < best:
            stack.append((b, right))
        if a < best:
            stack.append((a, left))

    # Winding supplies the sign. At an edge the shortest escape can be
    # oblique to the nearest face. Exact contact uses the normal directly.
    signed = sqrt(best) if dot(delta, normal) >= 0 else -sqrt(best)
    if abs(signed) > 1e-8:
        normal = _scale(delta, 1 / signed)
    return signed, normal, visits


def _adjacency(points, triangles):
    links = [{} for _ in points]
    for face in triangles:
        if (
            not isinstance(face, (tuple, list))
            or len(face) != 3
            or any(type(i) is not int or not 0 <= i < len(points) for i in face)
            or len(set(face)) != 3
        ):
            raise ValueError("Invalid cloth mesh triangle.")
        for k, i in enumerate(face):
            j = face[k - 1]
            links[i][j] = links[j][i] = 1 / max(dist(points[i], points[j]), 1e-4)
    return links


def _spread(push, links, samples):
    """Diffuse only displacements along cloth edges, never across disconnected folds."""
    for _ in range(4):
        next_push = push.copy()
        for i in {j for k in push for j in links[k]}:
            x = y = z = weight = 0.0
            for j, w in links[i].items():
                weight += w
                if j in push:
                    u, v, t = push[j]
                    x += u * w
                    y += v * w
                    z += t * w
            offset = _scale((x, y, z), 0.9 / weight)
            # A smoothing step must retain the direct outward correction.
            normal = samples[i][1]
            if dot(offset, normal) > dot(push.get(i, (0, 0, 0)), normal) + _TOLERANCE_MM:
                next_push[i] = offset
        push = next_push
    return push


class ClearanceSurface:
    """Reusable nearest-surface index. Sign assumes locally consistent outward winding."""

    def __init__(self, root):
        self._root = root

    @classmethod
    def from_obj(cls, path):
        faces = []
        for _, (a, b, c), box in thin_mesh(Path(path)):
            if not all(abs(x) <= 1e8 for x in box):
                raise ValueError("Unexpected surface coordinates in mm.")
            ab, ac = sub(b, a), sub(c, a)
            n = cross(ab, ac)
            length = hypot(*n)
            if length > 1e-9:
                faces.append((box, (a, b, c, ab, ac, _scale(n, 1 / length))))
        if not faces:
            raise ValueError("No usable oriented triangles in surface.")
        return cls(_tree(faces))

    def clear(self, points, triangles, clearance_mm, max_push_mm):
        """Return adjusted positions and a local vertex diagnostic, not collision proof."""
        if any(
            type(d) not in (int, float) or not 0 <= d <= 1e6 for d in (clearance_mm, max_push_mm)
        ):
            raise ValueError("Use finite nonnegative clearance and push distances in mm.")
        if (
            not isinstance(points, (list, tuple))
            or not 0 < len(points) <= 300_000
            or not isinstance(triangles, (list, tuple))
            or len(triangles) > 600_000
        ):
            raise ValueError("Unexpected cloth mesh size.")
        if any(
            not isinstance(p, (list, tuple))
            or len(p) != 3
            or any(type(c) not in (int, float) or not abs(c) <= 1e8 for c in p)
            for p in points
        ):
            raise ValueError("Invalid cloth coordinates.")
        links = _adjacency(points, triangles)
        result = [tuple(p) for p in points]
        samples = [None] * len(points)
        changed = range(len(points))
        visits = 0
        iterations = 0
        while True:
            for i in changed:
                gap, direction, work = _nearest(self._root, result[i])
                visits += work
                if visits > _MAX_VISITS:
                    raise ValueError("Surface query budget exceeded. Reduce mesh density.")
                samples[i] = gap, direction
            if not iterations:
                before = min(d for d, _ in samples)
            if iterations == 4 or not max_push_mm:
                break
            push = {
                i: _scale(n, min(max_push_mm, clearance_mm - d))
                for i, (d, n) in enumerate(samples)
                if clearance_mm - d > _TOLERANCE_MM
            }
            if not push:
                break
            changed = []
            for i, step in _spread(push, links, samples).items():
                delta = sub(_add(result[i], step), points[i])
                size = hypot(*delta)
                if size > max_push_mm:
                    delta = _scale(delta, max_push_mm / size)
                target = _add(points[i], delta)
                if dist(result[i], target) > 1e-8:
                    result[i] = target
                    changed.append(i)
            if not changed:
                break
            iterations += 1
        moves = [dist(p, q) for p, q in zip(points, result, strict=True)]
        return result, dict(
            min_before_mm=before,
            min_after_mm=min(d for d, _ in samples),
            max_displacement_mm=max(moves),
            moved_vertices=sum(d > 1e-8 for d in moves),
            remaining_vertices=sum(clearance_mm - d > _TOLERANCE_MM for d, _ in samples),
            iterations=iterations,
        )
