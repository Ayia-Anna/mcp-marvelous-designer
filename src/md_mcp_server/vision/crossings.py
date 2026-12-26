"""Bounded diagnostic for proper transverse intersections on exported thin surfaces."""

from collections import defaultdict
from itertools import product
from math import floor, isfinite, prod


def thin_mesh(path):
    if not 0 < path.stat().st_size <= 100_000_000:
        raise ValueError("Unexpected surface size.")
    verts = []
    triangles = []
    with path.open(encoding="utf8", errors="replace") as f:
        for line in f:
            if line.startswith("v "):
                p = tuple(map(float, line.split()[1:4]))
                if len(p) != 3 or not all(isfinite(x) for x in p) or len(verts) >= 300000:
                    raise ValueError("Invalid vertex or mesh too large for diagnostics.")
                verts.append(p)
            elif line.startswith("f "):
                ids = [int(s.split("/")[0]) - 1 for s in line.split()[1:]]
                if not 3 <= len(ids) <= 4 or min(ids) < 0 or max(ids) >= len(verts):
                    raise ValueError("Expected indexed triangles or quads.")
                for k in range(2, len(ids)):
                    if len(triangles) >= 300000:
                        raise ValueError("Reduce mesh resolution.")
                    ix = (ids[0], ids[k - 1], ids[k])
                    pts = tuple(verts[i] for i in ix)
                    axes = list(zip(*pts, strict=True))
                    box = tuple(min(a) for a in axes) + tuple(max(a) for a in axes)
                    triangles.append((ix, pts, box))
    if not triangles:
        raise ValueError("No triangles in exported surface.")
    return triangles


def sub(a, b):
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def cross(a, b):
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def piercing(a, b):
    # Barycentric segment vs triangle. Ignore endpoints, edges and coplanar contact.
    origin = b[0]
    e1, e2 = sub(b[1], origin), sub(b[2], origin)
    normal = cross(e1, e2)
    heights = [dot(sub(x, origin), normal) for x in a]
    eps = 1e-7
    for k in range(3):
        if heights[k] * heights[k - 1] >= 0:
            continue
        t = heights[k] / (heights[k] - heights[k - 1])
        if not eps < t < 1 - eps:
            continue
        d = sub(a[k - 1], a[k])
        p = cross(d, e2)
        det = dot(e1, p)
        if abs(det) < eps:
            continue
        s = sub(a[k], origin)
        u = dot(s, p) / det
        v = dot(d, cross(s, e1)) / det
        if u > eps and v > eps and u + v < 1 - eps:
            return [round(a[k][i] + t * d[i], 3) for i in range(3)]
    return None


def _cells(box):
    ranges = [
        range(floor(a / 14), floor(b / 14) + 1) for a, b in zip(box[:3], box[3:], strict=True)
    ]
    if prod(map(len, ranges)) > 4096:
        raise ValueError("Excessive triangle extent.")
    return product(*ranges)


def crossings(cloth, other=None):
    """Insert previous faces only when checking cloth against itself."""
    grid = defaultdict(list)
    candidates = 0
    entries = 0

    def insert(idx, box):
        nonlocal entries
        for cell in _cells(box):
            entries += 1
            if entries > 2_000_000 or len(grid[cell]) >= 4000:
                raise ValueError("Mesh density exceeds diagnostic budget.")
            grid[cell].append(idx)

    if other is not None:
        for i, (_, _, box) in enumerate(other):
            insert(i, box)
    count = 0
    examples = []
    pool = cloth if other is None else other
    for i, (ids, a, box) in enumerate(cloth):
        nearby = set()
        for cell in _cells(box):
            items = grid.get(cell, ())
            candidates += len(items)
            if candidates > 16000000:
                raise ValueError("Too many candidate intersections.")
            nearby.update(items)
        x, y, z, u, v, w = box
        for j in nearby:
            indices, b, bb = pool[j]
            if u < bb[0] or v < bb[1] or w < bb[2] or x > bb[3] or y > bb[4] or z > bb[5]:
                continue
            if other is None and any(k in indices for k in ids):
                continue
            p = piercing(a, b) or piercing(b, a)
            if p:
                count += 1
                if len(examples) < 12:
                    examples.append(p)
        if other is None:
            insert(i, box)
    return dict(triangle_pairs=count, examples_mm=examples)
