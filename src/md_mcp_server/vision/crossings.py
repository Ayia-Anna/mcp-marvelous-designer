"""Bounded diagnostic for proper transverse intersections on exported thin surfaces."""

from collections import defaultdict
from itertools import product
from math import dist, floor, isfinite, prod


def _obj_index(token, count):
    number = int(token.partition("/")[0])
    if not number or not -count <= number <= count:
        raise ValueError("OBJ vertex reference is zero or out of range.")
    return number - 1 if number > 0 else count + number


def _triangulate(ids, verts):
    """Fan convex contours. Clip ears in the dominant plane for small concave faces."""
    if len(ids) == 3:
        yield tuple(ids)
        return
    # Project perpendicular to the largest component of the polygon's area vector.
    normal = [0.0, 0.0, 0.0]
    origin = verts[ids[0]]
    for k in range(2, len(ids)):
        n = cross(sub(verts[ids[k - 1]], origin), sub(verts[ids[k]], origin))
        for axis in range(3):
            normal[axis] += n[axis]
    axis = max(range(3), key=lambda i: abs(normal[i]))
    if not normal[axis] or len(set(ids)) != len(ids):
        raise ValueError("Triangulate degenerate OBJ faces before inspecting.")
    u, v = (axis + 1) % 3, (axis + 2) % 3
    if normal[axis] < 0:
        u, v = v, u

    def turn(i, j, k):
        a, b, c = verts[i], verts[j], verts[k]
        return (b[u] - a[u]) * (c[v] - a[v]) - (c[u] - a[u]) * (b[v] - a[v])

    if all(turn(ids[i - 2], ids[i - 1], ids[i]) >= 0 for i in range(len(ids))):
        for k in range(2, len(ids)):
            yield ids[0], ids[k - 1], ids[k]
        return
    if len(ids) > 64:
        raise ValueError("Triangulate large concave OBJ faces before inspecting.")
    while len(ids) > 3:
        for i, b in enumerate(ids):
            a, c = ids[i - 1], ids[(i + 1) % len(ids)]
            if turn(a, b, c) <= 0:
                continue
            if any(
                turn(a, b, k) >= 0 and turn(b, c, k) >= 0 and turn(c, a, k) >= 0
                for k in ids
                if k not in (a, b, c)
            ):
                continue
            yield a, b, c
            del ids[i]
            break
        else:
            raise ValueError("Cannot triangulate this OBJ contour.")
    yield tuple(ids)


def _mesh_bounds(triangles):
    boxes = (item[2] for item in triangles)
    limits = list(next(boxes))
    for box in boxes:
        for k in range(3):
            if box[k] < limits[k]:
                limits[k] = box[k]
            if box[k + 3] > limits[k + 3]:
                limits[k + 3] = box[k + 3]
    return tuple(limits)


def _outside(box, bounds):
    x, y, z, u, v, w = box
    return (
        u < bounds[0]
        or v < bounds[1]
        or w < bounds[2]
        or x > bounds[3]
        or y > bounds[4]
        or z > bounds[5]
    )


def _outside_code(p, region):
    """One bit per slab boundary. A shared bit rejects a whole polygon."""
    x, y, z = p
    return (
        (x < region[0])
        | ((y < region[1]) << 1)
        | ((z < region[2]) << 2)
        | ((x > region[3]) << 3)
        | ((y > region[4]) << 4)
        | ((z > region[5]) << 5)
    )


def avatar_reader(cloth):
    """Keep bounds local to the read. No crop of the cloth used for self-intersections."""

    def read(path):
        if not cloth:
            return []
        return thin_mesh(path, region=_mesh_bounds(cloth))

    return read


def thin_mesh(path, *, region=None):
    if not 0 < path.stat().st_size <= (200_000_000 if region else 100_000_000):
        raise ValueError("Unexpected surface size.")
    verts = []
    codes = bytearray()
    triangles = []
    faces = 0
    vertex_limit = 1_500_000 if region else 300_000
    with path.open(encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            line = line.lstrip()
            if len(line) < 2 or line[0] not in "vf" or not line[1].isspace():
                continue
            fields = line.partition("#")[0].split(maxsplit=1026)
            if fields[0] == "v":
                p = tuple(map(float, fields[1:4]))
                if len(p) != 3 or not all(isfinite(x) for x in p) or len(verts) >= vertex_limit:
                    raise ValueError("Invalid vertex or mesh too large for diagnostics.")
                verts.append(p)
                if region is not None:
                    codes.append(_outside_code(p, region))
            else:
                if not 4 <= len(fields) <= 1025:
                    raise ValueError("Use OBJ faces with 3..1024 vertices.")
                ids = [_obj_index(s, len(verts)) for s in fields[1:]]
                faces += len(ids) - 2
                if faces > 3_000_000:
                    raise ValueError("Reduce mesh resolution.")
                if region is not None:
                    shared = codes[ids[0]]
                    for i in ids[1:]:
                        shared &= codes[i]
                    if shared:
                        continue
                for ix in _triangulate(ids, verts):
                    pts = tuple(verts[i] for i in ix)
                    axes = list(zip(*pts, strict=True))
                    box = tuple(min(a) for a in axes) + tuple(max(a) for a in axes)
                    if region is not None and _outside(box, region):
                        continue
                    if len(triangles) >= 300000:
                        raise ValueError("Reduce mesh resolution in the inspected region.")
                    triangles.append((ix, pts, box))
    if not faces:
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


_CELL_MM = 14
_MAX_CELLS_PER_FACE = 4096
_MAX_ENTRIES = 2_000_000


def _self_spacing(cloth):
    """Match the grid to small facets without exhausting the index on large ones."""
    if len(cloth) < 4096:
        return _CELL_MM
    # A coarse cell spans many folds on a fine mesh. Try a width of two typical
    # facet spans. The same closed boxes will still be indexed and queried.
    span = sum(max(u - x, v - y, w - z) for _, _, (x, y, z, u, v, w) in cloth)
    size = max(1, 2 * span / len(cloth))
    if size >= _CELL_MM:
        return _CELL_MM

    # Mixed resolutions can produce long faces. Fall back before allocating a
    # finer grid if its exact insertion count would exceed either existing cap.
    entries = 0
    for _, _, (x, y, z, u, v, w) in cloth:
        cells = (
            (floor(u / size) - floor(x / size) + 1)
            * (floor(v / size) - floor(y / size) + 1)
            * (floor(w / size) - floor(z / size) + 1)
        )
        entries += cells
        if cells > _MAX_CELLS_PER_FACE or entries > _MAX_ENTRIES:
            return _CELL_MM
    return size


def _cells(box, size=_CELL_MM):
    ranges = [
        range(floor(a / size), floor(b / size) + 1) for a, b in zip(box[:3], box[3:], strict=True)
    ]
    if prod(map(len, ranges)) > _MAX_CELLS_PER_FACE:
        raise ValueError("Excessive triangle extent.")
    return product(*ranges)


def _component_labels(cloth):
    """Connect faces through shared vertex indices, even via faces with no hits."""
    parent = {}

    def root(v):
        parent.setdefault(v, v)
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for (i, j, k), _, _ in cloth:
        a, b, c = root(i), root(j), root(k)
        # A reproducible label within this export, independent of face order.
        parent[a] = parent[b] = parent[c] = min(a, b, c)
    return {v: root(v) + 1 for v in parent}


class _Locations:
    """Keep exact witness bounds and a bounded, order-independent spatial sample."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.count = 0
        self.bounds = []
        self.cells = {}
        self.spacing = 1 / 1024  # Finer than the 0.001 mm rounding used by piercing.

    def add(self, point):
        self.count += 1
        if not self.bounds:
            self.bounds = [[x, x] for x in point]
        for x, limits in zip(point, self.bounds, strict=True):
            if x < limits[0]:
                limits[0] = x
            if x > limits[1]:
                limits[1] = x
        cell = tuple(floor(x / self.spacing) for x in point)
        if cell not in self.cells or point < self.cells[cell]:
            self.cells[cell] = point
        # Nested cells keep the same representative regardless of traversal.
        while len(self.cells) > self.capacity:
            previous = self.cells
            self.cells = {}
            self.spacing *= 2
            for (x, y, z), p in previous.items():
                key = (x // 2, y // 2, z // 2)
                if key not in self.cells or p < self.cells[key]:
                    self.cells[key] = p

    def examples(self, limit):
        # Farthest-first sampling keeps less dense, distant locations visible.
        remaining = sorted(self.cells.values())
        if not remaining:
            return []
        chosen = [remaining.pop(0)]
        while remaining and len(chosen) < limit:
            p = max(remaining, key=lambda x: min(dist(x, q) for q in chosen))
            remaining.remove(p)
            chosen.append(p)
        return chosen


_MAX_GROUPS = 4096


class _ClothHits:
    def __init__(self):
        self.labels = None
        self.within = 0
        self.groups = {}
        self.locations = _Locations(256)

    def add(self, cloth, i, j, point):
        if self.labels is None:
            self.labels = _component_labels(cloth)
        a, b = self.labels[i], self.labels[j]
        self.within += int(a == b)
        self.locations.add(point)
        if self.groups is None:
            return
        key = (a, b) if a <= b else (b, a)
        if key not in self.groups:
            if len(self.groups) >= _MAX_GROUPS:
                # Keep exact totals. Never present partial counts as the largest pairs.
                self.groups = None
                return
            self.groups[key] = _Locations(16)
        self.groups[key].add(point)

    def report(self):
        pairs = sorted((self.groups or {}).items(), key=lambda pair: (-pair[1].count, pair[0]))
        return dict(
            triangle_pairs=self.locations.count,
            examples_mm=self.locations.examples(12),
            within_component_pairs=self.within,
            between_component_pairs=self.locations.count - self.within,
            component_pairs_truncated=self.groups is None or len(pairs) > 8,
            component_pairs=[
                dict(
                    components=list(ids),
                    triangle_pairs=hits.count,
                    bounds_mm=hits.bounds,
                    examples_mm=hits.examples(3),
                )
                for ids, hits in pairs[:8]
            ],
        )


def crossings(cloth, other=None, *, components=False):
    """Optionally summarize cloth topology. Separate exports have unrelated index spaces."""
    summary = _ClothHits() if components and other is None else None
    if not cloth or (other is not None and not other):
        return summary.report() if summary else dict(triangle_pairs=0, examples_mm=[])
    # Avatar faces can be much larger than cloth faces and are streamed separately.
    spacing = _self_spacing(cloth) if other is None else _CELL_MM
    grid = defaultdict(list)
    work = 0
    entries = 0

    def insert(idx, box):
        nonlocal entries
        for cell in _cells(box, spacing):
            entries += 1
            if entries > _MAX_ENTRIES or len(grid[cell]) >= 4000:
                raise ValueError("Mesh density exceeds diagnostic budget.")
            grid[cell].append(idx)

    if other is not None:
        region = _mesh_bounds(cloth)
        for i, (_, _, box) in enumerate(cloth):
            insert(i, box)
    count = 0
    examples = []
    queries = cloth if other is None else other
    for i, (ids, a, box) in enumerate(queries):
        if other is not None:
            if _outside(box, region):
                continue
            box = tuple(max(box[k], region[k]) for k in range(3)) + tuple(
                min(box[k], region[k]) for k in range(3, 6)
            )
        nearby = set()
        for cell in _cells(box, spacing):
            items = grid.get(cell, ())
            # Avatar queries are streamed through the grid. Empty cells also
            # cost time when a sparse garment spans a large volume.
            work += 1 + len(items)
            if work > 16000000:
                raise ValueError("Too many candidate intersections.")
            nearby.update(items)
        for j in nearby:
            indices, b, bb = cloth[j]
            if _outside(box, bb):
                continue
            if other is None and any(k in indices for k in ids):
                continue
            # Choose the same witness when the OBJ face list is reordered.
            first, second = (b, a) if summary and indices[0] < ids[0] else (a, b)
            p = piercing(first, second) or piercing(second, first)
            if p:
                if summary:
                    summary.add(cloth, ids[0], indices[0], p)
                    continue
                count += 1
                if len(examples) < 12:
                    examples.append(p)
        if other is None:
            insert(i, box)
    return summary.report() if summary else dict(triangle_pairs=count, examples_mm=examples)
