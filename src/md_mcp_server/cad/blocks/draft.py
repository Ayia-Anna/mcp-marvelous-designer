"""Named CCW edges. Only the final lowering step assigns MD edge numbers."""

from dataclasses import dataclass, field
from typing import Any

from ..geometry_validator import estimate_arc_length, validate_and_normalize_pattern

Point = tuple[float, float]


@dataclass
class Piece:
    name: str
    start: Point
    edges: dict[str, list[Point]] = field(default_factory=dict)

    guides: dict[str, tuple[Point, ...]] = field(default_factory=dict)

    def guide(self, label: str, a: Point, b: Point, *more: Point) -> None:
        path = (a, b, *more)
        if label in self.guides or any(p == q for p, q in zip(path, path[1:], strict=False)):
            raise ValueError(f"Invalid guide {self.name}.{label}")
        self.guides[label] = path

    def edge(self, label: str, *points: Point) -> None:
        if label in self.edges or not points:
            raise ValueError(f"Invalid edge {self.name}.{label}")
        self.edges[label] = list(points)

    def chain(self, label: str) -> list[Point]:
        i = list(self.edges).index(label)
        start = list(self.edges.values())[i - 1][-1] if i else self.start
        return [start, *self.edges[label]]

    def length(self, label: str) -> float:
        return estimate_arc_length(self.chain(label))

    def mirror(self, name: str) -> "Piece":
        # Reverse traversal as well as x to retain CCW and start-to-end seams.
        other = Piece(name, (-self.start[0], self.start[1]))
        for label in reversed(self.edges):
            other.edge(label, *[(-x, y) for x, y in self.chain(label)[-2::-1]])
        for label, path in self.guides.items():
            other.guide(label, *((-x, y) for x, y in path))
        return other

    def vertices(self) -> list[dict[str, Any]]:
        if list(self.edges.values())[-1][-1] != self.start:
            raise ValueError(f"Open contour: {self.name}")
        vertices = [
            dict(x=x, y=y, type=0 if i == 0 else 2)
            for label in self.edges
            for i, (x, y) in enumerate(self.chain(label)[:-1])
        ]
        validate_and_normalize_pattern(vertices, normalize_winding=False)
        return vertices


def _layout(sizes: list[tuple[float, float]]) -> list[Point]:
    """Try each column count, keeping piece order and centering the whole draft."""
    gap = max(80, 0.09 * max(max(size) for size in sizes))

    def candidate(cols):
        rows = [sizes[i : i + cols] for i in range(0, len(sizes), cols)]
        widths = [sum(w for w, _ in row) + gap * (len(row) - 1) for row in rows]
        heights = [max(h for _, h in row) for row in rows]
        width, height = max(widths), sum(heights) + gap * (len(rows) - 1)
        positions = []
        y = height / 2
        for row, rw, rh in zip(rows, widths, heights, strict=True):
            x = -rw / 2
            for w, h in row:
                positions.append((x, y - (rh + h) / 2))
                x += w + gap
            y -= rh + gap
        return max(width / 1.45, height), positions

    return min((candidate(n) for n in range(1, len(sizes) + 1)), key=lambda item: item[0])[1]


@dataclass
class Draft:
    pieces: dict[str, Piece] = field(default_factory=dict)
    joins: list[tuple[str, str, str, str, bool, bool]] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)

    components: dict[str, list[str]] = field(default_factory=dict)
    outer_groups: list[list[str]] = field(default_factory=list)
    # Explicit support edges where a second layer shares an existing seam.
    shared_supports: set[tuple[str, str]] = field(default_factory=set)
    pleat_plans: dict[str, dict] = field(default_factory=dict)
    guide_angles: dict[str, dict[str, int]] = field(default_factory=dict)
    finishing: list[str] = field(default_factory=list)

    def add(self, *pieces: Piece) -> None:
        for p in pieces:
            if p.name in self.pieces:
                raise ValueError(f"Duplicate piece {p.name}")
            self.pieces[p.name] = p

    def sew(
        self,
        a: str,
        edge_a: str,
        b: str,
        edge_b: str,
        *,
        gather: bool = False,
        overlay: bool = False,
    ) -> None:
        self.joins.append((a, edge_a, b, edge_b, gather, overlay))

    def lower(self, prefix: str) -> dict[str, Any]:
        """Pack unrotated bounding boxes on shelves and emit ordinary garment DSL."""
        patterns = []
        edge_ids = {}
        vertices = [p.vertices() for p in self.pieces.values()]
        boxes = []
        for points in vertices:
            xs = [pt["x"] for pt in points]
            ys = [pt["y"] for pt in points]
            boxes.append((min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)))
        positions = _layout([(w, h) for _, _, w, h in boxes])
        for p, points, box, (x, y) in zip(
            self.pieces.values(), vertices, boxes, positions, strict=True
        ):
            patterns.append(
                dict(
                    name=f"{prefix}_{p.name}",
                    ref=p.name,
                    points=points,
                    offset_2d_mm=[x - box[0], y - box[1]],
                )
            )
            if p.guides:
                # The bridge takes absolute 2D positions for internal lines.
                dx, dy = patterns[-1]["offset_2d_mm"]
                patterns[-1]["internal_shapes"] = [
                    dict(
                        closed=False,
                        points=[(round(px + dx, 4), round(py + dy, 4), 0) for px, py in line],
                    )
                    for line in p.guides.values()
                ]
            edge_ids[p.name] = {label: i for i, label in enumerate(p.edges)}
        seams = []
        used = set()
        shared = self.shared_supports.copy()
        for a, e, b, f, gather, overlay in self.joins:
            for key in ((a, e), (b, f)):
                if key in used:
                    if key not in shared:
                        raise ValueError(f"Repeated join on {key}")
                    shared.remove(key)
                used.add(key)
            la, lb = self.pieces[a].length(e), self.pieces[b].length(f)
            if not gather and abs(la - lb) > max(0.5, 0.02 * min(la, lb)):
                raise ValueError(
                    f"Seam mismatch {a}.{e} ({la:.1f} mm) / {b}.{f} ({lb:.1f} mm). Check proportions."
                )
            seams.append(
                dict(
                    pattern_a=a,
                    edge_a=edge_ids[a][e],
                    pattern_b=b,
                    edge_b=edge_ids[b][f],
                    pairing="start_to_start" if overlay else "start_to_end",
                    allow_gather_pleat=gather,
                )
            )
        return dict(
            patterns=patterns,
            seams=seams,
            edge_ids=edge_ids,
            guide_labels={p.name: list(p.guides) for p in self.pieces.values() if p.guides},
            finishing=self.finishing,
            components=self.components,
            outer_groups=self.outer_groups,
            pleat_plans=self.pleat_plans,
            metrics_mm={k: round(v, 3) for k, v in self.metrics.items()},
        )
