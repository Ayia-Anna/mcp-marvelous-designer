"""Measured neck supports, mirrored turnovers and a separate back facing."""

from math import ceil, cos, pi, sin, sqrt

from ..geometry_validator import estimate_arc_length
from .draft import Draft, Piece


def partition(d: Draft, m: dict) -> None:
    """Make centre neck points sewable after any dart or panel transformations."""
    mode = m["neck_partition"]
    if mode == "whole":
        if m["front_neck_shape"] == "v":
            raise ValueError("Use neck_partition=front or both for a V neckline.")
        return
    for role in ("Front", "Back") if mode == "both" else ("Front",):
        piece = d.pieces[role]
        edges = {}
        for label, points in piece.edges.items():
            if label == "neck":
                mid = len(points) // 2
                edges["neck_r"], edges["neck_l"] = points[:mid], points[mid:]
                if role == "Front" and m["front_neck_shape"] == "v":
                    edges["neck_r"], edges["neck_l"] = [points[mid - 1]], [points[-1]]
            else:
                edges[label] = points
        piece.edges = edges
        # The centre is now a corner, so remeasure the two independent splines.
        d.metrics[role.lower() + "_neck"] = piece.length("neck_r") + piece.length("neck_l")


def turnover(d: Draft, m: dict) -> None:
    """Draft an open-front sector. Extend the tips without changing the neck."""
    split = m["collar_layout"] == "split"
    front, back = m["front_neck"], m["back_neck"]
    half = (front + back) / 2
    roll, fall = m["roll_depth"], m["fall_depth"]
    depth, point = roll + fall, m["point_extension"]
    flare = m["collar_flare"]
    if flare > 2.6 * depth:
        raise ValueError("Reduce collar_flare to at most 2.6 times the total collar depth.")
    if point > min(1.5 * depth, front / 2):
        raise ValueError("Reduce point_extension relative to the front half arc and collar depth.")
    # For concentric arcs, the extra perimeter is swept angle times depth.
    curvature = flare / (2 * half * depth)

    def xy(s, h):
        angle = s * curvature
        x, y = s, 0.0
        if curvature:
            x = sin(angle) / curvature
            y = -2 * sin(angle / 2) ** 2 / curvature
        return x + h * (sin(angle) + point * s / (depth * half)), y + h * cos(angle)

    def arc(start, end, h=0):
        if not curvature:
            return [xy(start, h), xy(end, h)]
        span = abs(end - start)
        # Roll guides use straight segments. Bound the chord error well below
        # the distance to either edge even on a long, narrow custom collar.
        steps = max(
            4, ceil(span * curvature / 0.1), ceil(span * sqrt(curvature / (2 * min(roll, fall))))
        )
        return [xy(start + (end - start) * i / steps, h) for i in range(steps + 1)]

    def panel(name, sections, left, right):
        start, end = sections[0][1], sections[-1][2]
        p = Piece(name, xy(start, 0))
        for label, a, b in sections:
            p.edge(label, *arc(a, b)[1:])
        p.edge(right, xy(end, depth))
        p.edge("outer", *arc(end, start, depth)[1:])
        p.edge(left, p.start)
        # Keep guide ends just inside the perimeter. The two layers are joined
        # along the boundary only, never by a chord across the curved roll.
        inset = min(2, (end - start) * 0.02)
        p.guide("roll", *arc(start + inset, end - inset, roll))
        return p

    mid = back / 2
    if split:
        left = panel(
            "CollarLeft",
            [("neck_front", -half, -mid), ("neck_back", -mid, 0)],
            "tip",
            "center_back",
        )
        panels = [left, left.mirror("CollarRight")]
        d.finishing.append(
            "Keep the two centre-back ends separate. Use neck_partition=both on the body. "
            "Match CollarLeft to Front.neck_r and Back.neck_l, CollarRight to the opposite pair."
        )
    else:
        panels = [
            panel(
                "Collar",
                [
                    ("neck_front_l", -half, -mid),
                    ("neck_back", -mid, mid),
                    ("neck_front_r", mid, half),
                ],
                "tip_l",
                "tip_r",
            )
        ]
        d.finishing.append(
            "Use neck_partition=front on the body. Match neck_front_l to Front.neck_r, "
            "neck_back to Back.neck and neck_front_r to Front.neck_l."
        )

    for face in panels:
        lining = face.mirror(face.name + "Facing")
        d.add(face, lining)
        for label in face.edges:
            if not label.startswith("neck_"):
                d.sew(face.name, label, lining.name, label)
        d.guide_angles[face.name] = {"roll": m["roll_angle"]}
        d.guide_angles[lining.name] = {"roll": 360 - m["roll_angle"]}
    d.outer_groups.append([p.name for p in panels])
    for zone in ("front", "back"):
        d.metrics[zone + "_neck"] = sum(
            p.length(k) for p in panels for k in p.edges if k.startswith("neck_" + zone)
        )
    d.metrics["outer_length"] = sum(p.length("outer") for p in panels)
    d.finishing.extend(
        [
            "Attach only the non-Facing neck edges to the body, start_to_end. Match shoulders first. "
            "Settle the supported faces before adding the mirrored Facing pieces underneath.",
            "Start tip and outer return seams near 15 degrees in regular mode. Verify normals. "
            "Roll guides are unsewn and angles are suggestions only. Inspect before sealing the free "
            "Facing neck to the supported layer, without a second body attachment.",
        ]
    )


def back_facing(d: Draft, m: dict) -> None:
    """Recover the back block's half width from its measured, unsplit seam."""
    target, depth = m["back_neck"], m["back_neck_depth"]
    width, drop = m["facing_width"], m["shoulder_drop"]
    if drop >= width:
        raise ValueError("shoulder_drop must be smaller than the facing_width along the shoulder.")

    def curve(radius, height):
        return [(radius * cos(i * pi / 6), -height * sin(i * pi / 6)) for i in range(7)]

    lo, hi = 5.0, target / 2
    if estimate_arc_length(curve(lo, depth)) > target:
        raise ValueError("back_neck is too short for this back_neck_depth.")
    for _ in range(28):
        radius = (lo + hi) / 2
        if estimate_arc_length(curve(radius, depth)) < target:
            lo = radius
        else:
            hi = radius
    neck = curve(radius, depth)
    reach = radius + sqrt(width**2 - drop**2)
    outer = [(x, y - drop) for x, y in reversed(curve(reach, depth + width - drop))]
    piece = Piece("BackNeckFacing", neck[0])
    piece.edge("neck", *neck[1:])
    piece.edge("shoulder_l", outer[0])
    piece.edge("outer", *outer[1:])
    piece.edge("shoulder_r", piece.start)
    d.add(piece)
    d.metrics.update(back_neck=piece.length("neck"), neck_width=radius * 2)
    d.finishing.append(
        "Place inside the back. Match the full neck and shoulder ends to an available support. "
        "Check the measured curve against the actual body. If the collar already occupies the "
        "neck seam, finish to the facing return or plan a shared seam in MD. Leave outer free."
    )
