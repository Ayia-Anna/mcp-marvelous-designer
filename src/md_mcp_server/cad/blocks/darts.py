"""Cut-out darts with symmetric legs and measured net seam edges."""

from math import acos, atan, atan2, cos, hypot, sin

from .draft import Draft, Piece, Point


def dart_edges(tag: str, a: Point, tip: Point, b: Point, curve: float):
    """Bow both legs equally. Halfway supports keep the spline clear at the tip."""

    def leg(p, q):
        if not curve:
            return [tip]
        x = (p[0] + tip[0]) / 2 + curve * (q[0] - p[0])
        y = (p[1] + tip[1]) / 2 + curve * (q[1] - p[1])
        return [
            ((p[0] + x) / 2, (p[1] + y) / 2),
            (x, y),
            ((tip[0] + x) / 2, (tip[1] + y) / 2),
            tip,
        ]

    return {tag + "_a": leg(a, b), tag + "_b": [*reversed(leg(b, a)[:-1]), b]}


def waist_edge(
    d: Draft, p: Piece, half_flat: float, y: float, inward: int, m: dict, clearance: float
):
    """inward=+1 at a bodice bottom, -1 at a skirt top (CCW traversal)."""
    width = m.get("dart_intake", 0)
    if not width:
        p.edge("waist", (inward * half_flat, y))
        return
    reach = m["front_dart_length" if p.name.endswith("Front") else "back_dart_length"]
    distance = m["dart_spacing"] / 2
    if not 5 <= width < min(2 * distance - 10, 2 * (half_flat - distance - 10)):
        raise ValueError(
            "Check dart_intake and dart_spacing. Keep the dart legs clear of centre and sides."
        )
    transferring = (
        p.name == "Front" and m.get("shaping") == "side_bust" and m.get("transfer_ratio", 1)
    )
    if not transferring and not 2 * width <= reach <= clearance - 10:
        raise ValueError(
            "Dart length must be at least twice the intake and stop before hip or armhole level."
        )
    for index, x in enumerate((-inward * distance, inward * distance)):
        tag = "dart_l" if x < 0 else "dart_r"
        a, b = (x - inward * width / 2, y), (x + inward * width / 2, y)
        p.edge("waist_outer" if not index else "waist_center", a)
        p.edges.update(dart_edges(tag, a, (x, y + inward * reach), b, m.get("dart_curve", 0)))
        d.sew(p.name, tag + "_a", p.name, tag + "_b")
    p.edge("waist_end", (inward * half_flat, y))
    d.metrics[p.name + "_flat_waist"] = 2 * half_flat
    d.metrics[p.name + "_closed_waist"] = 2 * (half_flat - width)
    d.finishing.append(f"Inspect {p.name} dart tips and true the closed waist before cutting.")


def shoulder_darts(d: Draft, m: dict):
    """Open the back shoulder while preserving its sewn length and the whole arm curve."""
    width, depth = m["back_shoulder_intake"], m["back_shoulder_length"]
    front, back = d.pieces["Front"], d.pieces["Back"]
    arm = back.chain("arm_r")
    under, shoulder = arm[0], arm[-1]
    neck = back.edges["shoulder_r"][-1]
    length = back.length("shoulder_r")
    inner = length * m["back_shoulder_position"]
    outer = length - inner
    if width < 3 or not 2 * width <= depth < m["armhole_depth"] - 10 or min(inner, outer) < width:
        raise ValueError(
            "Keep the shoulder dart clear of neck, armhole and underarm. Check intake, length and position."
        )

    # Work in the closed shoulder frame. Swing its outer section away from
    # the neck about the dart tip, then align the opened tip with the armhole.
    half_angle = atan(width / (2 * depth))
    mouth = (inner + width * cos(half_angle), -width * sin(half_angle))
    end = (mouth[0] + outer * cos(2 * half_angle), mouth[1] - outer * sin(2 * half_angle))
    dx, dy = under[0] - neck[0], under[1] - neck[1]
    diagonal, opened = hypot(dx, dy), hypot(*end)
    chord = hypot(shoulder[0] - under[0], shoulder[1] - under[1])
    cosine = (diagonal**2 + opened**2 - chord**2) / (2 * diagonal * opened)
    if not -1 < cosine < 1:
        raise ValueError("Shoulder dart cannot preserve this armhole. Reduce intake.")
    angle = atan2(dy, dx) + acos(cosine) - atan2(end[1], end[0])
    c, s = cos(angle), sin(angle)

    def placed(x, y):
        return neck[0] + x * c - y * s, neck[1] + x * s + y * c

    near, far = placed(inner, 0), placed(*mouth)
    apex = placed(inner, -hypot(depth, width / 2))
    new = placed(*end)
    if new[0] >= under[0] - 3 or apex[1] <= under[1] + 5:
        raise ValueError("Back shoulder dart crowds the armhole. Reduce intake or depth.")
    # Rigid motion around the underarm keeps each curve span intact.
    delta = atan2(new[1] - under[1], new[0] - under[0]) - atan2(
        shoulder[1] - under[1], shoulder[0] - under[0]
    )
    ca, sa = cos(delta), sin(delta)

    def rotated(x, y):
        x, y = x - under[0], y - under[1]
        return under[0] + ca * x - sa * y, under[1] + sa * x + ca * y

    def mirror(p):
        return -p[0], p[1]

    turned = [rotated(*p) for p in arm]
    back.edges["arm_r"] = turned[1:]
    back.edges["arm_l"] = [mirror(p) for p in turned[-2::-1]]
    curve = m["dart_curve"]
    shoulder_pair = front.chain("shoulder_r")
    split = tuple(
        b + (a - b) * m["back_shoulder_position"] for a, b in zip(*shoulder_pair, strict=True)
    )
    for piece in (front, back):
        edges = {}
        for label, points in piece.edges.items():
            if label == "shoulder_r":
                edges["shoulder_outer_r"] = [far if piece is back else split]
                if piece is back:
                    edges.update(dart_edges("shoulder_dart_r", far, apex, near, curve))
                edges["shoulder_inner_r"] = points
            elif label == "shoulder_l":
                edges["shoulder_inner_l"] = [mirror(near if piece is back else split)]
                if piece is back:
                    edges.update(
                        dart_edges(
                            "shoulder_dart_l", mirror(near), mirror(apex), mirror(far), curve
                        )
                    )
                edges["shoulder_outer_l"] = [mirror(new)] if piece is back else points
            else:
                edges[label] = points
        piece.edges = edges
    d.joins = [j for j in d.joins if j[1] not in ("shoulder_l", "shoulder_r")]
    for a, b in (("r", "l"), ("l", "r")):
        d.sew("Back", f"shoulder_dart_{a}_a", "Back", f"shoulder_dart_{a}_b")
        for part in ("inner", "outer"):
            d.sew("Front", f"shoulder_{part}_{a}", "Back", f"shoulder_{part}_{b}")
    d.metrics.update(back_shoulder_intake=width, closed_shoulder=length)
    d.finishing.append(
        "Close back shoulder darts, match inner and outer shoulder segments and inspect the armhole."
    )
