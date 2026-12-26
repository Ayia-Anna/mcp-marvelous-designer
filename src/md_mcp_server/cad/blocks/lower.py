"""Waist-to-hip shaping and mirrored lower-body panels."""

from math import ceil

from .darts import waist_edge
from .draft import Draft, Piece, Point
from .home import rectangle


def _side_points(*knots: Point) -> list[Point]:
    """Limit vertical knot-spacing ratios so a long hem cannot double back near the hip."""
    spans = list(zip(knots, knots[1:], strict=False))
    step = min(q[1] - p[1] for p, q in spans)
    pts = [knots[0]]
    for (x, y), (u, v) in spans:
        n = ceil((v - y) / (2 * step))
        pts.extend((x + (u - x) * i / n, y + (v - y) * i / n) for i in range(1, n))
        pts.append((u, v))
    return pts


def widths(m):
    waist = (m["waist"] + m["waist_ease"]) / 4
    hip = (m["hip"] + m["hip_ease"]) / 4
    depth = m["hip_depth"]
    # Rear-only intake transfers half its value per quarter of the hip.
    side_change = hip - waist - m.get("dart_intake", 0) - m.get("back_dart_extra", 0) / 2
    if abs(side_change) > 0.65 * depth:
        raise ValueError("Waist-to-hip difference too large. Check hip_depth, darts and ease.")
    return waist, hip, depth


def _dress_waist(d: Draft, skirt: Piece, base: str, half: float, y: float):
    """Walk the closed bodice waist in reverse. Dart legs never support the skirt."""
    if base + "PanelL" in d.pieces:
        sections = [(name, "waist") for name in (base + "PanelL", base, base + "PanelR")]
    else:
        sections = [
            (base, edge)
            for edge in d.pieces[base].edges
            if edge.startswith("waist") and "dart" not in edge
        ]
    labels = ["waist"] if len(sections) == 1 else ["waist_r", "waist_center", "waist_l"]
    x = half
    joins = []
    for label, (role, edge) in zip(labels, reversed(sections), strict=True):
        x -= d.pieces[role].length(edge)
        skirt.edge(label, (x, y))
        joins.append((role, edge, skirt.name, label))
    if abs(x + half) > 0.01:
        raise ValueError("Closed waist sections do not match the skirt waist.")
    return joins


def skirt(d: Draft, m: dict) -> None:
    attached = "Front" in d.pieces
    waist_joins = []
    if attached:
        # The upper suppression ends at the waist. Preserve the original skirt profile.
        m = dict(m, dart_intake=0)
    waist, hip, depth = widths(m)
    extra = m.get("back_dart_extra", 0)
    length = m["skirt_length"]
    if hip - extra / 2 <= 10:
        raise ValueError("Check back_dart_extra against the measured hip and hip depth.")
    if length <= depth + 30:
        raise ValueError("skirt_length must exceed hip_depth by more than 30 mm.")
    for name in ("SkirtFront", "SkirtBack"):
        # Translate both front side profiles inward and rear ones outward.
        # Equal offsets at waist, hip and hem preserve paired seam lengths.
        intake = m.get("dart_intake", 0) + (extra if name == "SkirtBack" else 0)
        flat = waist + intake
        arc = hip + (extra if name == "SkirtBack" else -extra) / 2
        hem = arc + m["hem_flare"] / 4
        if extra:
            d.metrics[name + "_hip_arc"] = 2 * arc
        p = Piece(name, (-hem, 0))
        p.edge("hem", (hem, 0))
        side = _side_points(
            (hem, 0),
            (arc, length - depth),
            (arc * 0.75 + flat * 0.25, length - depth * 0.48),
            (flat, length),
        )
        p.edge("side_r", *side[1:])
        if attached:
            waist_joins.extend(_dress_waist(d, p, name.removeprefix("Skirt"), flat, length))
        else:
            waist_edge(d, p, flat, length, -1, dict(m, dart_intake=intake), depth)
        p.edge("side_l", *[(-x, y) for x, y in side[-2::-1]])
        d.add(p)
    d.sew("SkirtFront", "side_r", "SkirtBack", "side_l")
    d.sew("SkirtFront", "side_l", "SkirtBack", "side_r")
    for join in waist_joins:
        d.sew(*join)
    d.metrics.update(
        finished_waist=4 * waist, finished_hip=4 * hip, finished_hem=4 * hip + m["hem_flare"]
    )


def trousers(d: Draft, m: dict) -> None:
    waist, hip, depth = widths(m)
    rise = m["rise"]
    leg = m["leg_length"]
    opening = m["leg_opening"] / 2
    if rise < depth + 25:
        raise ValueError("rise must be at least hip_depth + 25 mm.")
    for base, ext in (("Front", m["front_extension"]), ("Back", m["back_extension"])):
        if ext >= hip * 0.8 or abs(hip + ext - opening) > leg:
            raise ValueError("Check crotch extensions, leg opening and leg length.")
        # Center each hem under its own thigh. Front and back have different forks.
        inner = (hip - ext - opening) / 2
        p = Piece(base + "R", (inner, 0))
        p.edge("hem", (inner + opening, 0))
        side = _side_points(
            (inner + opening, 0),
            (hip, leg),
            (hip, leg + rise - depth),
            (hip * 0.75 + waist * 0.25, leg + rise - 0.48 * depth),
            (waist, leg + rise),
        )
        p.edge("outseam", *side[1:])
        p.edge("waist", (0, leg + rise))
        p.edge("crotch", (0, leg + 0.45 * rise), (-ext * 0.22, leg + 0.1 * rise), (-ext, leg))
        p.edge("inseam", p.start)
        d.add(p, p.mirror(base + "L"))
        d.sew(base + "R", "crotch", base + "L", "crotch")
    for side in ("R", "L"):
        other = "L" if side == "R" else "R"
        for edge in ("inseam", "outseam"):
            d.sew("Front" + side, edge, "Back" + other, edge)
    d.metrics.update(finished_waist=4 * waist, finished_hip=4 * hip, leg_opening=2 * opening)


def ruched_wrap(d: Draft, m: dict) -> None:
    """Two opposing free edges, sharing only the top and upper side seams."""
    waist, hip, depth = widths(m)
    dart = m["back_dart_extra"]
    front, back = hip - dart / 2, hip + dart / 2
    length, band = m["skirt_length"], m["band_height"]
    stop = length * (1 - m["lift_ratio"])
    if front < 10:
        raise ValueError("Reduce back_dart_extra to leave enough width on the front.")
    if stop < depth + 5:
        raise ValueError(
            "Keep the raised corner below hip_depth by at least 5 mm. Reduce lift_ratio or increase skirt_length."
        )

    def upper(p, right, half, arc, factor):
        # Stretch the vertical intervals while keeping the same waist width.
        # The receiving seam gathers this excess, leaving the diagonal hem free.
        mid = 0.75 * arc + 0.25 * half
        pts = [
            (arc, -stop * factor),
            (arc, -depth * factor),
            (mid, -depth * 0.48 * factor),
            (half, 0),
        ]
        if right:
            p.edge("upper_r", *pts[1:])
        else:
            p.edge("upper_l", *[(-x, y) for x, y in pts[-2::-1]])

    taper = m["hem_taper"] / 4
    if taper > min(front * 0.35, (length - stop) * 0.5):
        raise ValueError("Reduce hem_taper for the available width and side length.")
    rear = Piece("SkirtBack", (-back + taper, -length))
    rear.edge("hem", (back - taper, -length))
    rear.edge("lower_r", (back, -stop))
    upper(rear, True, waist + dart, back, 1)
    waist_edge(d, rear, waist + dart, 0, -1, dict(m, dart_intake=dart), depth)
    upper(rear, False, waist + dart, back, 1)
    rear.edge("lower_l", rear.start)
    belt = Piece("BandBack", (0, 0))
    x = 0
    for name in reversed(rear.edges):
        if name.startswith("waist"):
            x += rear.length(name)
            belt.edge(name, (x, 0))
            d.sew(rear.name, name, belt.name, name)
    belt.edge("right", (x, band))
    belt.edge("top", (0, band))
    belt.edge("left", belt.start)
    d.add(rear, belt, rectangle("BandFront", 2 * waist, band))
    for side, other in (("right", "left"), ("left", "right")):
        d.sew("BandFront", side, "BandBack", other)

    inner = Piece("SkirtFront", (-front, -stop))
    inner.edge("hem", (front - taper, -length))
    inner.edge("lower_r", (front, -stop))
    upper(inner, True, waist, front, 1)
    inner.edge("waist", (-waist, 0))
    upper(inner, False, waist, front, 1)
    long, short = m["long_fullness"], m["side_fullness"]
    wrap = front + m["wrap_ease"] / 2
    outer = Piece("WrapFront", (-wrap + taper, -length * long))
    outer.edge("hem", (wrap, -stop * short))
    upper(outer, True, waist, wrap, short)
    outer.edge("waist", (-waist, 0))
    upper(outer, False, waist, wrap, long)
    outer.edge("lower_l", outer.start)
    d.add(inner, outer)
    d.shared_supports.update(
        {("BandFront", "bottom"), (rear.name, "upper_l"), (rear.name, "upper_r")}
    )
    for piece in (inner, outer):
        d.sew(piece.name, "waist", "BandFront", "bottom")
        for side, other in (("l", "r"), ("r", "l")):
            edge = "upper_" + side
            partner = "upper_" + other
            d.sew(piece.name, edge, rear.name, partner, gather=piece is outer)
    d.sew(inner.name, "lower_r", rear.name, "lower_l")
    d.sew(outer.name, "lower_l", rear.name, "lower_r", gather=True)
    d.outer_groups.append([outer.name])
    d.metrics.update(
        finished_waist=4 * waist,
        finished_hip=4 * hip,
        raised_drop=stop,
        short_side_take_up=outer.length("upper_r") - rear.length("upper_l"),
        long_side_take_up=outer.length("upper_l")
        + outer.length("lower_l")
        - rear.length("upper_r")
        - rear.length("lower_r"),
    )
    d.finishing.append(
        "Settle the base first. Place WrapFront outside, match waist and both upper sides, then release. Check coverage at the hem crossing in motion."
    )
