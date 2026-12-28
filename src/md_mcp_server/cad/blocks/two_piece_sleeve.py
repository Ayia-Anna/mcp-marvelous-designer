"""Fit a two-piece sleeve to separately measured sectors of a single armscye."""

from collections.abc import Callable
from itertools import pairwise
from math import hypot, pi, sin, sqrt

from ..geometry_validator import estimate_arc_length, sample_spline
from .draft import Draft, Piece, Point

# Crown to root, expressed in fractions of that sector's width and drop.
_FRONT = [
    (0, 0),
    (0.23, 0.031),
    (0.435, 0.118),
    (0.603, 0.266),
    (0.73, 0.477),
    (0.85, 0.77),
    (1, 1),
]
_BACK = [(0, 0), (0.246, 0.049), (0.475, 0.18), (0.676, 0.385), (0.86, 0.675), (1, 1)]
_SEATS = (
    ("front_seat", "Outer", "cap_front"),
    ("under_front_seat", "Under", "cap_front"),
    ("under_back_seat", "Under", "cap_back"),
    ("under_rise_seat", "Under", "cap_rise"),
    ("back_seat", "Outer", "cap_back"),
)


def _root(low: float, high: float, error: Callable[[float], float]) -> float:
    """Solve a monotone increasing residual on an already bracketed interval."""
    for _ in range(27):
        mid = (low + high) / 2
        if error(mid) < 0:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def _reach(profile: list[Point]) -> Callable[[float, float], float]:
    """Fit the span of a unit-width curve at a fixed vertical scale."""
    # Spline interpolation is linear. Scale the sampled chord vectors to avoid
    # resampling the same profile inside each iteration of the height solve.
    spans = [(c - a, d - b) for (a, b), (c, d) in pairwise(sample_spline(profile))]

    def solve(length, drop):
        def error(width):
            return sum(hypot(dx * width, dy * drop) for dx, dy in spans) - length

        if error(0) >= 0:
            raise ValueError(
                "Insufficient arc length for this drop. Check rear_lift and seat arcs."
            )
        return _root(0, length, error)

    return solve


def _under(m: dict) -> tuple[float, dict[str, list[Point]]]:
    targets = {
        label: m[key] * m["under_ratio"]
        for key, piece, label in _SEATS
        if piece == "Under" and m[key]
    }
    if 0 < m["under_rise_seat"] < 8:
        raise ValueError("Use an under_rise_seat of at least 8 mm, or zero to omit the notch.")
    lift = m["rear_lift"]

    def bowl(start, end, span=1.0):
        curve = []
        for i in range(5):
            t = start + (end - start) * i / 4
            curve.append((span * i / 4, lift * (1.1 * t - 0.1) * t))
        return curve

    # Locate notches along the curve rather than dividing the width by arc
    # ratios. Re-fit each interpolated edge after inserting its corner.
    width = _reach(bowl(0, 1))(sum(targets.values()), 1)
    start = x = 0.0
    edges = {}
    for label, target in targets.items():
        end = 1.0
        if label != next(reversed(targets)):
            end = _root(
                start,
                1,
                lambda t, start=start, target=target: (
                    estimate_arc_length(bowl(start, t, width * (t - start))) - target
                ),
            )
        span = _reach(bowl(start, end))(target, 1)
        edge = [(x + dx, dy) for dx, dy in bowl(start, end, span)]
        edges[label] = edge
        x, start = edge[-1][0], end
    return x, edges


def _crown(m: dict, span: float) -> tuple[float, float, float]:
    front = m["front_seat"] * m["front_ratio"]
    back = m["back_seat"] * m["back_ratio"]
    lift = m["rear_lift"]
    reach_front, reach_back = _reach(_FRONT), _reach(_BACK)

    def widths(height):
        return reach_front(front, height), reach_back(back, height - lift)

    def error(height):
        return span - sum(widths(height))

    low = lift + 1
    high = min(front, back + lift) - 0.01
    if low >= high or error(low) > 0 or error(high) < 0:
        raise ValueError("Cannot fit crown. Check seat arcs, upper_arm, arm_ease and rear_lift.")
    height = _root(low, high, error)
    return height, *widths(height)


def _side(base: Point, root: Point, bow: float) -> list[Point]:
    x, y = base
    dx, dy = root[0] - x, root[1] - y
    return [
        base,
        *((x + dx * t + bow * sin(pi * t), y + dy * t) for t in (0.225, 0.45, 0.68, 0.853)),
        root,
    ]


def _sides(m: dict, front: float, back: float, under: float, height: float):
    y = m["sleeve_length"] - height
    lift = m["rear_lift"]
    bow = m["elbow_bow"]
    cuff = m["cuff"]
    span = m["upper_arm"] + m["arm_ease"]
    shift = -0.38 * (span - cuff) - m["cuff_shift"]
    outer_length = cuff * (front + back) / span
    if y < 30 + outer_length * 0.095 or abs(shift) + bow + abs(span - cuff) / 2 > y:
        raise ValueError("Too short for this cuff, cuff_shift or elbow_bow. Check sleeve_length.")
    center = (back - front) / 2 + shift
    half = outer_length * sqrt(1 - 0.095**2) / 2
    fore = _side((center - half, outer_length * 0.095), (-front, y), 0.88 * bow)
    rear = _side((center + half, 0), (back, y + lift), 1.19 * bow)
    lengths = estimate_arc_length(fore), estimate_arc_length(rear)

    # The two wrist edges are slanted. Solve each under-sleeve end height
    # from its mate's seam length, then solve the remaining true wrist arc.
    def match(x: float, end: Point, target: float, bend: float):
        profile = _side((x, 0), (end[0], 1), bend)
        drop = _reach([(y, x) for x, y in profile])(target, 1)
        return _side((x, end[1] - drop), end, bend)

    def pair(width):
        a = match(-shift + width / 2, (under / 2, y), lengths[0], -0.95 * bow)
        b = match(-shift - width / 2, (-under / 2, y + lift), lengths[1], -1.21 * bow)
        return a, b

    remaining = cuff - outer_length

    def error(width):
        a, b = pair(width)
        return hypot(width, a[0][1] - b[0][1]) - remaining

    if remaining < 1 or error(1) >= 0:
        raise ValueError("Insufficient cuff arc for the selected pitch and elbow bend.")
    inner_fore, inner_rear = pair(_root(1, remaining, error))
    return fore, rear, inner_fore, inner_rear


def _section(piece: Piece, y: float) -> float:
    """Flat width between long seams at the first common level below the cap."""

    def crossing(label):
        for (x0, y0), (x1, y1) in pairwise(sample_spline(piece.chain(label))):
            if min(y0, y1) <= y <= max(y0, y1) and y1 != y0:
                return x0 + (x1 - x0) * (y - y0) / (y1 - y0)
        raise ValueError("No common underarm level. Check sleeve_length, cuff and cuff_shift.")

    return abs(crossing("side_back") - crossing("side_front"))


def build(d: Draft, m: dict) -> None:
    span = m["upper_arm"] + m["arm_ease"]
    under, segments = _under(m)
    height, front, back = _crown(m, span - under)
    fore, rear, inner_fore, inner_rear = _sides(m, front, back, under, height)
    top = m["sleeve_length"]
    drop = height - m["rear_lift"]
    outer = Piece("OuterR", fore[0])
    outer.edge("cuff", rear[0])
    outer.edge("side_back", *rear[1:])
    outer.edge("cap_back", *((back * x, top - drop * y) for x, y in _BACK[-2::-1]))
    outer.edge("cap_front", *((-front * x, top - height * y) for x, y in _FRONT[1:]))
    outer.edge("side_front", *fore[-2::-1])

    inner = Piece("UnderR", inner_rear[0])
    inner.edge("cuff", inner_fore[0])
    inner.edge("side_front", *inner_fore[1:])
    for label, points in segments.items():
        inner.edge(label, *((under / 2 - x, top - height + y) for x, y in points[1:]))
    inner.edge("side_back", *inner_rear[-2::-1])

    d.add(outer, inner, outer.mirror("OuterL"), inner.mirror("UnderL"))
    for side in ("R", "L"):
        for seam in ("side_front", "side_back"):
            d.sew("Outer" + side, seam, "Under" + side, seam)

    # The two roots are at different heights. Their summed horizontal reach
    # can overstate room at the upper arm when the sleeve tapers.
    level = min(y for label in segments for _, y in sample_spline(inner.chain(label))) - 0.01
    section = _section(outer, level) + _section(inner, level)
    d.metrics.update(
        root_span=front + back + under,
        underarm_section=section,
        section_ease=section - m["upper_arm"],
        section_below_crown=top - level,
        cap_height=height,
        outer_span=front + back,
        under_span=under,
        cuff=outer.length("cuff") + inner.length("cuff"),
        armhole=sum(m[key] for key, _, _ in _SEATS),
        sleeve_cap=sum(d.pieces[part + "R"].length(edge) for key, part, edge in _SEATS if m[key]),
    )
    d.finishing.append(
        "Check cap_seats in shoulder-to-front-to-back order. Keep both sleeve seams paired "
        "and attach every cap sector to its own receiving edge before releasing support. "
        "Compare underarm_section (flat widths) with the dressed arm. Check room in motion."
    )
    if section < m["upper_arm"]:
        d.finishing.append(
            "Flat underarm section is smaller than upper_arm. Review arm_ease, taper and lift "
            "or confirm stretch and recovery before fitting."
        )


def seats(d: Draft, m: dict) -> list[dict]:
    """Walk from shoulder down the front then up the back, reversing on the mirror."""
    return [
        dict(
            seat=key,
            role=role + side,
            edge=edge,
            seat_mm=m[key],
            cap_mm=round(d.pieces[role + side].length(edge), 3),
            from_start=side == "R",
        )
        for side in ("R", "L")
        for key, role, edge in _SEATS
        if m[key]
    ]
