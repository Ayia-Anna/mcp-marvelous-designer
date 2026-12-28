"""Two side panels on a divided neckline, with an optional enclosed lining."""

from math import isclose, isfinite

from ..geometry_validator import estimate_arc_length
from .draft import Draft, Piece


def _half_neck(d: Draft, role: str) -> float:
    piece = d.pieces.get(role)
    if piece is None or not {"neck_r", "neck_l"} <= piece.edges.keys():
        raise ValueError(f"Divide {role} at centre neck before attaching the hood.")
    right, left = piece.chain("neck_r"), piece.chain("neck_l")
    if right[-1] != left[0] or not right[0][0] > right[-1][0] > left[-1][0]:
        raise ValueError(f"Expected {role}.neck_r and neck_l in order from +x to -x.")
    first, second = piece.length("neck_r"), piece.length("neck_l")
    if not isclose(first, second, abs_tol=1e-6):
        raise ValueError(f"Mirrored hood sides need equal {role} half-neck arcs.")
    return first


def _neck_arc(p: Piece, label: str, length: float, profile: list[tuple[float, float]]):
    # Uniform scaling preserves the interpolating spline, including its arc length.
    scale = length / estimate_arc_length([(0, 0), *profile])
    x, y = list(p.edges.values())[-1][-1] if p.edges else p.start
    p.edge(label, *((x + u * scale, y + v * scale) for u, v in profile))


def _pair(d: Draft, m: dict, front: float, back: float) -> tuple[Piece, Piece]:
    """Draft from half arcs. Keep the shoulder junction as a separate corner."""
    depth, height = m["hood_depth"], m["hood_height"]
    if not all(type(v) in (int, float) and isfinite(v) and v > 0 for v in (depth, height)):
        raise ValueError("Use positive finite hood_depth and hood_height.")
    right = Piece("HoodR", (0, 0))
    _neck_arc(right, "neck_front", front, [(0.35, 0.01), (0.7, 0.055), (1, 0.12)])
    _neck_arc(right, "neck_back", back, [(0.3, 0.065), (0.65, 0.11), (1, 0.12)])
    span, rise = right.edges["neck_back"][-1]
    room = height - rise
    if room < 0.5 * abs(span - depth) + 10:
        raise ValueError("Increase hood_height or bring hood_depth closer to the half-neck length.")

    # Depth sets the upper dome independently of the neckline. A single crown
    # edge runs from the nape over the head to the top of the face opening.
    right.edge(
        "crown",
        (span + 0.45 * (depth - span), rise + 0.22 * room),
        (depth, rise + 0.48 * room),
        (0.96 * depth, rise + 0.71 * room),
        (0.84 * depth, rise + 0.87 * room),
        (0.65 * depth, rise + 0.96 * room),
        (0.38 * depth, height - 0.01 * room),
        (0.08 * depth, height),
    )
    right.edge("face", (0.04 * depth, 0.69 * height), (0.02 * depth, 0.34 * height), right.start)
    left = right.mirror("HoodL")
    d.add(right, left)
    d.sew(right.name, "crown", left.name, "crown")
    d.metrics.update(
        hood_neck=2 * (front + back),
        hood_face_opening=2 * right.length("face"),
        hood_crown=right.length("crown"),
        hood_base_span=span,
        hood_nape_rise=rise,
        hood_height=height,
        hood_depth=depth,
    )
    d.finishing.append(
        "Match centre front, shoulder and nape before releasing the crown. "
        "Check face clearance, head passage and neck drag with the hood up and down."
    )
    return right, left


def standalone(d: Draft, m: dict) -> None:
    """Make a single-layer pair with four free base edges for an external support."""
    if m.keys() != {"front_neck", "back_neck", "hood_depth", "hood_height"}:
        raise ValueError("hood_pair takes only front_neck, back_neck, hood_depth and hood_height.")
    front, back = m["front_neck"], m["back_neck"]
    if not all(type(v) in (int, float) and isfinite(v) and v > 0 for v in (front, back)):
        raise ValueError("Use positive finite full front_neck and back_neck arcs.")
    _pair(d, m, front / 2, back / 2)
    d.metrics.update(front_neck=front, back_neck=back)
    d.finishing.append(
        "Only the crown is joined. HoodR.neck_front runs from centre front to shoulder, "
        "HoodR.neck_back from shoulder to nape. HoodL.neck_back runs from nape to shoulder, "
        "HoodL.neck_front from shoulder to centre front. For a divided CCW support traversing "
        "from +x to -x, join these four edges start_to_end to Front.neck_r, Back.neck_l, "
        "Back.neck_r and Front.neck_l respectively. Verify all four half arcs first."
    )


def add_hood(d: Draft, m: dict) -> None:
    """Measure and attach to an existing divided neckline."""
    lined = m.get("hood_lining", 0)
    if type(lined) is not int or lined not in (0, 1):
        raise ValueError("hood_lining must be 0 or 1.")
    right, left = _pair(d, m, _half_neck(d, "Front"), _half_neck(d, "Back"))
    for side, front_side, back_side in ((right, "r", "l"), (left, "l", "r")):
        d.sew("Front", "neck_" + front_side, side.name, "neck_front")
        d.sew("Back", "neck_" + back_side, side.name, "neck_back")
    if lined:
        # The inward normal reverses the lining's traversal. Only shell bases
        # are used twice. Both face edges remain free of the body.
        for side, suffix in ((right, "R"), (left, "L")):
            inside = side.mirror("HoodLining" + suffix)
            d.add(inside)
            for edge in ("neck_front", "neck_back", "face"):
                if edge != "face":
                    d.shared_supports.add((side.name, edge))
                d.sew(side.name, edge, inside.name, edge)
        d.sew("HoodLiningR", "crown", "HoodLiningL", "crown")
        d.outer_groups.append([right.name, left.name])
        d.finishing.append(
            "Place each mirrored lining inside its matching side with opposite normal. "
            "Check layer spacing before joining the face opening and shared base seams."
        )
