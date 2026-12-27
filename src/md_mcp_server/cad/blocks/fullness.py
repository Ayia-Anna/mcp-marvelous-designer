"""Reusable panel on a measured edge. Flat gathering and radial spread are independent."""

from math import cos, radians, sin

from .channels import add_return
from .draft import Draft, Piece
from .home import rectangle


def panel(d: Draft, m: dict) -> None:
    base, length = m["support_length"], m["length"]
    width = base * m["fullness"]
    angle = radians(m["spread_deg"])
    extra, n = m["extra_drop"], m["guide_count"]
    turn = m.get("hem_turn", 0)
    if turn and (angle or extra or n or m["return_length"] or turn + 6 >= length):
        raise ValueError(
            "hem_turn needs a straight, level panel without pleat guides or a return band. Check length."
        )
    if m["close_sides"] and extra:
        raise ValueError("Closing a loop requires equal side lengths. Use extra_drop=0.")
    if 0 < m["top_band"] < 8:
        raise ValueError("Use top_band=0 or at least 8 mm.")
    if width > 15000 or width / (n + 1) < 6:
        raise ValueError("Keep the cut top within 15 m and allow 6 mm per interval.")
    if angle and width / angle < 12:
        raise ValueError("Increase support_length or reduce spread for a usable inner radius.")

    def depth(t):
        return length + extra * t * t * (3 - 2 * t)

    def at(t, fall):
        if not angle:
            return (width * t, length - fall)
        a = (t - 0.5) * angle
        r = width / angle
        # Stable near zero spread, with the top centre at y=0.
        return ((r + fall) * sin(a), 2 * r * sin(a / 2) ** 2 - fall * cos(a))

    spans = 32 if angle or extra else 1
    knots = [i / spans for i in range(spans + 1)]
    outer = [at(t, depth(t) + turn) for t in knots]
    inner = [at(t, 0) for t in (knots if angle else [0, 1])]
    piece = Piece("Panel", outer[0])
    piece.edge("bottom", *outer[1:])
    piece.edge("right", inner[-1])
    piece.edge("top", *inner[-2::-1])
    piece.edge("left", piece.start)
    if turn:
        add_return(d, piece, width, turn, -turn)
        d.metrics["cut_drop"] = length + turn
    for i in range(1, n + 1):
        t = i / (n + 1)
        label = "ridge" if i % 2 else "valley"
        piece.guide(f"{label}_{i}", at(t, 2), at(t, depth(t) - 2))
    d.add(piece)
    d.metrics.update(
        cut_top=piece.length("top"),
        cut_bottom=piece.length("bottom"),
        take_up=width - base,
        left_drop=length,
        right_drop=length + extra,
    )
    if m["top_band"]:
        d.add(rectangle("Support", base, m["top_band"]))
        d.sew("Panel", "top", "Support", "bottom", gather=width > base)
    if m["return_length"]:
        end = m["return_length"]
        actual = piece.length("bottom")
        if end > actual + 0.1 or actual > end * 4:
            raise ValueError(
                "return_length must take between one quarter and all of the bottom arc."
            )
        d.add(rectangle("Return", end, m["return_height"]))
        d.sew("Panel", "bottom", "Return", "top", gather=actual > end + 0.1)
        d.metrics["return_take_up"] = max(0, actual - end)
        d.finishing.append(
            "A return controls circumference. Establish its height independently before release."
        )
    if n:
        d.finishing.append(
            "Alternating open-fold guides only. Inspect normals and set fold angles in MD. Leave the fold mouths open."
        )
    if not m["top_band"]:
        d.finishing.append(
            "Join Panel.top to the measured support, using the declared fullness for gathering."
        )
    if m["close_sides"]:
        for role in ("Panel", "Support", "Return"):
            if role in d.pieces:
                d.sew(role, "right", role, "left")
        d.finishing.append(
            "Closed loop. Check opening clearance and seam alignment before settling."
        )
    else:
        d.finishing.append(
            "Open sides. Verify support, seam direction and side lengths before closing or duplicating."
        )
