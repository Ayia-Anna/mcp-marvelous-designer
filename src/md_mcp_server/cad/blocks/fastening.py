"""Centre-front construction. Seam bridges are fixed simulation proxies."""

from .draft import Piece


def front(d, right, m, brk, extension, overlap):
    depth = m["facing_width"]
    mode = m["closure"]
    count = m["button_count"]
    diameter = m["button_diameter"]
    length = brk + extension
    if depth:
        if depth > right.edges["side"][0][0] * 0.45 or depth < diameter + 8:
            raise ValueError("Facing must clear the button and stay inside the front.")
        right.guide("facing_limit", (-overlap + depth, brk - 5), (-overlap + depth, -extension + 5))
    if mode == "continuous":
        if overlap:
            raise ValueError("Continuous closure requires overlap=0.")
        right.edge("opening", right.start)
        d.sew("JacketR", "opening", "JacketL", "opening")
        d.finishing.append("Fixed centre seam below break, no opening. Facing guide only.")
        return
    if depth and mode != "edge_stitches":
        # Straight inner facing for the opening below the break, cut as its own piece.
        p = Piece("FacingR", (-overlap, -extension))
        p.edge("bottom", (-overlap + depth, -extension))
        p.edge("inner", (-overlap + depth, brk))
        p.edge("top", (-overlap, brk))
        p.edge("opening", p.start)
        d.add(p, p.mirror("FacingL"))
        for side in "RL":
            d.sew("Jacket" + side, "opening", "Facing" + side, "opening", overlay=True)
        d.outer_groups.append(["JacketR", "JacketL"])
        d.finishing.append("Understitch straight front facings below break. Check inner edges.")
    elif depth:
        d.finishing.append("Facing limit only. Fixed links reserve the front edge.")
    if mode == "open":
        right.edge("opening", right.start)
        return
    if mode == "edge_stitches" and overlap:
        raise ValueError("Edge stitches join meeting edges. Set overlap=0.")
    if mode == "buttons" and overlap < diameter / 2 + 5:
        raise ValueError("Button centre needs enough overlap to clear the cut edge.")
    spacing = (length - 2 * m["end_margin"]) / max(1, count - 1)
    if spacing < diameter * 2 or m["end_margin"] <= diameter:
        raise ValueError("Reduce button count or change end margins.")
    for i in range(count):
        y = brk - m["end_margin"] - spacing * i if count > 1 else (brk - extension) / 2
        if mode == "edge_stitches":
            right.edge(f"gap_{i}", (0, y + diameter / 2))
            right.edge(f"link_{i}", (0, y - diameter / 2))
            d.sew("JacketR", f"link_{i}", "JacketL", f"link_{i}")
        else:
            # Guides are replaced on the mirrored buttonhole side.
            right.guide(f"button_{i}", (-diameter / 2, y), (diameter / 2, y))
    right.edge("opening", right.start)
    if mode == "buttons":
        d.finishing.append(
            "Match button centres and buttonholes in MD. Placement lines do not fasten."
        )
    else:
        d.finishing.append(
            "Fixed segmented centre seam. Delete links before adding working closures."
        )


def fall(d, m):
    """A separate turnover piece on each existing stand section."""
    height = m.get("fall_depth", 0)
    if not height:
        return
    for face in ("Back", "Front"):
        stand = "Collar" + face
        mount = m["mount_width"] if face == "Front" else 0
        half = d.pieces[stand].length("neck" if mount else "outer") / 2
        spread = m["fall_spread"] / 2
        p = Piece("Fall" + face, (-half - spread, 0))
        if face == "Front":
            if half < 30 or height < 20:
                raise ValueError("Increase stand span or fall depth.")
            p.edge("tip_l", (-min(half / 3, 22), 0))
            p.edge("notch_l", (0, height * 0.78))
            p.edge("notch_r", (min(half / 3, 22), 0))
        p.edge("lower", (half + spread, 0))
        p.edge("end_r", (half, height))
        if mount:
            p.edge("roll_r", (mount / 2, height))
            p.edge("free_center", (-mount / 2, height))
            p.edge("roll_l", (-half, height))
        else:
            p.edge("roll", (-half, height))
        p.edge("end_l", p.start)
        d.add(p)
        for suffix in ("_r", "_l") if mount else ("",):
            d.sew(stand, "outer" + suffix, p.name, "roll" + suffix, overlay=True)
    for a, b in (("r", "l"), ("l", "r")):
        d.sew("FallFront", "end_" + a, "FallBack", "end_" + b)
    d.outer_groups.append(["FallFront", "FallBack"])
    d.finishing.append("Check fall over stand and press roll. Not a native MD fold angle.")


def lapel_panels(d, right, n, h, overlap, brk, lapel):
    # Reflect across the roll axis, reversing traversal to keep a CCW outer piece.
    dx, dy = n + overlap, h - brk

    def turned(x, y):
        t = ((x + overlap) * dx + (y - brk) * dy) / (dx * dx + dy * dy)
        return 2 * (-overlap + dx * t) - x, 2 * (brk + dy * t) - y

    corner = (-overlap, brk)
    right.edge("roll", corner)
    p = Piece("ReverR", corner)
    p.edge("outer", turned(-lapel, h - 70))
    p.edge("tip", turned(0, h - 45))
    p.edge("gorge", (n, h))
    p.edge("roll", corner)
    d.add(p, p.mirror("ReverL"))
    for suffix in "RL":
        d.sew("Jacket" + suffix, "roll", "Rever" + suffix, "roll", overlay=True)
    d.outer_groups.append(["ReverR", "ReverL"])
    d.finishing.append(
        "Seamed lapels use a real hinge seam. Inspect roll, facing and gorge after settling."
    )
    return p
