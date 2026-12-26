"""Reusable panels, tapered strips and suspended parts. No assumed body scale."""

from math import cos, pi, sin

from .draft import Piece
from .home import rectangle


def panel(d, m):
    length, depth = m["length"], m["depth"]
    if m["outline"] == "rectangle":
        p = rectangle("Panel", length, depth)
    else:
        # The straight edge is the measured path. The arc carries the free volume.
        p = Piece("Panel", (0, depth))
        arc = [
            (length * (1 - cos(i * pi / 24)) / 2, depth * (1 - sin(i * pi / 24)))
            for i in range(1, 24)
        ]
        p.edge("arc_l", *arc[:12])
        p.edge("arc_r", *arc[12:], (length, depth))
        p.edge("top", p.start)
    d.add(p)
    d.finishing.append(
        "Lay out the top edge along the contact path. Support the high points before releasing the free edge."
    )


def strip(d, m):
    length = m["length"]
    a, b, c = (m[key] / 2 for key in ("end_width", "middle_width", "tip_width"))
    tip = m["point_depth"]
    if tip * 2 >= length * 0.25:
        raise ValueError("Shorten the end points for this strip.")
    p = Piece("Strip", (0, 0) if tip else (-a, 0))
    p.edge("end_r" if tip else "end", (a, tip))
    p.edge("taper_r", (b, length * 0.3))
    p.edge("middle_r", (b, length * 0.65))
    p.edge("blade_r", (c, length - tip))
    if tip:
        p.edge("point_r", (0, length))
    p.edge("point_l" if tip else "attachment", (-c, length - tip))
    p.edge("blade_l", (-b, length * 0.65))
    p.edge("middle_l", (-b, length * 0.3))
    p.edge("taper_l", (-a, tip))
    if tip:
        p.edge("end_l", p.start)
    d.add(p)
    d.finishing.append(
        "Single-surface strip. Check twist, grain, crossing order and both free ends. No knot, interlining or keeper is generated."
    )


def suspended(d, m):
    """A two-piece support loop and independent pendant with a matched attachment edge."""
    half = m["loop_length"] / 4
    h = m["band_height"]
    a = m["end_width"] / 2
    if half - a < 8:
        raise ValueError("Keep the attachment inside the loop and shorten the point.")
    p = Piece("CarrierFront", (-half, 0))
    p.edge("left_run", (-a, 0))
    p.edge("attachment", (a, 0))
    p.edge("right_run", (half, 0))
    p.edge("right", (half, h))
    p.edge("top", (-half, h))
    p.edge("left", p.start)
    back = rectangle("CarrierBack", 2 * half, h)
    d.add(p, back)
    mounted(d, m)
    d.sew(p.name, "right", back.name, "left")
    d.sew(p.name, "left", back.name, "right")
    d.sew(p.name, "attachment", "Drop", "attachment")
    d.finishing.append(
        "Fit the loop on the intended support, then add the hanging piece. This is a sewn attachment, not a tied knot."
    )


def mounted(d, m):
    a, b, c = (m[key] / 2 for key in ("end_width", "middle_width", "tip_width"))
    length, tip = m["length"], m["point_depth"]
    tab = m.get("tab_length", 0)
    if tip >= length * 0.25 or 0 < tab < 3:
        raise ValueError("Shorten the point or increase the nonzero tab to at least 3 mm.")
    tail = Piece("Drop", (-a, length + tab))
    if tab:
        tail.edge("tab_l", (-a, length))
    tail.edge("head_l", (-b, length * 0.88))
    tail.edge("side_l", (-c, tip))
    if tip:
        tail.edge("point_l", (0, 0))
    tail.edge("point_r" if tip else "hem", (c, tip))
    tail.edge("side_r", (b, length * 0.88))
    tail.edge("head_r", (a, length))
    if tab:
        tail.edge("tab_r", (a, length + tab))
    tail.edge("attachment", tail.start)
    d.add(tail)
    if extra := m.get("cover_ease", 0):
        if extra > min(a, b) * 1.5:
            raise ValueError("Reduce the cover ease for this attachment.")
        # Same side lengths as the head. The excess between the sides forms the relief.
        cap = Piece("Cover", (-a - extra / 2, length * 0.12))
        cap.edge("head_l", (-b - extra / 2, 0))
        cap.edge("lower", (b + extra / 2, 0))
        cap.edge("head_r", (a + extra / 2, length * 0.12))
        cap.edge("upper", cap.start)
        d.add(cap)
        for side in ("head_l", "head_r"):
            d.sew("Drop", side, "Cover", side, overlay=True)
        d.outer_groups.append(["Cover"])
        d.finishing.append(
            "Add the cover last and verify it bulges outward. The cover is sewn, not a working knot."
        )
    if "tab_length" in m:
        d.finishing.append(
            "Join attachment to a matched free support edge before simulation. Check direction and support deformation."
        )
