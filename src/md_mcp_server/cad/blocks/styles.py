"""Reusable collar, jacket, pleat and sector blocks for outfit construction."""

from math import cos, pi, sin

from . import fastening, upper
from .draft import Draft, Piece
from .home import rectangle


def _inset(d: Draft, m: dict):
    """Colour-block a V and square back yoke. Keep both armholes unchanged."""
    front, back = d.pieces["Front"], d.pieces["Back"]
    n = m["neck_width"] / 2
    height = m["bodice_length"]
    shoulder = m["shoulder_span"] / 2
    width = m["sailor_width"]
    x = n + width
    y = height - m["shoulder_drop"] * width / (shoulder - n)
    base = height - m["bib_depth"]
    tip = height - m["front_neck_depth"]
    outer_tip = tip - width * 0.66
    if (
        x > shoulder - 10
        or base >= y - 12
        or base < height - m["armhole_depth"]
        or outer_tip < (m["front_dart_length"] if m.get("dart_intake") else 0) + 15
        or y <= tip + 10
    ):
        raise ValueError(
            "Inset needs shoulder clearance, a bib above underarm and a V clear of darts."
        )
    bib = Piece("SailorBib", (-x, base))
    bib.edge("bottom", (x, base))
    bib.edge("side_r", (x, y))
    bib.edge("shoulder_r", (n, height))
    bib.edge("neck", *back.edges["neck"])
    bib.edge("shoulder_l", (-x, y))
    bib.edge("side_l", bib.start)
    bib.guide("braid", (-x + 8, base + 9), (x - 8, base + 9))
    # Keep both halves of the V in one panel, without a centre seam.
    v = Piece("SailorV", (-x, y))
    v.edge("outer_l", (0, outer_tip))
    v.edge("outer_r", (x, y))
    v.edge("shoulder_r", (n, height))
    v.edge("neck_r", (0, tip))
    v.edge("neck_l", (-n, height))
    v.edge("shoulder_l", v.start)
    d.add(bib, v)
    for panel, insert, labels in (
        (front, v, ["outer_r", "outer_l"]),
        (back, bib, ["side_r", "bottom", "side_l"]),
    ):
        panel.edges["shoulder_r"] = [(x, y)]
        edges = {}
        for label, points in panel.edges.items():
            if label == "neck":
                for key in labels:
                    edges["inset_" + key] = [insert.chain(key)[0]]
                    d.sew(panel.name, "inset_" + key, insert.name, key)
            else:
                edges[label] = points
        panel.edges = edges
    d.sew(v.name, "shoulder_l", bib.name, "shoulder_r")
    d.sew(v.name, "shoulder_r", bib.name, "shoulder_l")
    d.metrics["front_neck"] = 2 * v.length("neck_l")
    d.finishing.append("Stitched V inset and back yoke. No free collar flap.")


def sailor(d: Draft, m: dict) -> None:
    """Replace the front arc with two V edges before resolving any edge IDs."""
    front, back = d.pieces["Front"], d.pieces["Back"]
    n = m["neck_width"] / 2
    drop = m["front_neck_depth"]
    width = m["sailor_width"]
    depth = m["bib_depth"]
    if width > (m["shoulder_span"] / 2 - n) * 1.1 or depth <= m["back_neck_depth"] + 15:
        raise ValueError(
            "Reduce sailor_width to fit the shoulder or increase bib_depth beyond the back neck."
        )
    if m.get("sailor_inset"):
        return _inset(d, m)
    v = (0, m["bodice_length"] - drop)
    edges = {}
    for key, points in front.edges.items():
        if key == "neck":
            edges.update(v_r=[v], v_l=[points[-1]])
        else:
            edges[key] = points
    front.edges = edges
    d.metrics["front_neck"] = 2 * front.length("v_r")
    bib = Piece("SailorBib", (-n - width, 0))
    bib.edge("bottom", (n + width, 0))
    bib.edge("side_r", (n + width, depth))
    bib.edge("shoulder_r", (n, depth))
    bib.edge("neck", *[(x, y - m["bodice_length"] + depth) for x, y in back.edges["neck"]])
    bib.edge("shoulder_l", (-n - width, depth))
    bib.edge("side_l", bib.start)
    bib.guide("braid", (-n - width + 8, 9), (n + width - 8, 9))
    wing = Piece("SailorL", (0, 0))
    wing.edge("neck", (-n, drop))
    wing.edge("shoulder", (-n - width, drop))
    wing.edge("outer", wing.start)
    d.add(bib, wing, wing.mirror("SailorR"))
    d.outer_groups.append([bib.name, wing.name, "SailorR"])
    d.sew("Back", "neck", "SailorBib", "neck", overlay=True)
    for side in "rl":
        name = "Sailor" + side.upper()
        d.sew("Front", "v_" + side, name, "neck", overlay=True)
        d.sew(name, "shoulder", "SailorBib", "shoulder_" + ("l" if side == "r" else "r"))
    d.finishing.append(
        "Turn the sailor collar out, place the square bib over the back and finish the braid guide."
    )


def circle(d: Draft, m: dict) -> None:
    """Two annular sectors, each with a matching separate hem band."""
    circumference = m["waist"] + m["waist_ease"]
    angle = pi * m["sweep"]
    radius = circumference / (2 * angle)
    outer = radius + m["skirt_length"]
    trim = m["hem_band"]
    if 0 < trim < 8:
        raise ValueError("Use hem_band=0 or at least 8 mm.")
    if trim >= m["skirt_length"] * 0.4:
        raise ValueError("hem_band must be below 40% of skirt_length.")

    def arc(r):
        return [(r * sin(i * angle / 16), -r * cos(i * angle / 16)) for i in range(-8, 9)]

    def sector(name, a, b):
        inner, hem = arc(a), arc(b)
        p = Piece(name, hem[0])
        p.edge("hem", *hem[1:])
        p.edge("side_r", inner[-1])
        p.edge("waist", *inner[-2::-1])
        p.edge("side_l", p.start)
        return p

    for side in ("Front", "Back"):
        panel = sector("Flare" + side, radius, outer - trim)
        d.add(panel)
        if trim:
            band = sector("Trim" + side, outer - trim, outer)
            d.add(band)
            d.sew(panel.name, "hem", band.name, "waist")
        if side in d.pieces:
            d.sew(side, "waist", panel.name, "waist")
    for base in ("Flare", "Trim") if trim else ("Flare",):
        d.sew(base + "Front", "side_r", base + "Back", "side_l")
        d.sew(base + "Front", "side_l", base + "Back", "side_r")
    d.metrics.update(
        waist_radius=radius, finished_skirt_waist=circumference, finished_hem=2 * angle * outer
    )


def cuffs(d: Draft, m: dict) -> None:
    for side in "RL":
        piece = rectangle("Cuff" + side, m["cuff"], m["cuff_height"])
        d.add(piece)
        d.sew("Sleeve" + side, "cuff", piece.name, "top")
        d.sew(piece.name, "right", piece.name, "left")


def jacket(d: Draft, m: dict) -> None:
    """Split the sewn upper block at centre front. Keep side and sleeve names."""
    upper.bodice(d, dict(m, front_neck_depth=m["back_neck_depth"]))
    upper.sleeves(d, m)
    front = d.pieces.pop("Front")
    back = d.pieces["Back"]
    waist = front.edges["waist"][-1][0]
    n, h = front.edges["shoulder_r"][-1]
    extension = m["jacket_extension"]
    hem = (m["hip"] + m["hip_ease"]) / 4
    overlap = m["overlap"]
    lapel = m["lapel_width"]
    brk = h - m["break_depth"]
    if not 25 < brk < h - 100 or lapel <= overlap + 10 or lapel > n * 1.6:
        raise ValueError(
            "Check break_depth, overlap and lapel_width. Allow at least 10 mm beyond the overlap."
        )
    # Extend both side seams to the same hip level.
    back.start = (-hem, -extension)
    back.edges["waist"] = [(hem, -extension)]
    back.edges["side_r"].insert(0, (waist, 0))
    back.edges["side_l"].append(back.start)
    right = Piece("JacketR", (-overlap, -extension))
    right.edge("hem", (hem, -extension))
    right.edge("side", (waist, 0), *front.edges["side_r"])
    right.edge("arm", *front.edges["arm_r"])
    right.edge("shoulder", (n, h))
    joined = m["lapel_construction"] == "seamed"
    if joined:
        rever = fastening.lapel_panels(d, right, n, h, overlap, brk, lapel)
    else:
        right.edge("gorge", (0, h - 45))
        right.edge("lapel_tip", (-lapel, h - 70))
        right.edge("rever", (-overlap, brk))
        right.guide("roll", (-overlap + 4, brk), (n - 10, h - 18))
        rever = right
    fastening.front(d, right, m, brk, extension, overlap)
    right.guide("pocket", (waist * 0.22, -extension * 0.32), (waist * 0.78, -extension * 0.24))
    left = right.mirror("JacketL")
    if m["closure"] == "buttons":
        for i in range(m["button_count"]):
            (_, y), _ = left.guides.pop(f"button_{i}")
            radius = (m["button_diameter"] + 3) / 2
            left.guide(f"buttonhole_{i}", (-radius, y), (radius, y))
    d.add(right, left)

    def endpoint(name, edge):
        if name != "Front":
            return name, edge
        key, side = edge.rsplit("_", 1)
        return "Jacket" + side.upper(), key

    d.joins = [(*endpoint(a, e), *endpoint(b, f), g, o) for a, e, b, f, g, o in d.joins]
    # Independent collar with two gorge edges and a back neck segment.
    half = back.length("neck") / 2
    span = half + rever.length("gorge")
    collar = Piece("NotchCollar", (-span, 0))
    collar.edge("gorge_r", (-half, 0))
    collar.edge("neck", (half, 0))
    collar.edge("gorge_l", (span, 0))
    collar.edge("point_l", (span + lapel * 0.38, m["collar_height"]))
    collar.edge("outer", (-span - lapel * 0.38, m["collar_height"]))
    collar.edge("point_r", collar.start)
    d.add(collar)
    d.sew("Back", "neck", collar.name, "neck")
    for side in "rl":
        d.sew(
            ("Rever" if joined else "Jacket") + side.upper(),
            "gorge",
            collar.name,
            "gorge_" + side,
            overlay=joined,
        )
    d.metrics.pop("front_neck")
    d.metrics.update(gorge=rever.length("gorge"), jacket_hem=hem * 4)
    d.finishing.append(
        "Check the roll and shape the collar and check front overlap. Pocket lines are placement marks. Check fastening plan and add lining separately."
    )
