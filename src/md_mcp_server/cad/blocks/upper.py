"""Symmetric dartless blocks, dimensions in millimetres."""

from math import cos, pi, sin

from ..geometry_validator import estimate_arc_length
from .darts import waist_edge
from .draft import Draft, Piece
from .fastening import fall


def bodice(d: Draft, m: dict) -> None:
    waist = (m["waist"] + m["waist_ease"]) / 4
    flat = waist + m.get("dart_intake", 0)
    bust = (m["chest"] + m["chest_ease"]) / 4
    shoulder = m["shoulder_span"] / 2
    neck = m["neck_width"] / 2
    height = m["bodice_length"]
    under = height - m["armhole_depth"]
    tip = height - m["shoulder_drop"]
    if not neck + 35 <= shoulder <= bust - 10:
        raise ValueError(
            "Shoulder span must exceed neck width by 70 mm and leave 10 mm per side inside the chest block."
        )
    if (
        under < 70
        or tip - under < 90
        or max(m["front_neck_depth"], m["back_neck_depth"]) >= m["armhole_depth"] - 15
    ):
        raise ValueError(
            "Check bodice length, neck depth and armhole depth. Need at least 70 mm below the armhole."
        )
    if abs(flat - bust) > 0.48 * under:
        raise ValueError(
            "Waist shaping exceeds the dartless block. Adjust waist/chest ease or bodice length."
        )
    arm = [
        (bust, under),
        (shoulder + 0.3 * (bust - shoulder), under + 0.1 * (tip - under)),
        (shoulder - 0.08 * (bust - shoulder), under + 0.40 * (tip - under)),
        (shoulder, tip),
    ]
    for name, depth in (("Front", m["front_neck_depth"]), ("Back", m["back_neck_depth"])):
        p = Piece(name, (-flat, 0))
        waist_edge(d, p, flat, 0, 1, m, under)
        p.edge("side_r", (bust, under))
        p.edge("arm_r", *arm[1:])
        p.edge("shoulder_r", (neck, height))
        p.edge(
            "neck",
            *[(neck * cos(i * pi / 6), height - depth * sin(i * pi / 6)) for i in range(1, 6)],
            (-neck, height),
        )
        p.edge("shoulder_l", (-shoulder, tip))
        p.edge("arm_l", *[(-x, y) for x, y in arm[-2::-1]])
        p.edge("side_l", p.start)
        d.add(p)
        d.metrics[name.lower() + "_neck"] = p.length("neck")
    d.metrics.update(
        armhole=2 * d.pieces["Front"].length("arm_r"),
        finished_chest=4 * bust,
        finished_waist=4 * waist,
    )
    for edge in ("side", "shoulder"):
        d.sew("Front", edge + "_r", "Back", edge + "_l")
        d.sew("Front", edge + "_l", "Back", edge + "_r")


def sleeves(d: Draft, m: dict) -> None:
    attached = "Front" in d.pieces
    target = d.metrics["armhole"] if attached else m["armhole"]
    half = (m["upper_arm"] + m["arm_ease"]) / 2
    cuff = m["cuff"] / 2
    length = m["sleeve_length"]

    def cap(h):
        return [(half, 0), (0.73 * half, 0.19 * h), (0.39 * half, 0.79 * h), (0, h)]

    # Match the CAD spline estimator, including both halves of the cap.
    lo, hi = 20.0, min(length - 45, half * 1.25)
    if not 2 * estimate_arc_length(cap(lo)) <= target <= 2 * estimate_arc_length(cap(hi)):
        raise ValueError(
            f"Cannot match {target:.1f} mm armhole with this upper_arm, arm_ease and sleeve_length. Adjust sleeve width or length."
        )
    for _ in range(24):
        h = (lo + hi) / 2
        if 2 * estimate_arc_length(cap(h)) < target:
            lo = h
        else:
            hi = h
    h = (lo + hi) / 2
    if abs(cuff - half) > 0.65 * (length - h):
        raise ValueError(
            "Cuff taper too steep. Increase sleeve_length or use a cuff closer to the upper sleeve circumference."
        )
    p = Piece("SleeveR", (-cuff, h - length))
    p.edge("cuff", (cuff, h - length))
    p.edge("side_back", (half, 0))
    p.edge("cap_back", *cap(h)[1:])
    p.edge("cap_front", *[(-x, y) for x, y in cap(h)[-2::-1]])
    p.edge("side_front", p.start)
    d.add(p, p.mirror("SleeveL"))
    d.metrics.update(
        cap_height=h, sleeve_cap=2 * p.length("cap_front"), finished_upper_arm=half * 2
    )
    for side, opposite in (("r", "l"), ("l", "r")):
        name = "Sleeve" + side.upper()
        d.sew(name, "side_front", name, "side_back")
        if attached:
            d.sew("Front", "arm_" + side, name, "cap_front")
            d.sew("Back", "arm_" + opposite, name, "cap_back")


def collar(d: Draft, m: dict) -> None:
    # A stand is straight. Flare adds circumference at the outer edge of a sector.
    attached = "Front" in d.pieces
    height = m["collar_height"]
    flare = m["collar_flare"]
    for base in ("Front", "Back"):
        key = base.lower() + "_neck"
        span = d.metrics[key] if attached else m[key]
        name = "Collar" + base
        mount = m["mount_width"] if base == "Front" else 0
        if mount and (flare or mount < 8 or span - mount < 20):
            raise ValueError(
                "Use a straight stand, mount_width >= 8 mm and leave at least 10 mm each side."
            )
        if flare == 0:
            p = Piece(name, (0, 0))
            p.edge("neck", (span, 0))
            p.edge("end_r", (span, height))
            if mount:
                p.edge("outer_r", ((span + mount) / 2, height))
                p.edge("mount", ((span - mount) / 2, height))
                p.edge("outer_l", (0, height))
                d.finishing.append(
                    "Use CollarFront.mount for an optional attachment. Read edge_ids before joining."
                )
            else:
                p.edge("outer", (0, height))
        else:
            angle = flare / height
            if angle > 1.8:
                raise ValueError("collar_flare must be at most 1.8 times collar_height per panel.")
            radius = span / angle

            def arc(r, angle=angle, radius=radius):
                return [
                    (r * sin(angle * i / 8), r * cos(angle * i / 8) - radius) for i in range(-4, 5)
                ]

            inner, outer = arc(radius), arc(radius + height)
            p = Piece(name, inner[0])
            p.edge("neck", *inner[1:])
            p.edge("end_r", outer[-1])
            p.edge("outer", *outer[-2::-1])
        p.edge("end_l", p.start)
        d.add(p)
        if attached:
            d.sew(base, "neck", name, "neck")
        d.metrics[key + "_band"] = p.length("neck")
    d.sew("CollarFront", "end_r", "CollarBack", "end_l")
    d.sew("CollarFront", "end_l", "CollarBack", "end_r")
    fall(d, m)
