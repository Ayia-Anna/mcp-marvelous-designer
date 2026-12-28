"""Symmetric upper blocks, dimensions in millimetres."""

from math import cos, hypot, pi, sin

from ..geometry_validator import sample_spline
from .darts import waist_edge
from .draft import Draft, Piece, Point
from .fastening import fall


def _round_underarm(arm: list[Point], amount: float) -> list[Point]:
    """Ease the lower armhole towards a horizontal start, keeping both anchors."""
    if type(amount) not in (int, float) or not 0 <= amount <= 1:
        raise ValueError("underarm_rounding must be between 0 and 1.")
    if not amount:
        return arm
    # MD curve points interpolate the edge. Just flattening the first control
    # makes the spline dip below the armpit. Ease several successive spans and
    # fade the correction to zero at the second original control.
    points = sample_spline(arm, samples_per_span=4)
    side, low = arm[0]
    rise = arm[2][1] - low
    rounded = [arm[0]]
    # For very narrow armscyes cap the first slope at 1:20, then bound the
    # growth of successive heights to avoid a reversal in the interpolant.
    limit = (side - points[1][0]) / 20
    for x, y in points[1:-1]:
        h = y - low
        target = min(limit, h * (1 - max(0, 1 - h / rise) ** 3))
        rounded.append((x, y + amount * (target - h)))
        limit *= 5
    rounded.append(arm[-1])
    return rounded


def bodice(d: Draft, m: dict) -> None:
    waist = (m["waist"] + m["waist_ease"]) / 4
    intakes = [m.get(face + "_dart_intake", m.get("dart_intake", 0)) for face in ("front", "back")]
    average = sum(intakes) / 2
    bust = (m["chest"] + m["chest_ease"]) / 4
    shoulder = m["shoulder_span"] / 2
    neck = m["neck_width"] / 2
    under = m["bodice_length"] - m["armhole_depth"]
    balance = m.get("front_back_balance", 0)
    if abs(balance) > 0.25 * m["armhole_depth"]:
        raise ValueError("Check front_back_balance against the measured armhole depth.")
    if not neck + 35 <= shoulder <= bust + min(intakes) - average - 10:
        raise ValueError(
            "Shoulder span must exceed neck width by 70 mm and leave 10 mm per side inside the chest block."
        )
    front_limit = (
        m["bodice_length"] if m.get("front_neck_shape") == "v" else m["armhole_depth"]
    ) + balance / 2
    if (
        under < 70
        or m["armhole_depth"] - abs(balance) / 2 - m["shoulder_drop"] < 90
        or m["front_neck_depth"] >= front_limit - 15
        or m["back_neck_depth"] >= m["armhole_depth"] - balance / 2 - 15
    ):
        raise ValueError(
            "Check bodice length, neck depth and armhole depth. Need at least 70 mm below the armhole."
        )
    if abs(waist + average - bust) > 0.48 * under:
        raise ValueError(
            "Waist shaping exceeds the dartless block. Adjust waist/chest ease or bodice length."
        )
    for name, intake in zip(("Front", "Back"), intakes, strict=True):
        # Keep the underarm stations fixed. Translate the neck and full shoulder
        # together, then remeasure each armscye instead of extending the side seam.
        height = m["bodice_length"] + (balance / 2 if name == "Front" else -balance / 2)
        tip = height - m["shoulder_drop"]
        if balance:
            d.metrics[name.lower() + "_bodice_length"] = height
        depth = m[name.lower() + "_neck_depth"]
        # Move the side seam by opposite amounts at both levels. Side lengths,
        # total bust and each closed waist stay independent of the dart balance.
        flat = waist + intake
        side = bust + (intake - average)
        arm = [
            (side, under),
            (shoulder + 0.3 * (side - shoulder), under + 0.1 * (tip - under)),
            (shoulder - 0.08 * (side - shoulder), under + 0.40 * (tip - under)),
            (shoulder, tip),
        ]
        arm = _round_underarm(arm, m.get("underarm_rounding", 0))
        p = Piece(name, (-flat, 0))
        waist_edge(d, p, flat, 0, 1, dict(m, dart_intake=intake), under)
        p.edge("side_r", (side, under))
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
        d.metrics[name.lower() + "_armhole"] = p.length("arm_r")
    d.metrics.update(
        armhole=d.metrics["front_armhole"] + d.metrics["back_armhole"],
        finished_chest=4 * bust,
        finished_waist=4 * waist,
    )
    for edge in ("side", "shoulder"):
        d.sew("Front", edge + "_r", "Back", edge + "_l")
        d.sew("Front", edge + "_l", "Back", edge + "_r")


def sleeves(d: Draft, m: dict) -> None:
    attached = "Front" in d.pieces
    source = d.metrics if attached else m
    target = source["armhole"]
    front, back = source.get("front_armhole", 0), source.get("back_armhole", 0)
    if not front and not back:
        front = back = target / 2
    elif not front or not back or abs(front + back - target) > 0.01:
        raise ValueError("Supply front_armhole and back_armhole together, summing to armhole.")
    ratio = m.get("cap_ratio", 1)
    front, back = front * ratio, back * ratio
    if ratio != 1:
        d.finishing.append(
            "The two cap arcs deliberately differ from their armholes. Test stretch and recovery "
            "on both sides of the shoulder before accepting these seam lengths."
        )
    half = (m["upper_arm"] + m["arm_ease"]) / 2
    cuff = m["cuff"] / 2
    length = m["sleeve_length"]

    def cap(width, h):
        return [(width, 0), (0.73 * width, 0.19 * h), (0.39 * width, 0.79 * h), (0, h)]

    # The spline is linear in both coordinates. Scale the chord vectors of
    # one unit sample instead of resampling control points on every trial.
    unit = sample_spline(cap(1, 1))
    spans = [(c - a, d - b) for (a, b), (c, d) in zip(unit, unit[1:], strict=False)]

    def arc(width, h):
        return sum(hypot(x * width, y * h) for x, y in spans)

    def solve_front(h):
        if front == back:
            return 0.0
        # Moving only the crown keeps underarms level and side seams equal.
        # At a fixed height the front arc grows with horizontal reach.
        left, right = -half, half
        for _ in range(24):
            shift = (left + right) / 2
            if arc(half + shift, h) < front:
                left = shift
            else:
                right = shift
        return (left + right) / 2

    # Increasing height shortens the reach needed for the front, which
    # lengthens the back monotonically. Reject any impossible split below.
    lo, hi = 20.0, min(length - 45, half * 1.25)
    for _ in range(24):
        h = (lo + hi) / 2
        if arc(half - solve_front(h), h) < back:
            lo = h
        else:
            hi = h
    h = (lo + hi) / 2
    shift = solve_front(h)
    if (
        half - abs(shift) < 0.01
        or max(abs(arc(half + shift, h) - front), abs(arc(half - shift, h) - back)) > 0.001
    ):
        raise ValueError(
            f"Cannot match {target:.1f} mm armhole with this upper_arm, arm_ease and sleeve_length. Check sleeve dimensions and front/back split."
        )
    if abs(cuff - half) > 0.65 * (length - h):
        raise ValueError(
            "Cuff taper too steep. Increase sleeve_length or use a cuff closer to the upper sleeve circumference."
        )
    p = Piece("SleeveR", (-cuff, h - length))
    p.edge("cuff", (cuff, h - length))
    p.edge("side_back", (half, 0))
    p.edge("cap_back", *((shift + x, y) for x, y in cap(half - shift, h)[1:]))
    p.edge("cap_front", *((shift - x, y) for x, y in cap(half + shift, h)[-2::-1]))
    p.edge("side_front", p.start)
    d.add(p, p.mirror("SleeveL"))
    cap_front, cap_back = p.length("cap_front"), p.length("cap_back")
    d.metrics.update(
        cap_height=h,
        sleeve_cap=cap_front + cap_back,
        finished_upper_arm=half * 2,
        cap_front=cap_front,
        cap_back=cap_back,
    )
    for side, opposite in (("r", "l"), ("l", "r")):
        name = "Sleeve" + side.upper()
        d.sew(name, "side_front", name, "side_back")
        if attached:
            d.sew("Front", "arm_" + side, name, "cap_front", gather=ratio != 1)
            d.sew("Back", "arm_" + opposite, name, "cap_back", gather=ratio != 1)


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
