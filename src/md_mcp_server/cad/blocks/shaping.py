"""Transform existing waist suppression without changing the neckline or armscye."""

from math import atan, cos, dist, hypot, sin, sqrt

from .darts import dart_edges, shoulder_darts
from .draft import Piece


def reshape(d, m):
    mode = m["shaping"]
    front = m.get("front_dart_intake", m["dart_intake"])
    back = m.get("back_dart_intake", m["dart_intake"])
    shoulder = m.get("back_shoulder_intake", 0)
    ratio = m.get("transfer_ratio", 1)
    if mode != "side_bust" and ratio != 1:
        raise ValueError("Set shaping=side_bust to use transfer_ratio.")
    if mode == "side_bust" and ratio:
        if not front:
            raise ValueError("Set a front dart_intake before side transfer.")
        transfer(d, m)
    elif mode in ("princess", "double_ended"):
        if not (front or back):
            raise ValueError("Set dart_intake and dart_spacing to shape the bodice.")
        if shoulder:
            raise ValueError(
                "Shoulder panel seams and a separate back shoulder dart share the same edge."
            )
        split(d, m, mode == "double_ended")
    if shoulder:
        shoulder_darts(d, m)
    if correction := m.get("hem_balance", 0):
        for face, drop in (("Front", correction / 2), ("Back", -correction / 2)):
            level_hem(d, face, drop, m.get("dart_curve", 0))


def level_hem(d, face, drop, curve):
    """Move a free hem at its darts. Preserve the sewn length and side stations."""
    p = d.pieces[face]
    partial = "waist_dart_r_a" in p.edges
    tag = "waist_dart_" if partial else "dart_"
    if "waist_center" not in p.edges or (not partial and "waist_end" not in p.edges):
        raise ValueError("hem_balance requires retained waist darts on both faces.")
    left, right = ("waist_l", "waist_r") if partial else ("waist_outer", "waist_end")
    # The centre segment translates. Swing each outer segment about its
    # side-seam endpoint until both feet have descended by the same amount.
    a, tip = p.chain(tag + "r_a")[0], p.edges[tag + "r_a"][-1]
    b, corner = p.chain(right)
    span = dist(b, corner)
    dy = b[1] - drop - corner[1]
    if abs(dy) > 0.5 * span or abs(drop) > min(span / 4, dist(a, tip) / 4):
        raise ValueError("Reduce hem_balance relative to the outer edge and dart length.")
    inner = a[0], a[1] - drop
    outer = corner[0] - sqrt(span**2 - dy**2), b[1] - drop
    width = dist(inner, outer)
    if outer[0] - inner[0] < 2 or abs(width - dist(a, b)) > 0.25 * dist(a, b):
        raise ValueError("Hem correction would consume or distort the waist dart.")
    # Preserve the original tip height. Its x coordinate is determined by
    # the perpendicular bisector of the corrected mouth.
    x = (inner[0] + outer[0]) / 2 - (outer[1] - inner[1]) * (tip[1] - (inner[1] + outer[1]) / 2) / (
        outer[0] - inner[0]
    )
    new_tip = (x, tip[1])
    if abs(x - tip[0]) > width or dist(inner, new_tip) < 2 * width:
        raise ValueError("Check dart depth and setback before leveling the hem.")

    def mirror(pt):
        return -pt[0], pt[1]

    p.edges[left] = [mirror(outer)]
    p.edges["waist_center"] = [inner]
    p.edges.update(dart_edges(tag + "r", inner, new_tip, outer, curve))
    p.edges.update(dart_edges(tag + "l", mirror(outer), mirror(new_tip), mirror(inner), curve))
    d.metrics[face + "_flat_waist"] = d.metrics[face + "_closed_waist"] + 2 * width
    d.metrics[face.lower() + "_waist_intake"] = width
    d.metrics[face.lower() + "_hem_drop"] = drop
    d.finishing.append(f"{face}: true the closed dart at the free hem and recheck balance.")


def transfer(d, m):
    """Pivot the lower outer sector about the measured bust point on both halves."""
    f, b = d.pieces["Front"], d.pieces["Back"]
    x, y = m["dart_spacing"] / 2, m["apex_above_waist"]
    w = m.get("front_dart_intake", m["dart_intake"])
    ratio = m.get("transfer_ratio", 1)
    curve = m.get("dart_curve", 0)
    a, u = f.edges["side_r"][0]
    h = f.start[0] * -1
    if not 2 * w < y < u or a <= x + 25:
        raise ValueError("Set apex_above_waist using the measured bust point below the underarm.")
    angle = ratio * 2 * atan(w / (2 * y))
    c, s = cos(angle), sin(angle)

    def rotate(i, j):
        return (x + (i - x) * c + (j - y) * s, y - (i - x) * s + (j - y) * c)

    t = m["side_entry_ratio"]
    lip = (h + (a - h) * t, u * t)
    other = rotate(*lip)
    side_width = hypot(lip[0] - other[0], lip[1] - other[1])
    if side_width < 1:
        raise ValueError("Side intake is too small. Increase transfer_ratio or use a waist dart.")
    dx, dy = (lip[0] + other[0]) / 2 - x, (lip[1] + other[1]) / 2 - y
    dist = hypot(dx, dy)
    setback = m["apex_setback"]
    if dist < setback + 20:
        raise ValueError("Insufficient distance between side seam and bust point.")
    tip = (x + dx * setback / dist, y + dy * setback / dist)
    corner = rotate(h, 0)

    def mirror(p):
        return -p[0], p[1]

    # Both mouths lie on circles centred at the same measured apex. The
    # intake to retain is a chord, not the original width times (1-ratio).
    inner = (x - w / 2, 0)
    outer = rotate(x + w / 2, 0)
    residual = hypot(outer[0] - inner[0], outer[1] - inner[1]) if ratio < 1 else 0
    left_waist, right_waist = {}, {}
    if ratio < 1:
        mid = ((inner[0] + outer[0]) / 2, (inner[1] + outer[1]) / 2)
        distance = hypot(x - mid[0], y - mid[1])
        reach = m["front_dart_length"]
        if residual < 1 or not 2 * residual <= reach <= distance - 5:
            raise ValueError(
                "Check front_dart_length and transfer_ratio. Retain at least 1 mm of intake and stop short of the apex."
            )
        waist_tip = (
            mid[0] + reach * (x - mid[0]) / distance,
            mid[1] + reach * (y - mid[1]) / distance,
        )
        left_waist = dart_edges(
            "waist_dart_l", mirror(outer), mirror(waist_tip), mirror(inner), curve
        )
        right_waist = dart_edges("waist_dart_r", inner, waist_tip, outer, curve)
        for suffix in ("l", "r"):
            d.sew("Front", f"waist_dart_{suffix}_a", "Front", f"waist_dart_{suffix}_b")
    f.start = (-corner[0], corner[1])
    f.edges = {
        "waist_l": [mirror(outer if residual else inner)],
        **left_waist,
        "waist_center": [inner],
        **right_waist,
        "waist_r": [corner],
        "lower_r": [other],
        **dart_edges("dart_r", other, tip, lip, curve),
        "upper_r": [(a, u)],
        **{k: v for k, v in f.edges.items() if k.startswith(("neck", "arm", "shoulder"))},
        "upper_l": [mirror(lip)],
        **dart_edges("dart_l", mirror(lip), mirror(tip), mirror(other), curve),
        "lower_l": [f.start],
    }
    middle = {k: v for k, v in b.edges.items() if k.startswith(("neck", "arm", "shoulder"))}
    back_side = b.chain("side_r")
    back_lip = tuple(i + (j - i) * t for i, j in zip(*back_side, strict=True))
    b.edges = {
        **{k: v for k, v in b.edges.items() if k.startswith(("waist", "dart"))},
        "lower_r": [back_lip],
        "upper_r": [back_side[-1]],
        **middle,
        "upper_l": [mirror(back_lip)],
        "lower_l": [b.start],
    }
    d.joins = [j for j in d.joins if not j[1].startswith("side_")]
    for suffix in ("upper", "lower"):
        d.sew("Front", suffix + "_r", "Back", suffix + "_l")
        d.sew("Front", suffix + "_l", "Back", suffix + "_r")
    if residual:
        d.metrics["Front_flat_waist"] = d.metrics["Front_closed_waist"] + 2 * residual
    else:
        d.metrics.pop("Front_flat_waist")
    d.metrics.update(side_intake=side_width, front_waist_intake=residual)
    d.finishing.append(
        "Close the retained waist and side darts separately. Check both tips against the measured apex."
        if residual
        else "Side dart transferred about measured apex. Check tip, grain and true the waist."
    )


def split(d, m, extended):
    """Split both shoulders and contour the two equal-length edges around each dart."""
    x = m["dart_spacing"] / 2
    extension = m["lower_dart_length"] if extended else 0
    old = d.joins
    d.joins = []
    for face in ("Front", "Back"):
        w = m.get(face.lower() + "_dart_intake", m["dart_intake"]) / 2
        if extended and extension < 4 * w:
            raise ValueError("Increase lower_dart_length or reduce intake.")
        p = d.pieces[face]
        shoulder, neck = p.chain("shoulder_r")
        split_at = tuple((a + b) / 2 for a, b in zip(shoulder, neck, strict=True))
        reach = m[face.lower() + "_dart_length"]
        if x >= min(shoulder[0], -p.start[0] - w) - 10 or reach >= split_at[1] - 30:
            raise ValueError("Check the dart position against the shoulder.")
        mid = Piece(face, (-x + w, 0))
        side = Piece(face + "PanelR", (x + w, 0))
        if extended:
            mid.start = (-x, -extension)
            mid.edge("hem", (x, -extension))
            mid.edge("lower_r", (x - w, 0))
            side.start = (x, -extension)
            side.edge("hem", (-p.start[0] + m["lower_flare"], -extension))
            side.edge("extension", (-p.start[0], 0))
        else:
            mid.edge("waist", (x - w, 0))
            side.edge("waist", (-p.start[0], 0))
        side.edge("side", *p.edges["side_r"])
        side.edge("arm", *p.edges["arm_r"])
        side.edge("shoulder", split_at)
        bow = w * (0.4 - 2 * m.get("dart_curve", 0))
        curve = [(x - bow, reach * 0.55), (x, reach)]
        mid.edge("shape_r", *curve)
        mid.edge("split_r", split_at)
        mid.edge("shoulder_r", neck)
        mid.edge("neck", *p.edges["neck"])
        mid.edge("shoulder_l", (-split_at[0], split_at[1]))
        mid.edge("split_l", (-x, reach))
        mid.edge("shape_l", (-curve[0][0], curve[0][1]), (-x + w, 0))
        side.edge("split", (x, reach))
        side.edge("shape", (x + bow, reach * 0.55), (x + w, 0))
        if extended:
            mid.edge("lower_l", mid.start)
            side.edge("lower", side.start)
        d.pieces[face] = mid
        d.add(side, side.mirror(face + "PanelL"))
        for suffix in "rl":
            for label in ["shape", "split", "lower"] if extended else ["shape", "split"]:
                d.sew(face, label + "_" + suffix, face + "Panel" + suffix.upper(), label)

    def target(name, edge):
        if name in ("Front", "Back") and edge.startswith(("arm_", "side_")):
            return name + "Panel" + edge[-1].upper(), edge[:-2]
        return name, edge

    for a, e, b, f, g, o in old:
        if a in ("Front", "Back") and e.startswith("dart_"):
            continue
        d.joins.append((*target(a, e), *target(b, f), g, o))
    for front_side, back_side in (("R", "L"), ("L", "R")):
        for label in ["shoulder", "extension"] if extended else ["shoulder"]:
            d.sew("FrontPanel" + front_side, label, "BackPanel" + back_side, label)
    d.finishing.append("Panel seams absorb waist intake. Inspect the transition through the apex.")
