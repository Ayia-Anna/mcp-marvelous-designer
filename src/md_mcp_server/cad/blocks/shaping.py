"""Transform existing waist suppression without changing the neckline or armscye."""

from math import atan, cos, hypot, sin

from .draft import Piece


def reshape(d, m):
    mode = m["shaping"]
    if mode == "waist":
        return
    if not m["dart_intake"]:
        raise ValueError("Set dart_intake and dart_spacing to shape the bodice.")
    if mode == "side_bust":
        transfer(d, m)
    else:
        split(d, m, mode == "double_ended")


def transfer(d, m):
    """Pivot the lower outer sector about the measured bust point on both halves."""
    f, b = d.pieces["Front"], d.pieces["Back"]
    x, y = m["dart_spacing"] / 2, m["apex_above_waist"]
    w = m["dart_intake"]
    a, u = f.edges["side_r"][0]
    h = f.start[0] * -1
    if not 2 * w < y < u or a <= x + 25:
        raise ValueError("Set apex_above_waist using the measured bust point below the underarm.")
    angle = 2 * atan(w / (2 * y))
    c, s = cos(angle), sin(angle)

    def rotate(i, j):
        return (x + (i - x) * c + (j - y) * s, y - (i - x) * s + (j - y) * c)

    t = m["side_entry_ratio"]
    lip = (h + (a - h) * t, u * t)
    other = rotate(*lip)
    dx, dy = (lip[0] + other[0]) / 2 - x, (lip[1] + other[1]) / 2 - y
    dist = hypot(dx, dy)
    setback = m["apex_setback"]
    if dist < setback + 20:
        raise ValueError("Insufficient distance between side seam and bust point.")
    tip = (x + dx * setback / dist, y + dy * setback / dist)
    corner = rotate(h, 0)
    right = dict(lower_r=[other], dart_r_a=[tip], dart_r_b=[lip], upper_r=[(a, u)])
    f.start = (-corner[0], corner[1])
    f.edges = {
        "waist_l": [(-x + w / 2, 0)],
        "waist_center": [(x - w / 2, 0)],
        "waist_r": [corner],
        **right,
        **{k: v for k, v in f.edges.items() if k.startswith(("neck", "arm", "shoulder"))},
        "upper_l": [(-lip[0], lip[1])],
        "dart_l_a": [(-tip[0], tip[1])],
        "dart_l_b": [(-other[0], other[1])],
        "lower_l": [f.start],
    }
    middle = {k: v for k, v in b.edges.items() if k.startswith(("neck", "arm", "shoulder"))}
    b.edges = {
        **{k: v for k, v in b.edges.items() if k.startswith(("waist", "dart"))},
        "lower_r": [lip],
        "upper_r": [(a, u)],
        **middle,
        "upper_l": [(-lip[0], lip[1])],
        "lower_l": [b.start],
    }
    d.joins = [j for j in d.joins if not j[1].startswith("side_")]
    for suffix in ("upper", "lower"):
        d.sew("Front", suffix + "_r", "Back", suffix + "_l")
        d.sew("Front", suffix + "_l", "Back", suffix + "_r")
    d.metrics.pop("Front_flat_waist")
    d.metrics["side_intake"] = hypot(lip[0] - other[0], lip[1] - other[1])
    d.finishing.append(
        "Side dart transferred about measured apex. Check tip, grain and true the waist."
    )


def split(d, m, extended):
    """Split both shoulders and contour the two equal-length edges around each dart."""
    x, w = m["dart_spacing"] / 2, m["dart_intake"] / 2
    extension = m["lower_dart_length"] if extended else 0
    if extended and extension < 4 * w:
        raise ValueError("Increase lower_dart_length or reduce intake.")
    old = d.joins
    d.joins = []
    for face in ("Front", "Back"):
        p = d.pieces[face]
        shoulder, neck = p.chain("shoulder_r")
        split_at = tuple((a + b) / 2 for a, b in zip(shoulder, neck, strict=True))
        reach = m[face.lower() + "_dart_length"]
        if x >= shoulder[0] - 10 or reach >= split_at[1] - 30:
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
        curve = [(x - w * 0.4, reach * 0.55), (x, reach)]
        mid.edge("shape_r", *curve)
        mid.edge("split_r", split_at)
        mid.edge("shoulder_r", neck)
        mid.edge("neck", *p.edges["neck"])
        mid.edge("shoulder_l", (-split_at[0], split_at[1]))
        mid.edge("split_l", (-x, reach))
        mid.edge("shape_l", (-curve[0][0], curve[0][1]), (-x + w, 0))
        side.edge("split", (x, reach))
        side.edge("shape", (x + w * 0.4, reach * 0.55), (x + w, 0))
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
