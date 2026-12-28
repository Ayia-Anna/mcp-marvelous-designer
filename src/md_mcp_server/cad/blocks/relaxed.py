"""Shoulder extension, matched cap arcs and removable finishes."""

from math import hypot

from . import channels, hood, neckline, upper
from .draft import Draft, Piece

_POCKET_MOUNTS = ("bottom", "right", "top", "left")


def _band(name, span, height):
    if min(span, height) < 8:
        raise ValueError("Allow at least 8 mm for a band or set its height to zero.")
    p = Piece(name, (-span / 2, 0))
    p.edge("free", (span / 2, 0))
    p.edge("right", (span / 2, height))
    p.edge("mount", (-span / 2, height))
    p.edge("left", p.start)
    return p


def _bands(d, m):
    if m["cuff_height"]:
        width = m["cuff"] * m["cuff_ratio"]
        for side in ("R", "L"):
            p = _band("Cuff" + side, width, m["cuff_height"])
            d.add(p)
            d.sew(p.name, "left", p.name, "right")
            d.sew("Sleeve" + side, "cuff", p.name, "mount", gather=m["cuff_ratio"] != 1)
        d.metrics["cuff_opening"] = width
    if m["hem_height"]:
        for face in ("Front", "Back"):
            span = d.pieces[face].length("waist") * m["hem_ratio"]
            p = _band("Hem" + face, span, m["hem_height"])
            d.add(p)
            d.sew(face, "waist", p.name, "mount", gather=m["hem_ratio"] != 1)
        d.sew("HemFront", "right", "HemBack", "left")
        d.sew("HemFront", "left", "HemBack", "right")
        d.metrics["hem_opening"] = sum(d.pieces[k].length("free") for k in ("HemFront", "HemBack"))
    if m["hem_height"] or m["cuff_height"]:
        d.finishing.append(
            "Single-layer bands. Verify hand and hip passage with recoverable stretch. "
            "Check each band separately before adding a return or a second layer."
        )


def _pocket(d, m):
    front = d.pieces["Front"]
    half = m["pocket_width"] / 2
    h, gap = m["pocket_height"], m["pocket_clearance"]
    if h + gap + 8 >= front.chain("side_r")[-1][1] or half + 8 > min(
        x for x, _ in front.chain("side_r")
    ):
        raise ValueError("Keep the pocket below the armholes and clear of side seams.")
    lip, side = half * 0.62, h * 0.36
    pocket = Piece("Pocket", (-half, 0))
    pocket.edge("bottom", (half, 0))
    pocket.edge("right", (half, side))
    pocket.edge("entry_r", (0.85 * half, 0.54 * h), (0.68 * half, 0.8 * h), (lip, h))
    pocket.edge("top", (-lip, h))
    pocket.edge("entry_l", (-0.68 * half, 0.8 * h), (-0.85 * half, 0.54 * h), (-half, side))
    pocket.edge("left", pocket.start)
    d.add(pocket)
    for label in _POCKET_MOUNTS:
        front.guide("pocket_" + label, *((x, y + gap) for x, y in pocket.chain(label)))
    d.metrics.update(pocket_entry=pocket.length("entry_r"), pocket_center_y=gap + h / 2)
    d.finishing.append(
        "Align the pocket to the front guides. Confirm internal indices and endpoints before "
        "adding the four pending seams. Leave both curved entry edges free and check hand access."
    )


def pocket_plan():
    joins = [
        channels.join(
            "patch_pocket",
            channels.guide("Front", "pocket_" + label),
            channels.edge("Pocket", label),
        )
        for label in _POCKET_MOUNTS
    ]
    return dict(rows=[], pending_joins=joins, elastic_applied=False, internal_seams_applied=False)


def shell(d: Draft, m: dict) -> None:
    run = (m["shoulder_span"] - m["neck_width"]) / 2
    drop = m["shoulder_drop"]
    if run <= 0:
        raise ValueError("Check neck width against the measured shoulder span.")
    length = hypot(run, drop)
    scale = 1 + m["shoulder_extension"] / length
    cut = dict(
        m,
        shoulder_span=m["neck_width"] + 2 * scale * run,
        shoulder_drop=scale * drop,
        bodice_length=m["bodice_length"] + m["body_extension"],
        armhole_depth=m["armhole_depth"] + m["armhole_ease"],
    )
    upper.bodice(d, cut)
    d.metrics["body_hem"] = d.metrics.pop("finished_waist")
    upper.sleeves(d, cut)
    d.metrics.update(
        shoulder_seam=length * scale,
        shoulder_out=run * (scale - 1),
        shoulder_down=drop * (scale - 1),
        cap_difference=d.metrics["sleeve_cap"] - d.metrics["armhole"],
        underarm_length=m["sleeve_length"] - d.metrics["cap_height"],
        outer_reach=length * scale + m["sleeve_length"] + m["cuff_height"],
    )
    _bands(d, m)
    if m["hood_enabled"]:
        neckline.partition(d, dict(neck_partition="both", front_neck_shape="round"))
        hood.add_hood(d, m)
    elif m["hood_lining"]:
        raise ValueError("A hood lining requires hood_enabled=1.")
    if m["pocket_enabled"]:
        _pocket(d, m)
    d.finishing.append(
        "Check cap height and underarm length after moving the shoulder. Compare neck-to-wrist "
        "reach and shoulder seam position with the intended pose. Check the body hem against "
        "the torso at its actual height."
    )
