"""An open-neck raglan whose sleeve heads and body form one gathered ring."""

from math import dist

from . import channels
from .draft import Draft, Piece

_CASINGS = {
    "Opening": ("opening_upper", "opening_lower"),
    "Belt": ("belt_upper", "belt_lower"),
    "Join": ("join_upper", "waist"),
}


def _band(host: Piece, suffix: str, width: float) -> Piece:
    top, lower = _CASINGS[suffix]
    upper = dist(*host.guides[top]) / 2
    bottom = (host.length(lower) if lower == "waist" else dist(*host.guides[lower])) / 2
    piece = Piece(host.name + suffix, (-bottom, 0))
    piece.edge("bottom", (bottom, 0))
    piece.edge("right", (upper, width))
    piece.edge("top", (-upper, width))
    piece.edge("left", piece.start)
    return piece


_RING = ("Front", "SleeveL", "Back", "SleeveR")


def shell(d: Draft, m: dict):
    chest = (m["chest"] + m["chest_ease"]) * m["body_fullness"]
    arm = (m["upper_arm"] + m["arm_ease"]) * m["sleeve_fullness"]
    target = m["waist"] + m["waist_ease"]
    if chest < target:
        raise ValueError("Increase body_fullness to cover the eased waist before gathering.")
    inset = m["raglan_inset"]
    rise = m["armhole_depth"] - m["neck_drop"]
    trunk = m["bodice_length"] - m["armhole_depth"]
    sleeve = m["underarm_length"]
    turn = m["turn_depth"]
    rim = m["edge_allowance"]
    gap = m["channel_width"]
    waist = m["waist_depth"]
    cuff = m["cuff_depth"]
    if rise < rim + gap + 10 or 2 * inset + 30 > min(chest / 2, arm):
        raise ValueError(
            "Leave a usable top opening and keep both rows above the underarm. Check raglan_inset and neck_drop."
        )
    if not gap + 6 <= waist <= trunk - gap - 10:
        raise ValueError("Keep both waist channels separate and below the armhole.")
    if not turn + 5 <= cuff <= sleeve - 8:
        raise ValueError("Keep cuff_depth above the return and below the underarm.")
    for role in _RING:
        is_arm = role.startswith("Sleeve")
        half = arm / 2 if is_arm else chest / 4
        side = sleeve if is_arm else trunk
        y = -turn if is_arm else 0
        top = side + rise
        p = Piece(role, (-half, y))
        p.edge("cuff_edge" if is_arm else "waist", (half, y))
        p.edge("side_r", (half, side))
        p.edge("raglan_r", (half - inset, top))
        p.edge("opening", (-half + inset, top))
        p.edge("raglan_l", (-half, side))
        p.edge("side_l", p.start)
        for label, drop in [("opening_upper", rim), ("opening_lower", rim + gap)]:
            limit = half - inset * (1 - drop / rise) - 1
            p.guide(label, (-limit, top - drop), (limit, top - drop))
        if is_arm:
            p.guide("cuff", (-half + 1, cuff), (half - 1, cuff))
            if turn:
                channels.add_return(d, p, arm, turn, y)
        else:
            for label, h in (
                ("belt_upper", waist + gap),
                ("belt_lower", waist),
                ("join_upper", gap),
            ):
                p.guide(label, (-half + 1, h), (half - 1, h))
        d.add(p)
    for k, role in enumerate(_RING):
        d.sew(role, "raglan_r", _RING[(k + 1) % 4], "raglan_l")
        d.sew(role, "side_r", role if role.startswith("Sleeve") else _RING[(k + 2) % 4], "side_l")
    if m["casings"]:
        for suffix, hosts in (
            ("Opening", _RING),
            ("Belt", ("Front", "Back")),
            ("Join", ("Front", "Back")),
        ):
            d.add(*(_band(d.pieces[r], suffix, gap) for r in hosts))
            for k, role in enumerate(hosts):
                d.sew(role + suffix, "right", hosts[(k + 1) % len(hosts)] + suffix, "left")
    d.metrics.update(
        flat_half_waist=chest / 2,
        waist_target=target,
        flat_sleeve=arm,
        opening_upper=sum(dist(*d.pieces[r].guides["opening_upper"]) for r in _RING),
        opening_lower=sum(dist(*d.pieces[r].guides["opening_lower"]) for r in _RING),
        raglan_seam=d.pieces["Front"].length("raglan_r"),
    )
    d.finishing.extend(
        [
            "Arrange the four opening segments around the torso and arms before loading the ring. "
            "Measure opening, upper waist and cuffs separately. Verify shoulder support and movement.",
            "The channel plan is a proposal. Check actual guide indices and directions before adding seams. "
            "Use md_plan_elastic_channel for each zone. Adjacent rows are parallel, not cumulative. "
            "Inspect the waist join on all layers before contraction. No elastic applied.",
        ]
    )


def channel_plan(d: Draft):
    rows, joins = [], []
    for role in _RING:
        p = d.pieces[role]
        for label, line in p.guides.items():
            if label not in ("turnback", "hem_fold"):
                rows.append(dict(role=role, guide=label, cut_length_mm=round(dist(*line), 3)))
        if "turnback" in p.guides:
            joins.extend(channels.return_plan(role, "cuff_edge")["pending_joins"])
        if "waist" in p.edges:
            rows.append(dict(role=role, edge="waist", cut_length_mm=round(p.length("waist"), 3)))
        for suffix, (upper, lower) in _CASINGS.items():
            band = role + suffix
            if band not in d.pieces:
                continue
            joins.append(
                channels.join(
                    "casing", channels.guide(role, upper), channels.edge(band, "top"), reverse=True
                )
            )
            lower_ref = (
                channels.edge(role, lower) if lower == "waist" else channels.guide(role, lower)
            )
            joins.append(
                channels.join(
                    "casing", lower_ref, channels.edge(band, "bottom"), shared=lower == "waist"
                )
            )
    return dict(rows=rows, pending_joins=joins, elastic_applied=False, internal_seams_applied=False)
