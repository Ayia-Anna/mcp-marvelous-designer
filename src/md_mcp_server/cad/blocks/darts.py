"""Paired, cut-out waist darts on a horizontal edge, with sewn dart legs."""

from .draft import Draft, Piece


def waist_edge(
    d: Draft, p: Piece, half_flat: float, y: float, inward: int, m: dict, clearance: float
):
    """inward=+1 at a bodice bottom, -1 at a skirt top (CCW traversal)."""
    width = m.get("dart_intake", 0)
    if not width:
        p.edge("waist", (inward * half_flat, y))
        return
    reach = m["front_dart_length" if p.name.endswith("Front") else "back_dart_length"]
    distance = m["dart_spacing"] / 2
    if not 5 <= width < min(2 * distance - 10, 2 * (half_flat - distance - 10)):
        raise ValueError(
            "Check dart_intake and dart_spacing. Keep the dart legs clear of centre and sides."
        )
    if not 2 * width <= reach <= clearance - 10:
        raise ValueError(
            "Dart length must be at least twice the intake and stop before hip or armhole level."
        )
    for index, x in enumerate((-inward * distance, inward * distance)):
        tag = "dart_l" if x < 0 else "dart_r"
        p.edge("waist_outer" if not index else "waist_center", (x - inward * width / 2, y))
        p.edge(tag + "_a", (x, y + inward * reach))
        p.edge(tag + "_b", (x + inward * width / 2, y))
        d.sew(p.name, tag + "_a", p.name, tag + "_b")
    p.edge("waist_end", (inward * half_flat, y))
    d.metrics[p.name + "_flat_waist"] = 2 * half_flat
    d.metrics[p.name + "_closed_waist"] = 2 * (half_flat - width)
    d.finishing.append(
        f"{p.name}: inspect both dart tips and true the closed waist before cutting."
    )
