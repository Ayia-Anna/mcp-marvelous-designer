"""Flat covers, corner seams, boxed upholstery and gathered panels."""

from .draft import Draft, Piece


def rectangle(name, width, height):
    p = Piece(name, (0, 0))
    p.edge("bottom", (width, 0))
    p.edge("right", (width, height))
    p.edge("top", (0, height))
    p.edge("left", p.start)
    return p


def sheet(d: Draft, m: dict) -> None:
    w = m["width"] + 2 * m["drop"]
    h = m["length"] + 2 * m["drop"]
    d.add(rectangle("Sheet", w, h))
    d.metrics.update(cut_width=w, cut_length=h)


def fitted_sheet(d: Draft, m: dict) -> None:
    w, h = m["width"], m["length"]
    t = m["depth"] + m["tuck"]
    p = Piece("Fitted", (0, -t))
    for edge, end in [
        ("foot", (w, -t)),
        ("se_a", (w, 0)),
        ("se_b", (w + t, 0)),
        ("right", (w + t, h)),
        ("ne_a", (w, h)),
        ("ne_b", (w, h + t)),
        ("head", (0, h + t)),
        ("nw_a", (0, h)),
        ("nw_b", (-t, h)),
        ("left", (-t, 0)),
        ("sw_a", (0, 0)),
        ("sw_b", p.start),
    ]:
        p.edge(edge, end)
    d.add(p)
    for corner in ("se", "ne", "nw", "sw"):
        d.sew(p.name, corner + "_a", p.name, corner + "_b")
    d.metrics.update(corner_notch=t, cut_width=w + 2 * t, cut_length=h + 2 * t)


def cover(d: Draft, m: dict) -> None:
    w, h = m["width"] + m["width_ease"], m["length"] + m["length_ease"]
    d.add(rectangle("Face", w, h), rectangle("Reverse", w, h))
    for a, b in (("top", "top"), ("left", "right"), ("right", "left")):
        d.sew("Face", a, "Reverse", b)
    d.metrics.update(opening=w, finished_length=h)


def box(d: Draft, m: dict, closed: bool) -> None:
    w, h, t = m["width"], m["length"], m["depth"]
    d.add(rectangle("Top", w, h))
    if closed:
        d.add(rectangle("Base", w, h))
    # Walk counterclockwise around the top. The underside faces the opposite way.
    ring = [
        ("Front", w, "bottom", "top"),
        ("Right", h, "right", "right"),
        ("Back", w, "top", "bottom"),
        ("Left", h, "left", "left"),
    ]
    for i, (name, span, top, bottom) in enumerate(ring):
        d.add(rectangle(name, span, t))
        d.sew("Top", top, name, "top")
        if closed:
            d.sew("Base", bottom, name, "bottom")
        d.sew(name, "right", ring[(i + 1) % 4][0], "left")
    d.metrics.update(perimeter=2 * (w + h), gusset_height=t)


def cushion(d, m):
    box(d, m, True)


def slipcover(d, m):
    box(d, m, False)


def curtain(d: Draft, m: dict) -> None:
    count = int(m["panels"])
    span = m["track_width"] / count
    flat = span * m["fullness"]
    for n in range(1, count + 1):
        panel = f"Panel{n}"
        d.add(rectangle(panel, flat, m["drop_length"]))
        if m["header_height"] > 0:
            header = f"Header{n}"
            d.add(rectangle(header, span, m["header_height"]))
            d.sew(panel, "top", header, "bottom", gather=True)
    d.metrics.update(flat_panel_width=flat, track_per_panel=span, flat_total_width=flat * count)
