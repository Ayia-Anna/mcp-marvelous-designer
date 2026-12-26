"""Developed widths, signed fold instructions and actual matched waist tucks."""

from math import sqrt

from .draft import Piece
from .home import rectangle
from .triplets import triplet_panel


def pleat_grid(d, m):
    """Native three-segment workflow. Leave the attachment edge available."""
    pitch, length = m["pitch"], m["length"]
    if m["grid_mode"] == "triplet":
        triplet_panel(d, m, pitch, length, m["repeat_count"])
        return
    n = 3 * m["repeat_count"]
    if pitch * n > 15000:
        raise ValueError("Split the panel into shorter groups of repeats.")
    panel = Piece("Panel", (0, 0))
    for i in range(1, n + 1):
        panel.edge(f"bottom_{i}", (i * pitch, 0))
        if i < n:
            panel.guide(f"line_{i}", (i * pitch, 0), (i * pitch, length))
    panel.edge("right", (n * pitch, length))
    for i in range(n, 0, -1):
        panel.edge(f"top_{i}", ((i - 1) * pitch, length))
    panel.edge("left", panel.start)
    d.add(panel)
    d.metrics.update(flat_panel_width=pitch * n, nominal_support_length=pitch * n / 3)
    d.finishing.extend(
        [
            "Flat guides only. Check all endpoints against boundary split points in md_capture_views.",
            "In MD apply Pleats Fold across the lines, check face and reverse direction, then use Pleats Sewing in groups of three. Recheck native angles before simulation.",
        ]
    )


def section(kind, pitch, depth):
    """One repeat in (advance, relief) mm. Ideal hinge model, zero thickness."""
    if kind == "accordion":
        z = sqrt((pitch / 2 + depth) ** 2 - (pitch / 2) ** 2)
        return [(0, 0), (pitch / 2, z), (pitch, 0)]
    if kind in ("box", "inverted_box"):
        # Two symmetric underfolds and a flat central face. Each return has
        # length 1.1d and projection .9d, hence consumes exactly 2d.
        run = 0.9 * depth
        shoulder = pitch / 4 + run / 2
        z = sqrt((1.1 * depth) ** 2 - run**2) * (1 if kind == "box" else -1)
        return [
            (0, 0),
            (shoulder, 0),
            (shoulder - run, z),
            (pitch - shoulder + run, z),
            (pitch - shoulder, 0),
            (pitch, 0),
        ]
    signs = {"knife": [1], "knife_reverse": [-1]}[kind]
    # Finite opening of a flat tuck. Combine both parallel face runs as one
    # triangle side, solve its projection, then split it around the return.
    run = pitch / len(signs)
    face, hidden = run + 0.90 * depth, 1.10 * depth
    u = (run**2 + face**2 - hidden**2) / (2 * run)
    z = sqrt(face**2 - u**2)
    path = [(0, 0)]
    for i, sign in enumerate(signs):
        x = i * run
        path.extend([(x + u / 2, sign * z / 2), (x + run - u / 2, -sign * z / 2), (x + run, 0)])
    return path


def folded_mesh(plan, length):
    """Extruded reference panel, in mm. No avatar, physics or native crease assignment."""
    profile = [(0.0, 0.0)]
    pitch = plan.get("reference_pitch_mm", plan["pitch_mm"])
    for repeat in range(plan["count"]):
        profile.extend((repeat * pitch + x, z) for x, z in plan["section_mm"][1:])
    vertices = [[round(x, 5), y, round(z, 5)] for x, z in profile for y in (0, length)]
    return dict(
        vertices_mm=vertices,
        quads=[[i, i + 2, i + 3, i + 1] for i in range(0, len(vertices) - 2, 2)],
        index_base=0,
        description="Open fold section extruded along grain, reference only",
    )


def _waist(d, panel, band, span, depth, n):
    """Stitch each doubled return to itself and only exposed intervals to the band."""
    edges = {}
    x = 0
    for i in range(n + 1):
        if i:
            for leg in ("a", "b"):
                x += depth
                edges[f"return_{i}_{leg}"] = x
            d.sew(panel.name, f"return_{i}_a", panel.name, f"return_{i}_b")
        end = span if i == n else span * (i + 0.5) / n
        label = f"run_{i}"
        edges[label] = end + 2 * i * depth
        x = edges[label]
        d.sew(panel.name, label, band.name, label)
    # Panel top is traversed right-to-left, band bottom left-to-right.
    starts = [0, *list(edges.values())[:-1]]
    top = {
        k: [(x, panel.edges["right"][0][1])]
        for k, x in reversed(list(zip(edges, starts, strict=True)))
    }
    panel.edges = {
        "bottom": panel.edges["bottom"],
        "right": panel.edges["right"],
        **top,
        "left": panel.edges["left"],
    }
    band.edges.pop("bottom")
    band.edges = {
        **{f"run_{i}": [(span if i == n else span * (i + 0.5) / n, 0)] for i in range(n + 1)},
        **band.edges,
    }


def pleats(d, m):
    if m["waist_finish"] == "triplet":
        span = m["waist"] + m["waist_ease"]
        count = m["pleat_count"]
        pitch = (span + m["triplet_ease"]) / count
        if m["pleat_type"] not in ("knife", "knife_reverse"):
            raise ValueError("Triplets require knife or knife_reverse folds.")
        if pitch < 15 or m["triplet_ease"] > 0.12 * span:
            raise ValueError("Allow at least 15 mm per folded repeat and at most 12% triplet_ease.")
        if pitch * 3 * count < m["hip"] + m["hip_ease"]:
            raise ValueError("The unfolded skirt is narrower than the finished hip.")
        triplet_panel(d, m, pitch, m["skirt_length"], count, waist=span)
        return
    span = (m["waist"] + m["waist_ease"]) / 2
    count, depth, length = m["pleats_per_panel"], m["pleat_depth"], m["skirt_length"]
    kind = m["pleat_type"]
    tucked = m["waist_finish"] == "tucks"
    pairs = 2 if kind in ("box", "inverted_box") else 1
    n = count * pairs
    pitch = span / count
    flat = span + 2 * n * depth
    if span / n < 15 or (kind != "accordion" and depth > span / n):
        raise ValueError("Reduce pleat_depth or repeat count. Allow at least 15 mm per fold pair.")
    if flat * 2 < m["hip"] + m["hip_ease"]:
        raise ValueError("The unfolded skirt is narrower than the finished hip.")
    if kind == "accordion" and tucked:
        raise ValueError("Accordion folds require a continuous waist finish.")
    for side in ("Front", "Back"):
        panel = rectangle("Pleats" + side, flat, length)
        band = rectangle("Band" + side, span, m["band_height"])
        for i in range(n):
            reverse = (
                kind == "knife_reverse"
                or (kind == "box" and i % 2 == 0)
                or (kind == "inverted_box" and i % 2 == 1)
            )
            start = (span / n + 2 * depth) * i + span / n / 2
            if kind == "accordion":
                marks = [("ridge", (i + 0.5) * flat / n)]
                if i:
                    marks.insert(0, ("valley", i * flat / n))
            else:
                # In the reverse direction the return starts at the opposite leg.
                inset = 0.45 * depth
                labels = ("valley", "ridge") if reverse else ("ridge", "valley")
                marks = [(labels[0], start + inset), (labels[1], start + 2 * depth - inset)]
            for label, x in marks:
                panel.guide(f"{label}_{i + 1}", (x, 2), (x, length - 2))
        d.pleat_plans[panel.name] = dict(
            type=kind,
            count=count,
            pitch_mm=pitch,
            depth_mm=depth,
            take_up_mm=2 * n * depth,
            folded_width_mm=span,
            flat_width_mm=flat,
            length_mm=length,
            guides=list(panel.guides),
            # MD Pleats Fold conventions viewed from the intended fabric face.
            suggested_angles_deg={
                label: 0 if label.startswith("ridge_") else 360 for label in panel.guides
            },
            waist_partner=band.name,
            fold_angles_applied=False,
            section_mm=section(kind, pitch, depth),
            waist_finish=m["waist_finish"],
        )
        d.add(panel, band)
        if tucked:
            _waist(d, panel, band, span, depth, n)
        else:
            d.sew(panel.name, "top", band.name, "bottom", gather=True)
    for base in ("Pleats", "Band"):
        d.sew(base + "Front", "right", base + "Back", "left")
        d.sew(base + "Front", "left", base + "Back", "right")
    d.metrics.update(visible_pitch=pitch, flat_panel_width=flat, finished_skirt_waist=2 * span)
    d.finishing.append(
        "Waist returns sewn."
        if tucked
        else "Gathered waist. Replace gathering before using native pleat sewing."
    )
    d.finishing.append(
        "Set fold angles in MD and check direction. The calculated section is a target only."
    )
    if kind.startswith("knife"):
        d.finishing.append(
            "Keep fold direction continuous around the support. Do not mirror the second panel unless the pleats intentionally reverse."
        )
    d.finishing.append(
        "Review the rear and side at the fullest section. Flat width does not guarantee usable room with returns held closed. Release temporary stiffening before fit approval."
    )
