"""Equal-interval knife folds on a free panel or a closed waistband."""

from math import sqrt

from .draft import Draft, Piece


def _support(d, waist, height, count):
    """Turn a double-height band over its midline. Keep open sides distinct."""
    band = Piece("Band", (0, 0))
    for i in range(count):
        band.edge(f"base_{i + 1}", (waist * (i + 1) / count, 0))
    band.edge("right", (waist, height))
    band.edge("right_inner", (waist, 2 * height))
    for i in reversed(range(count)):
        band.edge(f"inner_{i + 1}", (waist * i / count, 2 * height))
    band.edge("left_inner", (0, height))
    band.edge("left", band.start)
    band.guide("turn", (0, height), (waist, height))
    d.add(band)
    for i in range(1, count + 1):
        d.sew("Band", f"inner_{i}", "Band", f"base_{i}")
        d.shared_supports.add(("Band", f"base_{i}"))
    for suffix in ("", "_inner"):
        d.sew("Band", "left" + suffix, "Band", "right" + suffix)
    d.metrics["finished_skirt_waist"] = waist


def _rectangle(role, width, height, stops, *, intervals=1):
    """Split matching side edges at the same heights, and the head in material order."""
    piece = Piece(role, (0, 0))
    piece.edge("bottom", (width, 0))
    for label, _, upper in stops:
        piece.edge("right_" + label, (width, upper))
    for i in reversed(range(intervals)):
        piece.edge(f"top_{i + 1}", (width * i / intervals, height))
    for label, lower, _ in reversed(stops):
        piece.edge("left_" + label, (0, lower))
    return piece


def _strips(m, length):
    width, gap = m["trim_width"], m["trim_gap"]
    for i in range(m["trim_count"]):
        above = m["trim_offset"] + i * (width + gap)
        if above < m["hem_turnback"] + 1 or above + width > length - m["lock_length"] - 1:
            raise ValueError("Keep trims between the turned hem and the free part below the locks.")
        # Allow a narrow free margin outside each line of stitching.
        low = m["hem_turnback"] + above
        inset = min(width / 8, 3)
        yield f"Trim{i + 1}", low + inset, low + width - inset, inset


def _join(kind, a, b, pairing="start_to_start"):
    return dict(kind=kind, first=a, second=b, pairing=pairing, turned=True)


def _line(piece, label):
    return dict(role=piece.name, guide=label, segment=0)


def _edge(piece, label):
    return dict(role=piece.name, edge=label)


def _add_strip(d, panel, role, low, high, inset, width, pending):
    height = high - low + 2 * inset
    stops = [
        ("lower", 0, inset),
        ("middle", inset, height - inset),
        ("upper", height - inset, height),
    ]
    strip = _rectangle(role, width, height, stops)
    d.add(strip)
    for side in ("left", "right"):
        edge = f"{side}_{role}"
        d.shared_supports.add((panel.name, edge))
        d.sew(panel.name, edge, role, f"{side}_middle", overlay=True)
    for label, y, strip_y in (("low", low, inset), ("high", high, height - inset)):
        guide = f"{role}_{label}"
        strip.guide(label, (0, strip_y), (width, strip_y))
        panel.guide(guide, (0, y), (width, y))
        pending.append(_join("trim", _line(panel, guide), _line(strip, label)))


def _returns(d, panel, count, reverse, waist, ease):
    for i in range(count):
        a, b, c = (f"top_{3 * i + j}" for j in (1, 2, 3))
        if reverse:
            a, c = c, a
        d.shared_supports.add((panel.name, b))
        d.sew(panel.name, a, panel.name, b)
        d.sew(panel.name, b, panel.name, c)
        if waist:
            d.shared_supports.add((panel.name, a))
            d.sew(panel.name, a, "Band", f"base_{i + 1}", gather=bool(ease))


def _creases(panel, count, pitch, height, m, reverse, pending):
    angles = {}
    lock, spacing, hem = m["lock_length"], m["crease_spacing"], m["hem_turnback"]
    # Work from the attachment edge towards the hem. Only the first fold of each
    # material repeat is paired with the next boundary over the locked span.
    for i in range(count):
        root = 3 * i
        start, sign = (root + 3, -1) if reverse else (root, 1)
        for step, kind in ((1, "ridge"), (2, "valley")):
            name = f"{kind}_{i + 1}"
            x = (start + step * sign) * pitch
            if lock and step == 1:
                panel.guide(name, (x, height), (x, height - lock), (x, hem))
                end = start + 3 * sign
                if end == 0 or end == 3 * count:
                    mate = _edge(panel, "left_lock" if reverse else "right_lock")
                    pairing = "start_to_start" if reverse else "start_to_end"
                else:
                    label = f"lock_{i + 1}"
                    panel.guide(label, (end * pitch, height), (end * pitch, height - lock))
                    mate = _line(panel, label)
                    pairing = "start_to_start"
                pending.append(_join("lock", _line(panel, name), mate, pairing))
            else:
                panel.guide(name, (x, height), (x, hem))
            angles[name] = m[f"{kind}_angle"]
            if spacing:
                # Keep names and insertion order in physical left/right order.
                # The angles travel with the fold when its direction is mirrored.
                for side, dx in (("l", -spacing), ("r", spacing)):
                    label = f"{name}_{side}"
                    panel.guide(label, (x + dx, height), (x + dx, hem))
                    flank = "lead" if dx * sign < 0 else "trail"
                    angles[label] = m[f"{kind}_{flank}_angle"]
    return angles


def _section(pitch, reverse):
    """Slightly opened returns with three equal cut lengths and a wider projected span."""
    relief = (-1 if reverse else 1) * pitch * 0.12
    face = sqrt(pitch**2 - relief**2)
    back = sqrt(pitch**2 - 4 * relief**2)
    return [(0, 0), (face, relief), (face - back, -relief), (2 * face - back, 0)]


def _seam_candidate(join, names, indices, edges):
    candidate = dict(pairing=join["pairing"])
    for key, suffix in (("first", "a"), ("second", "b")):
        endpoint = join[key]
        role = endpoint["role"]
        candidate[f"pattern_{suffix}"] = names[role]
        if "guide" in endpoint:
            candidate[f"internal_{suffix}"] = indices[role][endpoint["guide"]]
            candidate[f"edge_{suffix}"] = endpoint["segment"]
        else:
            candidate[f"edge_{suffix}"] = edges[role][endpoint["edge"]]
    return candidate


def _candidate_maps(draft):
    names = {p["ref"]: p["name"] for p in draft["patterns"]}
    indices = {
        role: {label: i for i, label in enumerate(labels)}
        for role, labels in draft["guide_labels"].items()
    }
    return names, indices, draft["edge_ids"]


def _bind_joins(plan, maps):
    for join in plan["pending_joins"]:
        join["seam_candidate"] = _seam_candidate(join, *maps)


def bind_channel_candidates(draft):
    """Resolve casing and turnback joins without sewing or altering fold angles."""
    _bind_joins(draft["channel_plan"], _candidate_maps(draft))


def bind_candidates(draft, guide_angles=None):
    """Resolve labels only after each contour and guide list is final."""
    maps = _candidate_maps(draft)
    names, indices, _ = maps
    angles = dict(guide_angles or {})
    for role, plan in draft["pleat_plans"].items():
        if plan["waist_finish"] != "triplet":
            continue
        if fold := plan["band_fold"]:
            angles[plan["waist_partner"]] = {fold["guide"]: fold["angle_deg"]}
        angles[role] = plan["suggested_angles_deg"]
        _bind_joins(plan, maps)
    if angles:
        draft["fold_edit_candidates"] = [
            dict(
                pattern_name=names[role],
                expected_line_count=len(indices[role]),
                lines=[
                    dict(index=indices[role][key], expected_angle=180, angle=angle)
                    for key, angle in targets.items()
                    if angle != 180
                ],
            )
            for role, targets in angles.items()
            if any(angle != 180 for angle in targets.values())
        ]


def triplet_panel(d: Draft, m, pitch, length, count, *, waist=None):
    """Draft a continuous row of three-interval returns. A missing waist leaves an open panel."""
    width = 3 * count * pitch
    lock, spacing, hem = m["lock_length"], m["crease_spacing"], m["hem_turnback"]
    reverse = m["pleat_type"] == "knife_reverse"
    if width > 15000:
        raise ValueError("Split the panel into shorter groups of repeats.")
    if spacing and not 0.5 <= spacing <= (pitch - 1) / 2:
        raise ValueError(
            "Use zero crease_spacing or leave at least 1 mm between adjacent clusters."
        )
    if hem and not 4 <= hem <= length / 2:
        raise ValueError("Use hem_turnback=0 or 4 mm to half the finished length.")
    if lock and not 5 <= lock <= length - hem - 5:
        raise ValueError("Keep lock_length at least 5 mm and leave a free skirt or panel below it.")

    height = length + hem
    stops = []
    if hem:
        stops.append(("hem", 0, hem))
    strips = list(_strips(m, length))
    cursor = hem
    for role, low, high, _ in strips:
        stops.extend([(f"below_{role}", cursor, low), (role, low, high)])
        cursor = high
    stops.append(("free", cursor, height - lock))
    if lock:
        stops.append(("lock", height - lock, height))
    panel = _rectangle("Pleats" if waist else "Panel", width, height, stops, intervals=count * 3)
    if waist:
        _support(d, waist, m["band_height"], count)
        for label, _, _ in stops:
            d.sew(panel.name, "left_" + label, panel.name, "right_" + label)
    d.add(panel)
    _returns(d, panel, count, reverse, waist, m.get("triplet_ease", 0))

    pending = []
    angles = _creases(panel, count, pitch, height, m, reverse, pending)
    if hem:
        panel.guide("hem_turn", (0, hem), (width, hem))
        panel.guide("hem_join", (0, 2 * hem), (width, 2 * hem))
        angles["hem_turn"] = 120
        pending.append(_join("hem", _edge(panel, "bottom"), _line(panel, "hem_join")))
    for role, low, high, inset in strips:
        _add_strip(d, panel, role, low, high, inset, width, pending)
    if strips:
        d.outer_groups.append([s[0] for s in strips])
    profile = _section(pitch, reverse)
    d.pleat_plans[panel.name] = dict(
        type=m["pleat_type"],
        count=count,
        waist_finish="triplet",
        pitch_mm=pitch,
        depth_mm=pitch,
        take_up_mm=2 * count * pitch,
        folded_width_mm=count * pitch,
        flat_width_mm=width,
        length_mm=length,
        guides=list(panel.guides),
        suggested_angles_deg={name: angles.get(name, 180) for name in panel.guides},
        waist_partner="Band" if waist else None,
        band_fold=dict(guide="turn", angle_deg=120) if waist else None,
        fold_angles_applied=False,
        turned_seams_verified=False,
        section_mm=profile,
        reference_pitch_mm=profile[-1][0],
        pending_joins=pending,
        support_edges=[f"top_{3 * i + (3 if reverse else 1)}" for i in range(count)],
    )
    d.metrics.update(visible_pitch=pitch, flat_panel_width=width, folded_panel_width=count * pitch)
    d.finishing.extend(
        [
            "Pre-fold the returns in material order. Check each adjacent reverse seam and its Turned setting in MD before settling. Never add a second set of pleat seams.",
            "If crossings recur at the root, compare regular and Turned seams on the two adjacent returns per repeat. Keep pairing, support seams and vertical locks unchanged. Recheck after release and further simulation.",
            "Inspect actual fold angles, normals and helper lines. Suggested angles are starting values only. The open reference mesh has a wider pitch than the closed pleats.",
            "Confirm zero-based internal order, segment endpoints and the assumed flat 180° angles in md_capture_views. Preview fold_edit_candidates as edits for md_prepare_fold_copy on a saved project. Open the new copy and verify again.",
        ]
    )
    if waist:
        d.finishing.append(
            "Fold the doubled band on its centre guide. Fit the closed band before attaching the continuous panel, and plan an opening separately if needed."
        )
    else:
        d.metrics["nominal_support_length"] = count * pitch
        d.finishing.append(
            "The panel sides remain open. Match each interval in support_edges to a segment of the carrier."
        )
    if lock:
        d.finishing.append(
            "Check clearance throughout the locked span. Join only the named upper segments and leave the lower folds free."
        )
    if strips:
        d.finishing.append(
            "Compare effective seam lengths after directional shrinkage. For repeated crossings at a free ribbon margin, test the transverse allowance separately and inspect both stitch lines."
        )
    if pending:
        d.finishing.append(
            "Only after checking actual shape indices, direction and endpoints, submit pending_joins[].seam_candidate to md_add_seamlines with a fresh revision. Verify Turned separately. Do not release trims held by their ends alone."
        )
