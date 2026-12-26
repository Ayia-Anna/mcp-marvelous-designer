"""Conservative fit checks on aligned thin, upright, millimetre meshes.

Horizontal sections sample the same world rays on both surfaces, independent
of vertex count. A gap is a clearance proxy, not a strain or pressure reading.
Only a repeated bilateral signal can suggest a reversible block experiment.
"""

from bisect import bisect_left
from math import atan2, ceil, cos, floor, hypot, isfinite, pi, sin, sqrt, tau
from statistics import mean, median

# Keep clear of the waist seam itself, centre openings and side seams. A sector
# is a measurement window, not a claim about the position of pattern edges.
_BANDS = {"waist": (0.08, 0.16, 0.24), "mid": (0.37, 0.48, 0.59), "chest": (0.73, 0.84, 0.95)}
_LEVELS = tuple(t for band in _BANDS.values() for t in band)
_STEP = tau / 180
_DIRECTIONS = [(sin(i * _STEP), cos(i * _STEP)) for i in range(180)]
_WINDOWS = {
    f"{face}_{side}": [(centre + direction * sign * j) % 180 for j in range(6, 35)]
    for face, centre, direction in (("front", 0, 1), ("back", 90, -1))
    for side, sign in (("left", 1), ("right", -1))
}
ZONE_NAMES = tuple(f"{prefix}_{band}" for prefix in _WINDOWS for band in _BANDS)


def _vector(v, n):
    return (
        isinstance(v, (tuple, list))
        and len(v) == n
        and all(type(x) in (int, float) and isfinite(x) for x in v)
    )


def _frame(analysis, target):
    source = analysis.get("frame") or {}
    sections = analysis.get("sections") or {}
    waist = source.get("waist_center_mm")
    chest = (sections.get("chest") or {}).get("center_mm")
    front = source.get("front_xz")
    if (
        analysis.get("status") == "insufficient"
        or not _vector(waist, 3)
        or not _vector(chest, 3)
        or not _vector(front, 2)
        or hypot(*front) < 1e-8
        or chest[1] <= waist[1]
    ):
        raise ValueError(
            "Require an upright avatar with measured waist and chest centres and a front axis."
        )
    return dict(
        waist_center_mm=list(waist),
        chest_center_mm=list(chest),
        front_xz=[v / hypot(*front) for v in front],
        target_gap_mm=target,
    )


def _ray_hits(a, b):
    """Intersect only the angular span subtended by this horizontal segment."""
    x, z = a
    u, v = b
    dx, dz = u - x, v - z
    start = atan2(x, z)
    end = start + (atan2(u, v) - start + pi) % tau - pi
    low, high = sorted((start, end))
    numerator = x * dz - z * dx
    for angle in range(ceil(low / _STEP - 1e-9), floor(high / _STEP + 1e-9) + 1):
        i = angle % 180
        rx, rz = _DIRECTIONS[i]
        denominator = rx * dz - rz * dx
        if abs(denominator) < 1e-10:
            continue
        radius = numerator / denominator
        if radius > 0:
            yield i, radius


def _segment_hits(row, a, b):
    for i, radius in _ray_hits(a, b):
        previous = row[i]
        if previous is None:
            row[i] = radius
        elif abs(previous - radius) > 1e-4:
            # Ignore duplicate hits at a shared vertex. A second distinct
            # intersection is ambiguous even if its outer surface looks flat.
            row[i] = -1.0


def _trace(triangles, frame, levels):
    waist, chest = frame["waist_center_mm"], frame["chest_center_mm"]
    fx, fz = frame["front_xz"]
    centres = [
        [
            a + (t if i == 1 else min(1, t)) * (b - a)
            for i, (a, b) in enumerate(zip(waist, chest, strict=True))
        ]
        for t in levels
    ]
    heights = [p[1] for p in centres]
    rows = [[None] * 180 for _ in heights]
    work = 0
    for _, points, box in triangles:
        if box[4] <= heights[0] or box[1] > heights[-1]:
            continue
        for k in range(bisect_left(heights, box[1]), bisect_left(heights, box[4])):
            work += 1
            if work > 350_000:
                raise ValueError("Reduce mesh density in the torso region.")
            cx, y, cz = centres[k]
            segment = []
            for p, q in ((points[0], points[1]), (points[1], points[2]), (points[2], points[0])):
                # Count one side of horizontal edges only.
                if (p[1] <= y) != (q[1] <= y):
                    t = (y - p[1]) / (q[1] - p[1])
                    x = p[0] + t * (q[0] - p[0]) - cx
                    z = p[2] + t * (q[2] - p[2]) - cz
                    segment.append((x * fz - z * fx, x * fx + z * fz))
            if len(segment) == 2:
                _segment_hits(rows[k], *segment)
    return rows


def _chord(a, b):
    return hypot(a - b, 2 * sin(_STEP / 2) * sqrt(a * b))


def _sample(body, cloth, indices, target):
    gaps = []
    ripples = []
    missing = ambiguous = 0
    actual = reference = 0.0
    prev = None
    for j, i in enumerate(indices):
        r, c = body[i], cloth[i]
        lo, hi = body[i - 1], body[(i + 1) % 180]
        # Do not let an arm one ray outside a window invalidate a clear
        # torso sample. Use the inward slope at the boundary if possible.
        if j in (0, len(indices) - 1) and r and r > 0:
            if (not lo or lo < 0) and hi and hi > 0:
                lo = 2 * r - hi
            if (not hi or hi < 0) and lo and lo > 0:
                hi = 2 * r - lo
        if any(v is None or v <= 0 for v in (lo, r, hi, c)):
            if -1.0 in (lo, r, hi, c):
                ambiguous += 1
            else:
                missing += 1
            gaps.append(None)
            prev = None
            continue
        # Project onto the horizontal body normal. A radial measurement
        # alone would overstate clearance near a sloping side.
        projection = 1 / hypot(1, (hi - lo) / (2 * _STEP * r))
        gap = (c - r) * projection
        expected = r + target / projection
        gaps.append(gap)
        if prev is not None:
            actual += _chord(prev[0], c)
            reference += _chord(prev[1], expected)
        prev = c, expected
    # A single sharp return can be a seam or pin. Count distinct positive
    # crests above a local baseline, never bridge missing observations.
    for i in range(2, len(gaps) - 2):
        if None in gaps[i - 2 : i + 3]:
            continue
        residual = gaps[i] - (gaps[i - 2] + gaps[i + 2]) / 2
        ripples.append(residual)
    # Count comparable, complete peaks. A tall seam with tiny neighbouring
    # undulations should not be classified as a cluster of slack folds.
    threshold = max(0.65, target * 0.15, 0.6 * max(ripples, default=0))
    peaks = (
        sum(
            ripples[j - 1] < ripples[j] >= ripples[j + 1] and ripples[j] > threshold
            for j in range(1, len(ripples) - 1)
        )
        if not missing and not ambiguous
        else 0
    )
    return dict(
        gaps=[v for v in gaps if v is not None],
        ripples=ripples,
        peaks=peaks,
        missing=missing,
        ambiguous=ambiguous,
        actual=actual,
        reference=reference,
    )


def _metrics(samples, target):
    gaps = [gap for row in samples for gap in row["gaps"]]
    ripples = [r for row in samples for r in row["ripples"]]
    ambiguous = sum(row["ambiguous"] for row in samples)
    n = len(gaps) + ambiguous + sum(row["missing"] for row in samples)
    reference = sum(row["reference"] for row in samples)
    actual = sum(row["actual"] for row in samples)
    return dict(
        samples=len(gaps),
        coverage=round(len(gaps) / n, 5) if n else 0.0,
        ambiguous_fraction=round(ambiguous / n, 5) if n else 0.0,
        penetration_fraction=round(sum(g < -0.1 for g in gaps) / len(gaps), 5) if gaps else None,
        close_fraction=round(sum(g < target * 0.4 for g in gaps) / len(gaps), 5) if gaps else None,
        median_gap_mm=round(median(gaps), 3) if gaps else None,
        min_gap_mm=round(min(gaps), 3) if gaps else None,
        fit_error_mm=round(mean(abs(g - target) for g in gaps), 3) if gaps else None,
        ripple_mm=round(sqrt(mean(r * r for r in ripples)), 3) if ripples else None,
        peak_ripple_mm=round(max(map(abs, ripples)), 3) if ripples else None,
        arc_surplus_fraction=round(actual / reference - 1, 5) if reference else None,
        repeated_rows=sum(row["peaks"] >= 2 for row in samples),
    )


def _issue(stats, target):
    if stats["ambiguous_fraction"]:
        return "multiple_surfaces"
    # A cropped shell can be entirely inside the body with no transverse
    # intersections. Never let absent rays hide contact on the remaining ones.
    if stats["penetration_fraction"]:
        return "inside_avatar"
    if (stats["close_fraction"] or 0) >= 0.15:
        return "possible_tension"
    if stats["coverage"] < 0.98 or stats["ripple_mm"] is None:
        return "incomplete_section"
    high = stats["median_gap_mm"] > target * 1.35
    if stats["ripple_mm"] > max(0.6, target * 0.12):
        if high and stats["repeated_rows"] >= 2 and stats["arc_surplus_fraction"] > 0.025:
            return "possible_slack_folds"
        return "check_fold_or_seam"
    return "smooth_clearance" if high else "within_tolerance"


_ADVICE = {
    "incomplete_section": "Check the missing sectors and centre line. Isolate the bodice or remeasure the torso before redrafting.",
    "multiple_surfaces": "Separate layers and check arms, overlapping folds and openings in section. Repeat with one shell.",
    "inside_avatar": "Inspect the negative gap in side and sectional views. Correct placement and collisions before fitting.",
    "possible_tension": "Check strain and movement in MD. If both sides bind, compare a small increase in ease at this level while holding darts fixed.",
    "check_fold_or_seam": "Trace the ridge to any dart legs, seam, intentional tucks or pins. Exclude designed folds and release only temporary constraints before another scan.",
    "possible_slack_folds": "Check the same folds after another free settle. Rule out intentional fullness and seam puckering before changing the nearest dart.",
    "smooth_clearance": "Check design ease, drape and the reference gap. A smooth air gap alone does not justify more dart intake.",
    "excluded": "Preserve intentional detail. Excluded sectors do not contribute to overall error.",
}


def _number(value):
    return type(value) in (int, float) and isfinite(value)


def _probes(analysis, frame, params):
    """Locate *search windows*, never assume 2D dart tips have a known 3D position."""
    waist, chest = frame["waist_center_mm"], frame["chest_center_mm"]
    height = chest[1] - waist[1]
    fx, fz = frame["front_xz"]
    for face, name in (("front", "bust"), ("back", "scapula")):
        points = ((analysis.get("landmarks") or {}).get(name) or {}).get("points_mm") or []
        if len(points) != 2 or not all(_vector(p, 3) for p in points):
            continue
        rays = {}
        for x, _, z in points:
            x, z = x - chest[0], z - chest[2]
            across, depth = x * fz - z * fx, x * fx + z * fz
            side = "left" if across > 0 else "right"
            index = round(atan2(across, depth) / _STEP) % 180
            if index in _WINDOWS[f"{face}_{side}"][3:-3]:
                rays[side] = index
        reference = mean(p[1] for p in points) - waist[1]
        if len(rays) != 2 or not 0.35 < reference / height < 2:
            continue
        key = face + "_dart_length"
        width = params.get(face + "_dart_intake", params.get("dart_intake"))
        length = params.get(key)
        transferred = (
            face == "front"
            and params.get("shaping") == "side_bust"
            and params.get("transfer_ratio", 1) == 1
        )
        if (
            not transferred
            and _number(width)
            and width > 0
            and _number(length)
            and 0.15 < length / height < 1.05
        ):
            yield face + "_tip", (length / height, rays, length - reference)
        if face == "back":
            yield "scapula", (reference / height, rays, 0)


def _local_checks(probes, samples, blockers, target):
    """Compare a narrow candidate apex with both flanks and adjacent levels."""
    result = {}
    for key, (t, rays, offset) in probes.items():
        sides = {}
        for side, centre in rays.items():
            rows = [
                _sample(*samples[level], [(centre + j) % 180 for j in range(-6, 7)], target)
                for level in (t - 0.10, t, t + 0.10)
            ]
            stats = _metrics(rows, target)
            if stats["coverage"] < 1 or stats["min_gap_mm"] <= 0:
                blockers.append("uncertain_local_surface")
                sides[side] = dict(issue="inspect_surface", coverage=stats["coverage"])
                continue
            low, at, high = (row["gaps"] for row in rows)

            def core(gaps):
                return median(gaps[5:8])

            peak = core(at)
            contrast = peak - max(core(low), core(high), median(at[:3]), median(at[-3:]))
            if stats["close_fraction"] >= 0.15:
                blockers.append("possible_tension")
            raised = peak > target * 1.35 and contrast > max(0.75, target * 0.2)
            sides[side] = dict(
                issue="localized_peak" if raised else "no_peak",
                gap_mm=round(peak, 3),
                prominence_mm=round(contrast, 3),
            )
        count = sum(s["issue"] == "localized_peak" for s in sides.values())
        if count:
            blockers.append("confirm_local_peak" if count == 2 else "asymmetric_sections")
        result[key] = dict(
            sides=sides,
            level_above_waist_ratio=round(t, 4),
            landmark_offset_mm=round(offset, 2),
            paired_peak=count == 2,
        )
    return result


def _manual_trials(params, zones, checks, target):
    """One-variable comparisons for a human to inspect, never automatic patches."""
    trials = []

    def both(face, band):
        return [f"{face}_{side}_{band}" for side in ("left", "right")]

    def add(issue, names, key, proposed, verify, recheck):
        trials.append(
            dict(
                issue=issue,
                zones=names,
                parameters={key: round(proposed, 3)},
                verify=verify,
                recheck=recheck,
            )
        )

    waist = both("front", "waist") + both("back", "waist")
    ease = params.get("waist_ease")
    if (
        _number(ease)
        and 5 <= ease <= 700
        and all(zones[n]["issue"] == "smooth_clearance" for n in waist)
        and all(z["issue"] == "within_tolerance" for n, z in zones.items() if n not in waist)
    ):
        excess = min(zones[n]["median_gap_mm"] for n in waist) - target
        add(
            "check_waist_ease",
            waist,
            "waist_ease",
            ease - min(4, ease * 0.1, excess),
            "Confirm a fitted waist, not a floating hem or blouse allowance. Hold all dart values fixed.",
            "Match the new closed waist to adjoining pieces. Recheck waist error, reach and sitting ease.",
        )
    curve = params.get("dart_curve", 0)
    if curve:
        if _number(curve) and 0.005 <= abs(curve) <= 0.2:
            affected = []
            for face in ("front", "back"):
                if checks.get(face + "_tip", {}).get("paired_peak") or all(
                    zones[n]["issue"] == "possible_slack_folds" for n in both(face, "mid")
                ):
                    affected.extend(both(face, "mid"))
            if affected:
                add(
                    "check_dart_curve",
                    affected,
                    "dart_curve",
                    curve * 0.85,
                    "Confirm a bulge along both curved legs rather than a seam or designed fold. Keep mouth, tip and transfer fixed.",
                    "Compare prominence and ripple. The curve applies to other darts too. Verify every closure.",
                )
        return trials
    ratio = params.get("transfer_ratio", 1)
    transfer = params.get("shaping") == "side_bust" and ratio != 0
    front_width = params.get("front_dart_intake", params.get("dart_intake"))
    if (
        transfer
        and _number(ratio)
        and 0.05 <= ratio <= 0.90
        and _number(front_width)
        and front_width >= 5
    ):
        # Change only the split of the pivot angle. A side mouth and the
        # remaining waist mouth are chords at different radii.
        if all(
            zones[n]["issue"] == "possible_slack_folds" for n in both("front", "mid")
        ) or checks.get("front_tip", {}).get("paired_peak"):
            add(
                "check_partial_transfer",
                both("front", "mid"),
                "transfer_ratio",
                ratio + min(0.04, (1 - ratio) * 0.15),
                "Verify both lower ridges follow residual waist darts and the side darts have room. Preserve total pivot angle and apex.",
                "Compare the lower ridges with the side tips. Remeasure both mouths, waist and armhole before accepting.",
            )
    for face in ("front", "back"):
        check = checks.get(face + "_tip", {})
        if not check.get("paired_peak") or (face == "front" and transfer):
            continue
        key = face + "_dart_length"
        length = params[key]
        width = params.get(face + "_dart_intake", params.get("dart_intake"))
        # Back off near a high point. When far below it, a longer taper
        # can spread a short abrupt termination. Both require inspection.
        step = min(3, length * 0.03)
        proposed = length - step if check["landmark_offset_mm"] >= -2 * step else length + step
        if max(20, 2 * width) <= proposed <= (450 if face == "front" else 500):
            band = min(
                _BANDS, key=lambda k: abs(mean(_BANDS[k]) - check["level_above_waist_ratio"])
            )
            add(
                "check_" + face + "_tip",
                both(face, band),
                key,
                proposed,
                "Confirm on the seam that both peaks correspond to sewn tips. Keep each tip short of the body high point and hold intake fixed.",
                "Compare both tip profiles in section and in oblique views. Recheck clearance near the armhole.",
            )
    length = params.get("back_shoulder_length")
    width = params.get("back_shoulder_intake")
    if (
        checks.get("scapula", {}).get("paired_peak")
        and _number(length)
        and _number(width)
        and width >= 3
        and length - min(3, length * 0.03) >= max(15, 2 * width)
    ):
        add(
            "check_shoulder_tip",
            both("back", "chest"),
            "back_shoulder_length",
            length - min(3, length * 0.03),
            "Verify the shoulder dart ends are crowding both shoulder blades. Rule out raised arms, yoke seams and accessory pressure.",
            "Check shoulder closure, upper back prominence and forward reach. Restore the prior length if back tension increases.",
        )
    return trials


def _trial(zones, params, template, blockers, target):
    if template not in ("bodice", "dress") or params.get("shaping", "waist") not in (
        "waist",
        "side_bust",
    ):
        blockers.append("unsupported_shaping")
    if params.get("shaping") == "side_bust":
        ratio = params.get("transfer_ratio", 1)
        # A zero pivot leaves the ordinary pair of waist darts untouched.
        if not _number(ratio) or not 0 <= ratio < 1:
            blockers.append("unsupported_shaping")
        elif ratio:
            blockers.append("confirm_transfer")
    if params.get("dart_curve"):
        blockers.append("curved_dart")
    candidates = []
    for face in ("front", "back"):
        mid = [zones[f"{face}_{side}_mid"] for side in ("left", "right")]
        for band in _BANDS:
            a, b = (zones[f"{face}_{side}_{band}"] for side in ("left", "right"))
            similar_gap = (
                a["median_gap_mm"] is not None
                and b["median_gap_mm"] is not None
                and abs(a["median_gap_mm"] - b["median_gap_mm"]) <= target * 0.5
            )
            if similar_gap and {a["issue"], b["issue"]} == {
                "smooth_clearance",
                "possible_slack_folds",
            }:
                # A ripple on one side only precludes symmetric dart changes.
                # The measured hem may still be level across both sides.
                blockers.append("unequal_ripples")
            elif a["issue"] != b["issue"] or (
                not similar_gap
                and a["median_gap_mm"] is not None
                and b["median_gap_mm"] is not None
            ):
                blockers.append("asymmetric_sections")
        if all(z["issue"] == "possible_slack_folds" for z in mid):
            candidates.append(face)
    if not candidates:
        return {}
    if len(candidates) > 1:
        blockers.append("check_overall_ease")
    face = candidates[0]
    key = f"{face}_dart_intake"
    width = params.get(key, params.get("dart_intake", 0))
    if type(width) not in (int, float) or not 5.5 <= width <= 90:
        blockers.append("no_adjustable_waist_dart")
    if blockers:
        return {}
    # The block adds the intake to its flat waist before cutting the dart.
    # Reducing it slightly removes volume *above* the waist while keeping
    # the sewn waist length. A fixed-width pattern would behave differently.
    step = min(2.0, width * 0.1, width - 5.0)
    return {key: round(width - step, 3)}


def _hem_profile(garment, frame):
    """Lowest visible open boundary per waist ray. Interior triangles are not hems."""
    x, y, z = frame["waist_center_mm"]
    fx, fz = frame["front_xz"]
    height = frame["chest_center_mm"][1] - y
    boundary = {}
    for ids, points, box in garment:
        if box[1] > y + 0.8 * height:
            continue
        for j in range(3):
            a, b = points[j - 1], points[j]
            if min(a[1], b[1]) > y + 0.8 * height:
                continue
            key = tuple(sorted((ids[j - 1], ids[j])))
            boundary[key] = None if key in boundary else (a, b)

    def project(p):
        dx, dz = p[0] - x, p[2] - z
        return (dx * fz - dz * fx, dx * fx + dz * fz)

    low = {}
    for pair in boundary.values():
        if not pair:
            continue
        a, b = pair
        p, q = project(a), project(b)
        dx, dz = q[0] - p[0], q[1] - p[1]
        if dx * dx + dz * dz < 1e-8:
            continue
        for i, r in _ray_hits(p, q):
            rx, rz = _DIRECTIONS[i]
            u = ((rx * r - p[0]) * dx + (rz * r - p[1]) * dz) / (dx * dx + dz * dz)
            delta = a[1] + u * (b[1] - a[1]) - y
            if i not in low or delta < low[i][0]:
                low[i] = (delta, r)
    return low


def _balance(garment, frame, analysis, template, zones, hard, params, sections):
    height = frame["chest_center_mm"][1] - frame["waist_center_mm"][1]
    length = (analysis.get("body") or {}).get("bodice_length")
    profile = _hem_profile(garment, frame)
    # Missing waist slices can be the result of a high hem. The independent
    # balance check never clears the original blockers for dart corrections.
    reasons = [k for k in hard if k not in ("incomplete_section", "unequal_ripples")]
    if template != "bodice":
        reasons.append("requires_waist_length_bodice")
    source = analysis.get("body_sources", {}).get("bodice_length")
    if not _number(length) or not 130 <= length <= 1500 or source not in (None, "supplied"):
        reasons.append("confirm_current_bodice_length")
    section = analysis["sections"].get("waist") or {}
    width, depth = section.get("width_mm"), section.get("depth_mm")
    if not all(_number(n) and n > 0 for n in (width, depth)):
        reasons.append("unconfirmed_waist_section")
    result = {}
    for key, indices in _WINDOWS.items():
        offsets = {}
        for i in indices:
            if i not in profile:
                continue
            delta, r = profile[i]
            if "unconfirmed_waist_section" not in reasons:
                rx, rz = _DIRECTIONS[i]
                # Exclude distant sleeves and edges crossing the waist axis.
                if not 0.55 <= 2 * r * hypot(rx / width, rz / depth) <= 1.85:
                    continue
            offsets[i] = delta
        # Only waive missing samples below the observed free edge on the
        # same ray. Holes higher up or missing body normals need inspection.
        for band, levels in _BANDS.items():
            zone = zones[f"{key}_{band}"]
            if zone["issue"] != "incomplete_section":
                continue
            explained = sum(
                sections[t][1][i] is None and delta >= t * height
                for t in levels
                for i, delta in offsets.items()
            )
            if explained + zone["samples"] != len(indices) * len(levels):
                reasons.append("incomplete_section")
        coverage = len(offsets) / len(indices)
        offset = round(median(offsets.values()), 3) if offsets else None
        result[key] = dict(offset_mm=offset, coverage=round(coverage, 4))
        if coverage < 0.8 or zones[key + "_chest"]["coverage"] < 0.9:
            reasons.append("insufficient_hem_or_chest_coverage")
        elif (
            abs(offset) > 0.65 * height
            or max(offsets.values()) - min(offsets.values()) > 0.35 * height
        ):
            reasons.append("inspect_uneven_or_distant_edge")

    def pair(face):
        a, b = (result[f"{face}_{side}"]["offset_mm"] for side in ("left", "right"))
        if a is None or b is None:
            return None
        if abs(a - b) > 0.08 * height:
            reasons.append("asymmetric_hem")
        return round((a + b) / 2, 3)

    front, back = pair("front"), pair("back")
    difference = round(front - back, 3) if front is not None and back is not None else None
    review = "Check the front and back balance separately if the edge remains tilted."
    if difference is not None and abs(difference) > 0.08 * height:
        high = "front" if difference > 0 else "back"
        review = f"The {high} rises more. Recheck the {high} length and shoulder position separately. Do not apply the full difference to both panels."
    patch = {}
    level = {}
    if not reasons:
        short = min(q["offset_mm"] for q in result.values())
        if short > max(1.0, 0.03 * height):
            step = min(8, 0.025 * length, 0.40 * short, 1500 - length)
            if step >= 0.5:
                patch["bodice_length"] = round(length + step, 3)
            else:
                reasons.append("length_limit")
        elif (
            front * back < 0
            and abs(difference) > 0.05 * height
            and abs(front + back) < 0.5 * abs(difference)
        ):
            # Where the two offsets oppose one another, test a correction
            # localized to the hem. _trial already blocks complete transfer
            # and shapes without waist darts. Verify both actual intakes.
            widths = [
                params.get(face + "_dart_intake", params.get("dart_intake", 0))
                for face in ("front", "back")
            ]
            old = params.get("hem_balance", 0)
            if not all(_number(w) and 0 < w <= 90 for w in widths):
                reasons.append("requires_retained_waist_darts")
            elif not _number(old) or abs(old) > 40:
                reasons.append("hem_balance_limit")
            else:
                new = old + max(-20.0, min(20.0, 0.7 * difference))
                if abs(new) <= 40:
                    level["hem_balance"] = round(new, 2)
                else:
                    reasons.append("hem_balance_limit")
        else:
            reasons.append("not_consistently_high")
    return dict(
        quadrants=result,
        front_offset_mm=front,
        back_offset_mm=back,
        front_minus_back_mm=difference,
        blockers=list(dict.fromkeys(reasons)),
        body_patch=patch,
        parameter_patch=level,
        reference_length_mm=length,
        panel_review=review,
        recheck="Positive offsets are above the waist. Verify the actual cut and free hem in all views. Test only the indicated correction on a copy. Recheck armholes, dart legs, net waist and balance after release.",
    )


def review_darts(
    avatar,
    garment,
    *,
    analysis,
    parameters=None,
    template="bodice",
    target_gap_mm=6.0,
    excluded_zones=(),
    settled=False,
    single_layer=False,
    crossings=None,
    hem_at_waist=False,
):
    """Review thin_mesh triangles against the same avatar's analyze_darts frame.

    The caller supplies independent crossing counts and affirms a settled,
    plain single shell. Proposed values are a sparse patch, never a mutation.
    """
    if type(target_gap_mm) not in (int, float) or not 0 < target_gap_mm <= 100:
        raise ValueError("Use a positive target gap up to 100 mm.")
    if isinstance(excluded_zones, str) or not set(excluded_zones) <= set(ZONE_NAMES):
        raise ValueError("Unknown zone. Use one of: " + ", ".join(ZONE_NAMES))
    excluded = sorted(set(excluded_zones))
    frame = _frame(analysis, target_gap_mm)
    params = parameters or {}
    probes = dict(_probes(analysis, frame, params))
    levels = sorted(
        set(_LEVELS).union(t + d for t, _, _ in probes.values() for d in (-0.1, 0, 0.1))
    )
    body, cloth = _trace(avatar, frame, levels), _trace(garment, frame, levels)
    sections = dict(zip(levels, zip(body, cloth, strict=True), strict=True))
    zones = {}
    grouped = {}
    included = []
    blockers = []
    if analysis.get("confidence") not in ("medium", "high"):
        blockers.append("uncertain_frame")
    if settled is not True:
        blockers.append("settle_unconfirmed")
    if single_layer is not True:
        blockers.append("single_layer_unconfirmed")
    for key in ("avatar", "self"):
        count = (crossings or {}).get(key)
        if type(count) is not int or count < 0:
            blockers.append(f"{key}_crossings_unknown")
        elif count:
            blockers.append(f"{key}_crossings")
    for prefix, indices in _WINDOWS.items():
        start = 0
        for band, fractions in _BANDS.items():
            name = f"{prefix}_{band}"
            samples = [
                _sample(*sections[_LEVELS[i]], indices, target_gap_mm)
                for i in range(start, start + len(fractions))
            ]
            start += len(fractions)
            stats = _metrics(samples, target_gap_mm)
            issue = "excluded" if name in excluded else _issue(stats, target_gap_mm)
            if issue != "excluded":
                included.extend(samples)
            if issue != "within_tolerance":
                grouped.setdefault(issue, []).append(name)
                if issue != "possible_slack_folds" or band != "mid":
                    blockers.append(issue)
            zones[name] = dict(**stats, issue=issue)
    metrics = _metrics(included, target_gap_mm)
    checks = _local_checks(probes, sections, blockers, target_gap_mm)
    patch = _trial(zones, params, template, blockers, target_gap_mm)
    review_only = {
        "smooth_clearance",
        "possible_slack_folds",
        "check_fold_or_seam",
        "confirm_local_peak",
        "check_overall_ease",
        "confirm_transfer",
        "curved_dart",
    }
    blockers = list(dict.fromkeys(blockers))
    hard = [k for k in blockers if k not in review_only]
    balance = (
        _balance(garment, frame, analysis, template, zones, hard, params, sections)
        if hem_at_waist
        else None
    )
    if balance and (balance["body_patch"] or balance["parameter_patch"]):
        patch = {}
        blockers.append("check_length_first")
        hard.append("check_length_first")
    elif balance and any(
        k in balance["blockers"]
        for k in (
            "insufficient_hem_or_chest_coverage",
            "inspect_uneven_or_distant_edge",
            "asymmetric_hem",
            "confirm_current_bodice_length",
            "unconfirmed_waist_section",
            "length_limit",
            "hem_balance_limit",
            "requires_retained_waist_darts",
        )
    ):
        patch = {}
        blockers.append("verify_hem_first")
        hard.append("verify_hem_first")
    trials = [] if hard or patch else _manual_trials(params, zones, checks, target_gap_mm)
    uncertain = any(z["coverage"] < 0.98 for z in zones.values()) or any(
        k in blockers
        for k in (
            "uncertain_frame",
            "incomplete_section",
            "multiple_surfaces",
            "excluded",
            "single_layer_unconfirmed",
            "settle_unconfirmed",
            "uncertain_local_surface",
            "avatar_crossings_unknown",
            "self_crossings_unknown",
        )
    )
    findings = [
        dict(issue=issue, zones=names, advice=_ADVICE[issue]) for issue, names in grouped.items()
    ]
    if patch:
        findings.append(
            dict(
                issue="trial_only",
                zones=grouped["possible_slack_folds"],
                advice="Preview a smaller intake per dart on this panel only. Verify the same closed waist and sewable dart legs before testing a copy.",
            )
        )
    return dict(
        frame=frame,
        zones=zones,
        metrics=metrics,
        findings=findings,
        confidence="low" if uncertain else "medium",
        excluded_zones=excluded,
        blockers=blockers,
        hard_blockers=hard,
        **({"balance": balance} if balance else {}),
        review_reasons=[k for k in blockers if k in review_only],
        local_checks=checks,
        manual_trials=trials,
        can_adjust=bool(patch),
        suggested_parameters=patch,
        limits="Horizontal normal gaps and sampled arc excess are proxies. They cannot identify strain, seam intent or hidden layers. Left and right refer to the wearer.",
        retest="Keep the same body, sampled frame, target, exclusions, pose, mesh and fabric. Release and settle equally. Compare affected zones and total fit_error_mm and ripple_mm. Revert on reduced coverage, new crossings, tighter contact or worse neighbouring zones.",
    )
