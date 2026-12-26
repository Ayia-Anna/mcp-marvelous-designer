"""Conservative dart candidates from a single upright surface, without rig bindings."""

from dataclasses import dataclass
from math import dist, hypot, isfinite
from statistics import mean, median

from .blocks import BODY, EASE
from .spatial import _section_core, bounds, neck

_BODY = ("chest", "waist", "neck_width", "shoulder_span", "armhole_depth", "bodice_length")


def _vector(value, size):
    if (
        not isinstance(value, (tuple, list))
        or len(value) != size
        or any(type(x) not in (int, float) or not isfinite(x) for x in value)
    ):
        raise ValueError(f"Expected {size} finite coordinates.")
    return value


def _axis(points, front):
    if front is not None:
        fx, fz = _vector(front, 2)
        if hypot(fx, fz) < 1e-7:
            raise ValueError("Supply a nonzero front_xz.")
        return fx / hypot(fx, fz), fz / hypot(fx, fz)
    # The widest projected axis is usually across the arms. Avoid weighting
    # dense hands, eye detail or one side of an asymmetric facial mesh.
    pairs = []
    for k in (0, 2):
        low, high = min(points, key=lambda p: p[k]), max(points, key=lambda p: p[k])
        pairs.append((high[0] - low[0], high[2] - low[2]))
    dx, dz = max(pairs, key=lambda p: hypot(*p))
    span = hypot(dx, dz)
    if not span:
        raise ValueError("No horizontal extent.")
    # Across a compact torso the longest chord need not be the shoulder axis.
    if abs(dx) > 0.998 * span:
        return 0.0, 1.0
    if dx < 0:
        dx, dz = -dx, -dz
    return -dz / span, dx / span


def _hull(pts):
    edge = []
    for x, z in pts:
        while len(edge) >= 2:
            (a, b), (c, d) = edge[-2:]
            if (c - a) * (z - b) > (d - b) * (x - a):
                break
            edge.pop()
        edge.append((x, z))
    return edge


def _chain(pts):
    edge = _hull(pts)
    return [dist(a, b) for a, b in zip(edge, edge[1:], strict=False)]


@dataclass
class _Slice:
    y: float
    x: float
    z: float
    width: float
    depth: float
    front: float
    back: float
    pts: list
    excluded: int

    @property
    def length(self):
        return self.front + self.back

    def report(self, world):
        return dict(
            center_mm=world((self.x, self.y, self.z)),
            y_mm=round(self.y, 3),
            width_mm=round(self.width, 2),
            depth_mm=round(self.depth, 2),
            perimeter_mm=round(self.length, 2),
            front_arc_mm=round(self.front, 2),
            back_arc_mm=round(self.back, 2),
            vertex_count=len(self.pts),
            excluded_vertices=self.excluded,
        )

    def supported_sides(self):
        # A convex perimeter can bridge an unseparated arm all the way to
        # the chest. Look for sampled front and back at both lateral flanks.
        for sign in (-1, 1):
            zs = [z for x, _, z in self.pts if 0.30 < sign * (x - self.x) / self.width < 0.41]
            if not zs or max(zs) - min(zs) < 0.48 * self.depth:
                return False
        return True


def _trunk(band):
    """Handle separated, obliquely cut forearms on a wide, shallow torso."""
    core = _section_core(band)
    if len(core) != len(band):
        return core
    (xl, xr), _, (zb, zf) = bounds(band)
    if xr - xl < 2.5 * (zf - zb):
        return core
    # An oblique arm slice can be wider than the trunk is deep. Compare
    # widths and depths along their own axes, only with two clear gaps.
    row = sorted(band, key=lambda p: p[0])
    gaps = [i for i in range(1, len(row)) if row[i][0] - row[i - 1][0] > 0.045 * (xr - xl)]
    if len(gaps) != 2:
        return core
    i, j = gaps
    if min(i, len(row) - j) < 4 or j - i < 10:
        return core
    trunk = row[i:j]
    (a, b), _, (c, d) = bounds(trunk)
    if not 0.72 * (d - c) < b - a < 2.2 * (d - c) or d - c < 0.80 * (zf - zb):
        return core
    for side in (row[:i], row[j:]):
        (x1, x2), _, (z1, z2) = bounds(side)
        if x2 - x1 >= 0.60 * (b - a) or z2 - z1 >= 0.75 * (d - c):
            return core
    return trunk


def _slice(band, height=None):
    if len(band) < 10:
        return None
    core = _trunk(band)
    if len(core) < 10:
        return None
    (xl, xr), _, (zb, zf) = bounds(core)
    width, depth = xr - xl, zf - zb
    if min(width, depth) < 10:
        return None
    # Split the convex tape at the lateral extrema. A large unsupported chord
    # can come from an arm, missed samples or a cut-open mesh.
    points = sorted((x, z) for x, _, z in core)
    back = _chain(points)
    front = _chain(reversed(points))
    if max(front + back) > 0.25 * (sum(front) + sum(back)):
        return None
    return _Slice(
        mean(p[1] for p in core) if height is None else height,
        (xl + xr) / 2,
        (zb + zf) / 2,
        width,
        depth,
        sum(front),
        sum(back),
        core,
        len(band) - len(core),
    )


def _waist(rows, neck_y):
    choices = []
    for s in rows:
        if not 0.9 <= s.width / s.depth <= 2.15:
            continue
        if neck_y is not None and not 0.65 * s.width < neck_y - s.y < 2.8 * s.width:
            continue
        nearby = [
            r
            for r in rows
            if abs(r.x - s.x) < 0.2 * s.width
            and 0.78 < r.width / s.width < 1.65
            and 0.7 < r.depth / s.depth < 1.7
        ]
        if any(abs(r.y - s.y) < 0.23 * s.width and r.length < s.length for r in nearby):
            continue
        # Require sustained widening on both sides. A neck, a hem at the
        # bottom of a crop or the narrow end of a cone is not a waist.
        score = []
        for sign in (-1, 1):
            flank = sorted(r.length for r in nearby if 0.22 < sign * (r.y - s.y) / s.width < 1.3)
            score.append(flank[-2] / s.length - 1 if len(flank) > 1 else 0)
        if min(score) > 0.045:
            choices.append((min(score), s))
    if not choices:
        return None
    score, best = max(choices, key=lambda p: p[0])
    if any(k > 0.85 * score and abs(s.y - best.y) > 0.4 * best.width for k, s in choices):
        return None
    return best


def _upper(rows, waist, neck_y):
    """Follow the trunk until a sharp increase suggests arm/shoulder fusion."""
    trunk = []
    last = waist
    pit = None
    for row in rows:
        if row.y <= waist.y or row.y > waist.y + 1.55 * waist.width:
            continue
        if neck_y is not None and row.y >= neck_y - 0.25 * waist.width:
            break
        if abs(row.x - waist.x) > 0.20 * waist.width:
            continue
        if row.width > 1.23 * last.width or row.width > 1.65 * waist.width:
            if last.excluded and not row.excluded:
                pit = (last.y + row.y) / 2
            break
        last = row
        if row.y - waist.y > 0.23 * waist.width:
            trunk.append(row)
    return max(trunk, key=lambda s: s.length) if len(trunk) >= 2 else None, pit


def _upper_body(rows, waist, chest, neck_y, pit):
    if neck_y is None:
        return {}, None
    # Locate the neck/shoulder transition by its profile, not an anthropometric
    # percentage of total avatar height.
    levels = [r for r in rows if chest.y < r.y <= neck_y and abs(r.x - waist.x) < 0.2 * waist.width]
    supports = [s for s in levels if s.width > 1.10 * chest.width]
    if not supports:
        return {}, None
    shoulder = supports[-1]
    narrows = [s for s in levels if s.y > shoulder.y and s.width < 0.68 * chest.width]
    if not narrows:
        return {}, None
    root = narrows[0]
    estimates = dict(
        neck_width=root.width, shoulder_span=shoulder.width, bodice_length=root.y - waist.y
    )
    if pit is not None and pit > waist.y:
        estimates["armhole_depth"] = root.y - pit
    return estimates, root


def _neck_shoulders(rows, root, width):
    """Use a common shoulder contact for the two tapes on each side."""
    points = [p for row in rows if abs(row.y - root.y) < 0.13 * width for p in row.pts]
    for side in (-1, 1):
        sx = root.x + side * root.width / 2
        near = sorted(
            (hypot(x - sx, y - root.y), z)
            for x, y, z in points
            if abs(x - sx) < 0.025 * width and abs(y - root.y) < 0.07 * width
        )
        if len(near) < 2:
            return
        yield sx, root.y, median(z for _, z in near[:4])


def _tape(rows, waist, chest, shoulder, peak, sign, pit):
    """Trace one sagittal rail. A taut tape bridges hollows and vertex noise."""
    sx, sy, sz = shoulder
    px, py, _ = peak if peak else (sx, chest.y, 0)
    if not waist.y < py < sy:
        return None

    def lateral(y):
        return px + (sx - px) * max(0, (y - py) / (sy - py))

    rail = []
    for row in rows:
        x = lateral(row.y)
        best = max(
            ((sign * z, y) for xx, y, z in row.pts if abs(xx - x) < 0.04 * chest.width),
            default=None,
        )
        if not best:
            if row is waist:
                return None
            continue
        z, y = best
        if row is waist:
            rail.append((waist.y, z))
        elif waist.y < y < sy:
            rail.append((y, z))
    rail.append((sy, sign * sz))
    height = sy - waist.y
    if len(rail) < 6 or any(
        b[0] - a[0] > 0.23 * height for a, b in zip(rail, rail[1:], strict=False)
    ):
        return None
    # The top hull follows a fitted panel over the measured protrusions. Do
    # not add the full depth of every under-bust or lumbar indentation.
    envelope = [(lateral(y), y, z) for y, z in reversed(_hull(reversed(rail)))]
    length = upper = 0.0
    for a, b in zip(envelope, envelope[1:], strict=False):
        step = dist(a, b)
        length += step
        if pit is not None and b[1] > pit:
            upper += step * min(1, (b[1] - pit) / (b[1] - a[1]))
    if length > 1.5 * height or (pit is not None and upper > 1.65 * (sy - pit)):
        return None
    return length, upper


def _balance(rows, waist, chest, root, pit, estimates, report, local, world):
    """Only apply a paired estimate. Keep vertical drops visible for comparison."""
    data = report["balance"] = dict(
        method="vertical_fallback" if root else "unresolved",
        vertical_bodice_mm=round(estimates["bodice_length"], 2) if root else None,
        vertical_armhole_mm=round(estimates["armhole_depth"], 2)
        if "armhole_depth" in estimates
        else None,
    )
    if root is None:
        return
    shoulders = list(_neck_shoulders(rows, root, chest.width))
    data["neck_shoulder_points_mm"] = [world(p) for p in shoulders]
    trunk = [waist] + [r for r in rows if waist.y < r.y < root.y]
    for face, name, sign in (("front", "bust", 1), ("back", "scapula", -1)):
        pair = report["landmarks"][name]["points_mm"]
        tracks = []
        for i, shoulder in enumerate(shoulders):
            track = _tape(
                trunk, waist, chest, shoulder, local(pair[i]) if pair else None, sign, pit
            )
            if track:
                tracks.append(track)
        if len(tracks) != 2 or abs(tracks[0][0] - tracks[1][0]) > 0.08 * estimates["bodice_length"]:
            continue
        data[face + "_via"] = name if pair else "vertical_neck_projection"
        data[face + "_mm"] = round(mean(t[0] for t in tracks), 2)
        if pit is not None:
            data[face + "_to_underarm_mm"] = round(mean(t[1] for t in tracks), 2)
    if "front_mm" not in data or "back_mm" not in data:
        report["warnings"].append(
            "Incomplete or asymmetric shoulder tapes. Using vertical drops only. Verify length and armhole manually."
        )
        return
    delta = data["front_mm"] - data["back_mm"]
    data.update(
        method="paired_tapes",
        front_minus_back_mm=round(delta, 2),
        basis="Mean left/right taut surface paths, neck-shoulder to waist. Armhole follows each path down to the estimated underarm level. No design ease included.",
    )
    estimates["bodice_length"] = (data["front_mm"] + data["back_mm"]) / 2
    if pit is not None:
        estimates["armhole_depth"] = (
            data["front_to_underarm_mm"] + data["back_to_underarm_mm"]
        ) / 2


def _peaks(rows, chest, sign):
    """Find paired local maxima above the central valley on nearby levels."""
    candidates = []
    for row in rows:
        offset = (row.y - chest.y) / chest.width
        if not ((-0.32 < offset < 0.22) if sign > 0 else (-0.12 < offset < 0.55)):
            continue
        pts = [(sign * z, (x - chest.x) / chest.width, (x, y, z)) for x, y, z in row.pts]
        center = [z for z, x, _ in pts if abs(x) < 0.05]
        if not center:
            continue
        pair, heights = [], []
        for side in (-1, 1):
            inner = [p for p in pts if 0.12 < side * p[1] < 0.39]
            outer = [p[0] for p in pts if 0.40 < side * p[1] < 0.50]
            if not inner or not outer:
                break
            high, _, xyz = max(inner)
            pair.append(xyz)
            heights.append(high - max(max(center), max(outer)))
        if len(pair) == 2 and min(heights) > 0.018 * chest.width:
            candidates.append((min(heights), pair, row.y))
    if len(candidates) < 2:
        return [], 0
    score, pair, y = max(candidates, key=lambda c: c[0])
    if not any(
        0 < abs(h - y) < 0.18 * chest.width
        and all(abs(p[0] - q[0]) < 0.1 * chest.width for p, q in zip(pair, nearby, strict=True))
        for _, nearby, h in candidates
    ):
        return [], 0
    return pair, score


def _landmark(rows, chest, waist, sign, supplied, local, world, warnings):
    name = "bust" if sign > 0 else "scapula"
    pair, relief = _peaks(rows, chest, sign)
    source = "estimated"
    if supplied is not None:
        if not isinstance(supplied, (tuple, list)):
            raise ValueError(f"Supply two {name} surface points.")
        pair = sorted(local(_vector(p, 3)) for p in supplied)
        source = "supplied"
        # A manual landmark locates the apex. It does not establish the
        # magnitude of relief, which still needs independent surface evidence.
        if len(pair) != 2 or any(
            not 0.04 < side * (x - chest.x) / chest.width < 0.5
            or not 0.08 < sign * (z - chest.z) / chest.depth < 0.83
            or y <= waist.y
            or abs(y - chest.y) > 0.68 * chest.width
            or not any(
                dist((x, y, z), q) < 0.10 * chest.width
                for row in rows
                if abs(row.y - y) < 0.12 * chest.width
                for q in row.pts
            )
            for (x, y, z), side in zip(pair, (-1, 1), strict=True)
        ):
            raise ValueError(
                f"Supply two opposite {name} surface points in world mm. Check front_xz."
            )
    if pair and (
        abs(pair[0][1] - pair[1][1]) > 0.10 * chest.width
        or abs(mean(p[0] for p in pair) - chest.x) > 0.09 * chest.width
    ):
        warnings.append(f"Asymmetric {name} landmarks. Check pose before symmetric shaping.")
        pair = []
    if not pair:
        warnings.append(
            f"No consistent bilateral {name} peaks. Check manually before adding this dart."
        )
    return dict(
        source=source if pair else "unresolved",
        points_mm=[world(p) for p in pair],
        prominence_mm=round(relief, 2) if pair and relief else None,
        spacing_mm=round(pair[1][0] - pair[0][0], 2) if pair else None,
        above_waist_mm=round(mean(p[1] for p in pair) - waist.y, 2) if pair else None,
    )


def _propose(report, waist, chest, style):
    body = report["body"]
    bust = report["landmarks"]["bust"]
    back = report["landmarks"]["scapula"]
    ce, we = (style.get(k, EASE[k].default) for k in ("chest_ease", "waist_ease"))
    # Positive ease or an unrelated horizontal width change must never create
    # intake on their own. Each face has two symmetric darts. Leave the rest
    # of the reduction to the side seam as a starting block.
    net = body["chest"] - body["waist"]
    budget = max(0, min(chest.length - waist.length, net, net + ce - we))
    arcs = (chest.front - waist.front, chest.back - waist.back)
    total = sum(max(0, v) for v in arcs)
    under = (
        body["bodice_length"] - body["armhole_depth"]
        if "bodice_length" in body and "armhole_depth" in body
        else None
    )
    apex = bust["above_waist_mm"]
    clearance = under - 11 if under is not None else chest.y - waist.y
    reaches = (
        min(450, clearance, apex - 22 if apex else 0.66 * clearance),
        min(500, 0.86 * clearance),
    )
    params = {}
    if (
        not report["missing_body"]
        and all(
            report["body_sources"][k] == "paired_tapes" for k in ("bodice_length", "armhole_depth")
        )
        and bust["prominence_mm"]
        and back["prominence_mm"]
        and "front_back_balance" not in style
    ):
        delta = report["balance"]["front_minus_back_mm"]
        if abs(delta) <= min(80, 0.25 * body["armhole_depth"]):
            params["front_back_balance"] = delta
        else:
            report["balance"]["outside_block_limits"] = True
            report["warnings"].append(
                "Surface balance exceeds the front_back_balance limit. Recheck pose, shoulder and underarm before correcting."
            )
    for face, delta, reach in zip(("front", "back"), arcs, reaches, strict=True):
        half = 0.18 * budget * max(0, delta) / total if total else 0
        width = min(half, 90, 0.09 * waist.width, 0.45 * reach)
        params[f"{face}_dart_intake"] = round(width, 1) if width >= 5 and reach >= 20 else 0
        if params[f"{face}_dart_intake"]:
            params[f"{face}_dart_length"] = round(reach, 1)
    front = params["front_dart_intake"]
    rear = params["back_dart_intake"]
    if front or rear:
        params["dart_spacing"] = round(bust["spacing_mm"] or 0.52 * waist.width, 1)
    if (
        front >= 10
        and apex
        and under
        and 2 * front < apex < min(under, 800)
        and style.get("shaping", "side_bust") == "side_bust"
    ):
        params.update(shaping="side_bust", transfer_ratio=0.4, apex_above_waist=apex)
    if (
        back["prominence_mm"]
        and "shoulder_span" in body
        and "neck_width" in body
        and "armhole_depth" in body
        and "bodice_length" in body
        and style.get("shaping") not in ("princess", "double_ended")
    ):
        span = (body["shoulder_span"] - body["neck_width"]) / 2
        reach = min(
            0.55 * (body["bodice_length"] - back["above_waist_mm"]), body["armhole_depth"] - 11, 300
        )
        width = min(45, 0.08 * span, 0.4 * back["prominence_mm"], 0.45 * reach)
        if width >= 3 and reach >= 15:
            position = (back["spacing_mm"] - body["neck_width"]) / (2 * span)
            params.update(
                back_shoulder_intake=round(width, 1),
                back_shoulder_length=round(reach, 1),
                back_shoulder_position=round(min(0.8, max(0.25, position)), 2),
            )
    report["allocation"] = dict(
        available_mm=round(budget, 2),
        front_arc_delta_mm=round(arcs[0], 2),
        back_arc_delta_mm=round(arcs[1], 2),
        front_before_transfer_each_mm=front,
        back_waist_each_mm=rear,
        side_angle_fraction=params.get("transfer_ratio", 0),
        remaining_mm=round(budget - 2 * (front + rear), 2),
        back_shoulder_each_mm=params.get("back_shoulder_intake", 0),
        basis="Starting trial before overrides. Up to 36% of net taper shared by positive arc changes. Side transfer rotates a fraction of the front angle. Check actual mouths in draft metrics. Shoulder relief is separate.",
    )
    # Do not defeat an explicit shared intake (including zero), or infer a
    # transfer around an unrelated, user-defined apex or dart position.
    if style.get("shaping") != "side_bust" and style.keys() & {
        "dart_intake",
        "front_dart_intake",
        "dart_spacing",
        "apex_above_waist",
    }:
        for k in ("shaping", "transfer_ratio", "apex_above_waist"):
            params.pop(k, None)
    if "dart_intake" in style:
        for k in ("front_dart_intake", "back_dart_intake"):
            params.pop(k)
    if style.get("shaping") == "side_bust" and apex:
        params.setdefault("apex_above_waist", apex)
    report["parameters"] = {k: v for k, v in params.items() if k not in style}


def analyze_darts(
    points,
    *,
    waist_y_mm=None,
    chest_y_mm=None,
    front_xz=None,
    bust_points_mm=None,
    scapula_points_mm=None,
    body=None,
    parameters=None,
):
    """Inspect an upright surface in world millimetres. Returns a sparse block patch."""
    body = {} if body is None else body
    parameters = {} if parameters is None else parameters
    if not isinstance(body, dict) or not isinstance(parameters, dict):
        raise ValueError("body and parameters must be objects.")
    for data, spec in ((body, BODY), (parameters, EASE)):
        for k in spec.keys() & data.keys():
            if type(data[k]) not in (float, int) or not spec[k].low <= data[k] <= spec[k].high:
                raise ValueError(f"Check {k} against the template limits in mm.")
    for value in (waist_y_mm, chest_y_mm):
        if value is not None:
            _vector([value], 1)
    if not points:
        raise ValueError("Supply a nonempty avatar surface in millimetres.")
    warnings = []
    report = dict(
        status="insufficient",
        confidence="low",
        dry_run=True,
        warnings=warnings,
        frame={},
        sections={},
        landmarks={},
        parameters={},
        allocation={},
        body={k: body[k] for k in _BODY if k in body},
        missing_body=[k for k in _BODY if k not in body],
        limits="Upright +Y, one bare torso. Convex tapes from vertex bands approximate girths. Check side boundaries, apex positions and shoulder estimates. A still surface cannot determine ease, posture corrections or unique dart sizes.",
    )
    fx, fz = _axis(points, front_xz)

    def local(p):
        x, y, z = p
        return (x * fz - z * fx, y, x * fx + z * fz)

    def world(p):
        x, y, z = p
        return [round(c, 4) for c in (x * fz + z * fx, y, z * fz - x * fx)]

    report["frame"] = dict(
        front_xz=[fx, fz], source="supplied" if front_xz is not None else "assumed"
    )
    if front_xz is None:
        warnings.append(
            "Assumed the front direction nearer world +Z. Supply front_xz to confirm or reverse."
        )
        if abs(fz) < 0.5:
            warnings.append(
                "Side-on or ambiguous facing. Supply front_xz before assigning front and back."
            )
            return report
    rotated = points if (fx, fz) == (0, 1) else [local(p) for p in points]
    lo, hi = bounds(rotated)[1]
    if hi - lo < 50:
        warnings.append("Too little vertical range. Check world axes and millimetres.")
        return report
    step = (hi - lo) / 112
    bins = [[] for _ in range(113)]
    for p in rotated:
        bins[min(112, int((p[1] - lo) / step))].append(p)
    rows = [s for b in bins if (s := _slice(b))]

    def at(y):
        return _slice([p for p in rotated if abs(p[1] - y) <= step * 0.55], y)

    try:
        neck_y = neck(rotated)[0][1]
    except ValueError:
        neck_y = None
    waist = _waist(rows, neck_y) if waist_y_mm is None else at(waist_y_mm)
    if not waist:
        warnings.append(
            "No unambiguous waist. Supply waist_y_mm through the torso, separated from arms."
        )
        return report
    report["sections"]["waist"] = waist.report(world)
    report["frame"]["waist_center_mm"] = report["sections"]["waist"]["center_mm"]
    chest, pit = _upper(rows, waist, neck_y)
    if chest_y_mm is not None:
        chest = at(chest_y_mm)
    if not chest or not 0.13 * waist.width < chest.y - waist.y <= 1.8 * waist.width:
        warnings.append("No credible chest above waist. Check units and supply chest_y_mm.")
        return report
    report["sections"]["chest"] = chest.report(world)
    if (
        not 0.72 < chest.width / waist.width < 1.65
        or abs(chest.x - waist.x) > 0.15 * waist.width
        or abs(chest.z - waist.z) > 0.33 * waist.width
        or not 0.72 < waist.width / waist.depth < 2.2
        or not 0.72 < chest.width / chest.depth < 2.2
        or not waist.supported_sides()
        or not chest.supported_sides()
    ):
        warnings.append(
            "Check posture, facing and arms touching the torso. No symmetric dart trial."
        )
        return report
    report["landmarks"] = dict(
        bust=_landmark(rows, chest, waist, 1, bust_points_mm, local, world, warnings),
        scapula=_landmark(rows, chest, waist, -1, scapula_points_mm, local, world, warnings),
    )
    estimates, root = _upper_body(rows, waist, chest, neck_y, pit)
    _balance(rows, waist, chest, root, pit, estimates, report, local, world)
    estimates.update(waist=waist.length, chest=chest.length)
    report["body_sources"] = {}
    for k in _BODY:
        if k in body:
            report["body_sources"][k] = "supplied"
        elif k in estimates and BODY[k].low <= estimates[k] <= BODY[k].high:
            report["body"][k] = round(estimates[k], 2)
            report["body_sources"][k] = (
                report["balance"]["method"]
                if k in ("bodice_length", "armhole_depth")
                else "surface_estimate"
            )
            report["missing_body"].remove(k)
    if any(
        k in report["missing_body"] or abs(report["body"][k] / estimates[k] - 1) > 0.18
        for k in ("waist", "chest")
    ):
        warnings.append("Check units and girths against the measured surface before drafting.")
        return report
    _propose(report, waist, chest, parameters)
    if report["missing_body"]:
        warnings.append(
            "Supply missing_body measurements before previewing. No default body inferred."
        )
    uncertain = (
        bool(report["missing_body"])
        or not report["landmarks"]["bust"]["points_mm"]
        or "vertical_fallback" in report["body_sources"].values()
        or report["balance"].get("outside_block_limits", False)
    )
    report.update(
        status="needs_review" if uncertain else "estimated",
        confidence="low" if uncertain else "medium",
    )
    return report
