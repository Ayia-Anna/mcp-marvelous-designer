"""Local slash-and-spread planning in a right-handed, millimetre pattern plane."""

import math
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

Coordinate = Annotated[float, Field(strict=True, ge=-1e6, le=1e6, allow_inf_nan=False)]
Point = tuple[Coordinate, Coordinate]


class DartTarget(BaseModel):
    """One radial cut. Its entry point is measured after closing the source dart."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)
    name: str = Field(min_length=1, max_length=100)
    entry_mm: Point
    share: float = Field(gt=0, le=1, strict=True)
    finish: Literal["dart", "tuck", "gather", "flare", "panel"] = "dart"
    setback_mm: float = Field(default=0, ge=0, strict=True)


_POINT = TypeAdapter(Point)
_FEET = TypeAdapter(tuple[Point, Point])
_TARGETS = TypeAdapter(Annotated[list[DartTarget], Field(min_length=1, max_length=32)])
_EPS = 1e-10
_FINISH = {
    "dart": "Close the straight legs in opposite directions. True the folded edge and walk curved legs separately.",
    "tuck": "Choose a fold direction and release point. Mark intake at the edge and check the folded stack.",
    "gather": "Mark the gathering interval, then measure its new edge and the receiving span before setting fullness.",
    "flare": "Keep the opening as added sweep. Redraw the hem and check hang and grain on both sides.",
    "panel": "Carry the opening into the panel seam. Blend through the shaping point, add balance marks and walk both edges.",
}


def _vector(pivot, point):
    x, y = point[0] - pivot[0], point[1] - pivot[1]
    if math.hypot(x, y) < 1e-6:
        raise ValueError("A dart foot or target cannot coincide with the pivot.")
    return x, y


def _angle(a, b):
    return math.atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1])


def _rotate(pivot, vector, angle, scale=1.0):
    x, y = vector
    c, s = math.cos(angle), math.sin(angle)
    return [pivot[0] + scale * (x * c - y * s), pivot[1] + scale * (x * s + y * c)]


def _opening(pivot, target, vector, polar, before, after):
    radius = math.hypot(*vector)
    angle = abs(after - before)
    width = 2 * radius * math.sin(angle / 2)
    warnings = []
    if width < 1:
        warnings.append("Very narrow opening. Check point spacing and mesh resolution.")
    if angle > math.pi / 6:
        warnings.append(
            "Large local angle. Inspect the fold or distribute intake over more entries."
        )
    if radius < 10:
        warnings.append(
            "Short radial cut. Verify usable edge length and clearance on the full piece."
        )
    tip = leg = depth = None
    if target.finish == "dart":
        # Set back along the opened bisector. This retains equal leg lengths
        # and leaves the mouth fixed even when the sewn tip moves.
        depth = radius * math.cos(angle / 2) - target.setback_mm
        if depth <= 0:
            raise ValueError(f"setback_mm reaches or crosses the opening of {target.name!r}.")
        tip = _rotate(pivot, vector, (before + after) / 2, target.setback_mm / radius)
        leg = math.hypot(depth, width / 2)
        if depth < 2 * width or depth < 5:
            warnings.append(
                "Short dart for this opening. Review the setback, share and entry position."
            )
        if not target.setback_mm:
            warnings.append(
                "Tip lies on the pivot. Check whether this fabric and support need a setback."
            )
    elif target.setback_mm:
        raise ValueError(
            "Only a sewn dart takes setback_mm. Choose release or shaping points separately."
        )
    return dict(
        name=target.name,
        finish=target.finish,
        entry_mm=list(target.entry_mm),
        share=target.share,
        radius_mm=radius,
        polar_from_first_foot_deg=math.degrees(polar),
        angle_deg=math.degrees(angle),
        rotation_before_deg=math.degrees(before),
        rotation_after_deg=math.degrees(after),
        feet_mm=[_rotate(pivot, vector, before), _rotate(pivot, vector, after)],
        width_mm=width,
        setback_mm=target.setback_mm,
        tip_mm=tip,
        depth_mm=depth,
        leg_length_mm=leg,
        warnings=warnings,
        checks=[_FINISH[target.finish]],
    )


def plan_spread(
    apex_mm: Point, source_feet_mm: tuple[Point, Point], targets: list[DartTarget]
) -> dict:
    """Hold foot zero fixed, close foot one, then reopen in the original signed direction."""
    pivot = _POINT.validate_python(apex_mm)
    feet = _FEET.validate_python(source_feet_mm)
    targets = _TARGETS.validate_python(targets)
    if len({t.name.casefold() for t in targets}) != len(targets):
        raise ValueError("Use a unique name for each target.")
    total = math.fsum(t.share for t in targets)
    if abs(total - 1) > 1e-8:
        raise ValueError("Target shares must sum to one.")
    first, second = (_vector(pivot, foot) for foot in feet)
    source = _angle(first, second)
    if abs(source) < _EPS or math.pi - abs(source) < _EPS:
        raise ValueError("Source feet must define a nonzero opening strictly below 180 degrees.")
    direction = 1 if source > 0 else -1
    radii = [math.hypot(*v) for v in (first, second)]
    gap = abs(radii[0] - radii[1])
    warnings = []
    if gap > 0.01:
        warnings.append(
            "Unequal source radii leave a step after closure. True the original edge before transferring."
        )
    if abs(source) > math.pi / 4:
        warnings.append("Large source opening. Verify the pivot and check overlap after closing.")

    ordered = []
    for target in targets:
        vector = _vector(pivot, target.entry_mm)
        polar = (direction * _angle(first, vector)) % math.tau
        if math.tau - polar < _EPS:
            polar = 0.0
        ordered.append((polar, target, vector))
    ordered.sort(key=lambda item: item[0])
    previous = None
    before = 0.0
    openings = []
    for index, (polar, target, vector) in enumerate(ordered):
        if previous is not None and polar - previous < _EPS:
            raise ValueError("Two targets share one cut direction. Combine them or move an entry.")
        # Keep cumulative rotations signed. Resolve the last cut from the
        # conserved total so a long list cannot leave a numerical gap.
        after = source if index + 1 == len(ordered) else before + source * target.share / total
        if abs(after - before) < _EPS:
            raise ValueError("A target angle is too small to resolve.")
        opening = _opening(pivot, target, vector, polar, before, after)
        if polar + abs(source) > math.tau + _EPS:
            opening["warnings"].append(
                "Entry lies in the inferred closure gap. Verify the fixed foot and closed coordinates."
            )
        if previous is not None and polar - previous < math.radians(3):
            opening["warnings"].append(
                "Adjacent cut rays are close. Inspect the narrow sector near the pivot."
            )
        openings.append(opening)
        previous, before = polar, after
    return dict(
        local_only=True,
        apex_mm=list(pivot),
        source_feet_mm=[list(p) for p in feet],
        source_angle_deg=math.degrees(abs(source)),
        source_width_mm=math.dist(*feet),
        source_radius_difference_mm=gap,
        rotation_direction="CCW" if direction > 0 else "CW",
        targets=openings,
        warnings=warnings,
        checks=[
            "Use a Y-up plane. Keep the first source foot fixed and enter points on the closed pattern.",
            "Rotate each intervening sector by its cumulative angle. Check the complete piece for crossed cuts and overlaps.",
            "Widths are local chords. Redraw curved boundaries and true all joins before measuring actual seam lengths.",
            "Check the sewn or released shape on the intended support before using this local plan.",
        ],
    )
