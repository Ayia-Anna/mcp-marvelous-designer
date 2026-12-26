"""Offline, reviewable MD tension schedule. Does not assume UI pin access."""

from math import ceil, dist, isfinite
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, StrictFloat, TypeAdapter

from .spatial import Wrap, draft_sheet

Position = tuple[StrictFloat, StrictFloat, StrictFloat]


class Grip(BaseModel):
    """Endpoints follow the target edge's material order. Tail defines the free offset."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)
    pattern_name: str = Field(min_length=1)
    edge: int = Field(strict=True, ge=0, le=1023)
    cut_mm: float = Field(strict=True, ge=8, le=1000)
    helper_name: str = Field(pattern=r"^Grip_[A-Za-z0-9_-]{1,50}$")
    start_mm: Position
    end_mm: Position
    tail_offset_mm: Position

    def instructions(self):
        w = dist(self.start_mm, self.end_mm)
        offset = self.tail_offset_mm
        if abs(w - self.cut_mm) > 0.02 * self.cut_mm:
            raise ValueError("Match the target segment to the measured free edge within 2%.")
        axis = [(b - a) / w for a, b in zip(self.start_mm, self.end_mm, strict=True)]
        depth = dist(offset, (0, 0, 0))
        if not 8 <= depth <= 400 or abs(depth - w) < 0.1 * w:
            raise ValueError("Choose helper depth 8..400 mm, distinguishable from its width.")
        if abs(sum(x * y for x, y in zip(offset, axis, strict=True))) > 0.01 * depth:
            raise ValueError("Use a perpendicular helper tail.")
        center = [(a + b) / 2 for a, b in zip(self.start_mm, self.end_mm, strict=True)]
        tail = [a + b for a, b in zip(center, offset, strict=True)]
        spacing = min(7, w / 3, depth / 3)
        spec = Wrap(
            form="custom",
            grip=True,
            spacing_mm=spacing,
            stations=[
                dict(center=tail, across=axis, width_mm=w * 0.85),
                dict(center=center, across=axis, width_mm=w),
            ],
        )
        _, report = draft_sheet(spec)
        return dict(
            placement=dict(
                name=self.helper_name, spec=spec.model_dump(mode="json", exclude_unset=True)
            ),
            freeze_update=dict(
                pattern_name=self.helper_name, freeze=True, particle_distance_mm=spacing
            ),
            seam_candidate=dict(
                pattern_a=self.pattern_name,
                edge_a=self.edge,
                pattern_b=self.helper_name,
                edge_b=None,
                pairing="start_to_end",
            ),
            expected_helper_lengths_mm=report["grip_lengths_mm"],
            contact_edge_mm=w,
        )


def grip_edge_review(report, lengths):
    """Resolve the unique full-width end after host tracing, even if IDs rotated."""
    target = report["grip_contact_mm"]
    tail, side, _, _ = report["grip_lengths_mm"]
    result = dict(contact_edge=None, matches_lengths=False, verify_endpoints=True)
    if len(lengths) != 4 or not all(
        type(x) in (int, float) and isfinite(x) and x > 0 for x in lengths
    ):
        return result

    def fits(x, y):
        return abs(x - y) <= max(0.5, 0.02 * min(x, y))

    contacts = [i for i, w in enumerate(lengths) if fits(w, target)]
    if len(contacts) == 1:
        i = contacts[0]
        if all(
            fits(lengths[(i + j) % 4], expected)
            for j, expected in enumerate((target, side, tail, side))
        ):
            result.update(contact_edge=i, matches_lengths=True)
    return result


class Pull(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, str_strip_whitespace=True, allow_inf_nan=False
    )
    pattern_name: str = Field(min_length=1)
    edge: int = Field(ge=0, le=1023)
    cut_mm: float = Field(gt=0, le=100000)
    target_mm: float = Field(gt=0, le=100000)
    strength: float = Field(gt=0, le=100)
    finish: Literal["release", "retain"] = "release"


class Scale(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, str_strip_whitespace=True, allow_inf_nan=False
    )
    pattern_name: str = Field(min_length=1)
    axis: Literal["width", "height"]
    original_pct: float = Field(ge=50, le=150)
    temporary_pct: float = Field(ge=50, le=150)


# Only the MCP boundary accepts lossless numeric conversions. Stored recipes
# stay strict, and booleans must never resolve to a numbered edge.
_int = TypeAdapter(int)
_float = TypeAdapter(float)


def _number(value, adapter):
    if isinstance(value, bool):
        raise ValueError("Expected a number, not a boolean.")
    return adapter.validate_python(value)


def _tool_numbers(data):
    if not isinstance(data, dict):
        return data
    fields = data.copy()
    if "edge" in data:
        fields["edge"] = _number(data["edge"], _int)
    for key in ("cut_mm", "target_mm", "strength", "original_pct", "temporary_pct"):
        if key in data:
            fields[key] = _number(data[key], _float)
    for key in ("start_mm", "end_mm", "tail_offset_mm"):
        if isinstance(data.get(key), (tuple, list)) and len(data[key]) == 3:
            fields[key] = tuple(_number(x, _float) for x in data[key])
    return fields


GripInput = Annotated[Grip, BeforeValidator(_tool_numbers)]
PullInput = Annotated[Pull, BeforeValidator(_tool_numbers)]
ScaleInput = Annotated[Scale, BeforeValidator(_tool_numbers)]
DeltaInput = Annotated[int, BeforeValidator(lambda value: _number(value, _int)), Field(ge=1, le=25)]


def schedule(
    pulls: list[Pull],
    scales: list[Scale],
    release_groups: list[list[str]],
    max_delta_pct: int,
    grips: list[Grip] | None = None,
):
    """Assumes newly built, initially unfrozen carriers and initially nonelastic edges."""
    grips = grips or []
    if not pulls and not scales and not release_groups and not grips:
        raise ValueError("Specify a pull, temporary scale or carrier group.")
    if not 1 <= max_delta_pct <= 25 or len(pulls) + len(scales) > 64 or len(release_groups) > 16:
        raise ValueError("Use 1..25 percentage points, up to 64 adjustments and 16 groups.")
    held = [name.strip() for group in release_groups for name in group]
    if not all(release_groups) or not all(held) or len(held) != len(set(held)) or len(held) > 64:
        raise ValueError("Use unique nonblank carrier names in nonempty release groups.")
    edges = {(p.pattern_name, p.edge) for p in pulls}
    axes = {(p.pattern_name, p.axis) for p in scales}
    if len(edges) != len(pulls) or len(axes) != len(scales):
        raise ValueError("Duplicate edge or scale axis.")
    moving = {p.pattern_name for p in pulls}
    resized = {s.pattern_name for s in scales}
    helpers = [g.helper_name for g in grips]
    targets = {(g.pattern_name, g.edge) for g in grips}
    if (
        len(grips) > 16
        or len(set(helpers)) != len(helpers)
        or len(targets) != len(grips)
        or targets & edges
    ):
        raise ValueError("Use up to 16 unique helpers and distinct, unoccupied target edges.")
    anchored = {g.pattern_name for g in grips}
    if set(helpers) & (anchored | moving | resized | set(held)) or anchored & set(held):
        raise ValueError("Do not freeze the pulled cloth or reuse a helper as a garment.")
    if (moving | resized) & set(held) or moving & resized:
        raise ValueError(
            "Use separate pieces for anchors, elastic and scaling to avoid compounded changes."
        )
    ratios = []
    for p in pulls:
        if not 0.1 * p.cut_mm <= p.target_mm < p.cut_mm:
            raise ValueError("Target must be 10% to below 100% of cut length.")
        pct = round(100 * p.target_mm / p.cut_mm)
        if pct >= 100:
            raise ValueError("The requested change rounds to zero at integer MD ratios.")
        ratios.append(pct)
    phases = []

    def step(action, changes):
        if changes:
            phases.append(
                dict(action=action, updates=list(changes.values()), simulate_and_inspect=True)
            )

    def hold(names, flag):
        return {n: dict(pattern_name=n, freeze=flag) for n in names}

    def ramp(releasing):
        active = [
            (p, r)
            for p, r in zip(pulls, ratios, strict=True)
            if not releasing or p.finish == "release"
        ]
        span = max(
            [0]
            + [100 - r for _, r in active]
            + [abs(s.original_pct - s.temporary_pct) for s in scales]
        )
        count = ceil(span / max_delta_pct)
        for i in range(1, count + 1):
            fraction = (count - i if releasing else i) / count
            changes = {}
            for p, r in active:
                row = changes.setdefault(p.pattern_name, dict(pattern_name=p.pattern_name))
                row.setdefault("edge_elastic", []).append(
                    dict(
                        edge=p.edge,
                        enabled=True,
                        ratio_pct=100 - round((100 - r) * fraction),
                        strength=p.strength,
                    )
                )
            for s in scales:
                row = changes.setdefault(s.pattern_name, dict(pattern_name=s.pattern_name))
                row[s.axis + "_shrinkage_pct"] = (
                    s.original_pct + (s.temporary_pct - s.original_pct) * fraction
                )
            step("relax" if releasing else "load", changes)

    step("hold", hold(held, True))
    ramp(False)
    ramp(True)
    off = {}
    for p in pulls:
        if p.finish == "release":
            row = off.setdefault(p.pattern_name, dict(pattern_name=p.pattern_name))
            row.setdefault("edge_elastic", []).append(dict(edge=p.edge, enabled=False))
    step("disable_elastic", off)
    for group in release_groups:
        step("unfreeze", hold([n.strip() for n in group], False))
    return dict(
        grips=[g.instructions() for g in grips],
        grip_procedure=(
            "Before load, preview and place only NEW tapered helpers. Freeze each. Stop unless edge_review.matches_lengths is true. Fill edge_b with edge_review.contact_edge after checking endpoints, pairing and seam fan. Never infer the ID from the flat contour. Inspect and simulate. After the phases remove only these helpers in input order, one per simulation, verifying the seam count each time."
            if grips
            else None
        ),
        helper_release_order=helpers,
        assumptions=[
            "Checkpoint before changes. Use initially free carriers and initially nonelastic edges only.",
            "Verify actual contour lengths, scale and grain. Ratios set resting lengths, not world positions.",
        ],
        phases=phases,
        edge_targets=[
            dict(
                pattern_name=p.pattern_name,
                edge=p.edge,
                ratio_pct=r,
                nominal_mm=p.cut_mm * r / 100,
                finish=p.finish,
            )
            for p, r in zip(pulls, ratios, strict=True)
        ],
        next_action="Use md_set_pattern_properties with each updates list and current revision. Simulate, check crossings and compare views between phases. Stop on drift. Recheck after release.",
    )
